"""Model eğitimi.

Örnekler:
  # kodun çalıştığını hızlıca denemek için (küçük alt küme, 2 epoch)
  python scripts/02_train.py --arch dual --cond K2 --seed 0 --limit 800 --epochs 2 --tag smoke
  # tam eğitim
  python scripts/02_train.py --arch dual --cond K2 --seed 0
  # ablasyon: standart giriş katmanlı ResNet-18 (yalnızca uzamsal kol)
  python scripts/02_train.py --arch spatial --stem standard --cond K3 --seed 0

Çıktılar runs/<ad>/ altında: best.pt, history.csv (kayıp eğrileri),
run_info.json (parametre sayısı, süre, en iyi epoch).
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C  # noqa: E402
from src.datasets import load_manifest, make_loader  # noqa: E402
from src.engine import metrics, predict, spectrum_stats, train_one_epoch  # noqa: E402
from src.models import build_model, count_params  # noqa: E402
from src.utils import get_device, run_name, save_json, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["dual", "spatial"], default="dual")
    ap.add_argument("--stem", choices=["modified", "standard"], default="modified")
    ap.add_argument("--cond", choices=["K1", "K2", "K3"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=C.MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=C.PATIENCE)
    ap.add_argument("--bs", type=int, default=C.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=C.LR)
    ap.add_argument("--wd", type=float, default=C.WEIGHT_DECAY)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="float16 autocast (CUDA/yeni MPS)")
    ap.add_argument("--limit", type=int, default=0, help="hızlı deneme: eğitim/doğrulama görüntü sayısı sınırı")
    ap.add_argument("--no-pretrained", action="store_true", help="ImageNet ağırlıkları olmadan (yalnızca test için)")
    ap.add_argument("--tag", default="", help="çalışma adına ek")
    ap.add_argument("--runs-dir", default=str(C.RUNS_DIR))
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    name = run_name(args.arch, args.stem, args.cond, args.seed) + (f"_{args.tag}" if args.tag else "")
    out = Path(args.runs_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] cihaz: {device}")

    tr_df = load_manifest(args.cond, "train", limit=args.limit, seed=args.seed)
    va_df = load_manifest(args.cond, "val", limit=args.limit // 5 if args.limit else 0, seed=args.seed)
    print(f"eğitim: {len(tr_df)}  doğrulama: {len(va_df)}")
    tr_loader = make_loader(tr_df, train=True, jpeg_aug=(args.cond == "K3"), batch_size=args.bs,
                            workers=args.workers, seed=args.seed)
    va_loader = make_loader(va_df, train=False, batch_size=args.bs, workers=args.workers)

    model = build_model(args.arch, args.stem, pretrained=not args.no_pretrained).to(device)
    last_path = out / "last.pt"
    resume = torch.load(last_path, map_location="cpu", weights_only=False) if last_path.exists() else None
    if resume is not None:
        model.load_state_dict(resume["model"])   # spektrum ortalama/std de bunun içinde
        print(f"[devam] {resume['epoch']}. epoch'tan sonra kaldığı yerden devam ediliyor")
    elif args.arch == "dual":
        # frekans kolu girdisini eğitim kümesinin ortalama/std'si ile standartlaştır
        m, s = spectrum_stats(make_loader(tr_df, train=True, jpeg_aug=(args.cond == "K3"),
                                          batch_size=64, workers=args.workers, seed=args.seed), device)
        model.freq.spec_mean.fill_(m)
        model.freq.spec_std.fill_(s)
        print(f"spektrum ortalama/std: {m:.4f} / {s:.4f}")
    n_total, n_train = count_params(model)
    print(f"parametre sayısı: {n_total:,} ({n_total / 1e6:.2f} M)")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.wd)

    hist, best_auc, best_ep, bad, start, prev_sec = [], -1.0, -1, 0, 1, 0.0
    if resume is not None:
        opt.load_state_dict(resume["opt"])
        hist, best_auc, best_ep, bad = resume["hist"], resume["best_auc"], resume["best_ep"], resume["bad"]
        start, prev_sec = resume["epoch"] + 1, resume["train_seconds"]
        torch.manual_seed(args.seed * 1000 + start)   # devam eden epoch'lar için yeni karıştırma düzeni
        if resume.get("stopped"):
            start = args.epochs + 1
    t0 = time.time() - prev_sec
    stopped = False
    for ep in range(start, args.epochs + 1):
        te = time.time()
        tr_loss = train_one_epoch(model, tr_loader, opt, device, amp=args.amp)
        p, y, _, g, va_loss = predict(model, va_loader, device, amp=args.amp)
        m = metrics(p, y)
        row = dict(epoch=ep, train_loss=tr_loss, val_loss=va_loss, val_acc=m["acc"], val_auc=m["auc"],
                   val_gate_af=float(g.mean()) if args.arch == "dual" else None,
                   epoch_sec=time.time() - te)
        hist.append(row)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        print(f"ep {ep:02d} | train {tr_loss:.4f} | val {va_loss:.4f} | acc {m['acc']:.4f} "
              f"| auc {m['auc']:.4f} | {row['epoch_sec']:.0f}s")
        if m["auc"] > best_auc:
            best_auc, best_ep, bad = m["auc"], ep, 0
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep}, out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"erken durdurma (epoch {ep})")
                stopped = True
        # her epoch sonunda ara kayıt: kesilirse aynı komutla kaldığı yerden devam eder
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "hist": hist,
                    "best_auc": best_auc, "best_ep": best_ep, "bad": bad, "stopped": stopped,
                    "train_seconds": time.time() - t0}, last_path)
        if stopped:
            break

    save_json(dict(name=name, args=vars(args), device=str(device), params_total=n_total,
                   params_trainable=n_train, best_epoch=best_ep, best_val_auc=best_auc,
                   epochs_run=len(hist), train_seconds=time.time() - t0,
                   n_train=len(tr_df), n_val=len(va_df),
                   torch_version=torch.__version__), out / "run_info.json")
    last_path.unlink(missing_ok=True)   # eğitim bitti, ara kayda gerek yok
    print(f"[tamam] en iyi doğrulama AUC {best_auc:.4f} (epoch {best_ep}) -> {out}")


if __name__ == "__main__":
    main()
