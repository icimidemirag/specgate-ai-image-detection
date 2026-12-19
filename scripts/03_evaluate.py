"""Test değerlendirmesi.

Her model için:
  test kümeleri : kendi koşulu (K1 -> ham, K2/K3 -> hizalanmış) + hizalanmış (K2)
                  [+ isteğe bağlı --full-raw: resmi doğrulama bölümünün tamamı, ham]
  filtreler     : none (filtresiz), peak (M_P), control (M_C)
Hesaplananlar: ACC, AUC, üretici bazında AUC, ortalama kapı ağırlığı a_f,
ΔAUC_P, ΔAUC_C ve D = ΔAUC_P − ΔAUC_C. Görüntü bazındaki olasılıklar .npz olarak
saklanır (bootstrap güven aralıkları 04_aggregate.py'de hesaplanır).

Kullanım:
  python scripts/03_evaluate.py --run runs/dual_mod_K2_s0
  python scripts/03_evaluate.py --all          # runs/ altındaki tüm modeller
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C  # noqa: E402
from src.datasets import load_manifest, make_loader  # noqa: E402
from src.engine import metrics, predict  # noqa: E402
from src.models import build_model  # noqa: E402
from src.spectral import get_mask  # noqa: E402
from src.utils import get_device, save_json  # noqa: E402

FILTERS = ["none", "peak", "control"]


def per_generator_auc(probs, labels, gens):
    out = {}
    real = labels == 0
    for g in C.GENERATORS:
        fake = (labels == 1) & (gens == g)
        if fake.sum() and real.sum():
            sel = real | fake
            out[g] = float(roc_auc_score(labels[sel], probs[sel]))
    return out


def evaluate_run(run_dir: Path, device, workers, bs, limit, full_raw, amp, force):
    ck_path = run_dir / "best.pt"
    if not ck_path.exists():
        print(f"[atla] {run_dir} içinde best.pt yok")
        return
    out_json = run_dir / "eval" / "metrics.json"
    if out_json.exists() and not force:
        print(f"[atla] {run_dir.name} zaten değerlendirilmiş (--force ile yeniden)")
        return
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    model = build_model(a["arch"], a["stem"], pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    (run_dir / "eval").mkdir(exist_ok=True)

    own = "K1" if a["cond"] == "K1" else "K2"
    testsets = {"own": own, "aligned": "K2"}
    if full_raw:
        testsets["full_raw"] = "full_raw"

    results = {"run": run_dir.name, "arch": a["arch"], "stem": a["stem"], "cond": a["cond"],
               "seed": a["seed"], "tests": {}}
    cache = {}
    for ts_name, ts_cond in testsets.items():
        df = load_manifest(ts_cond, "test", limit=limit)
        gens = df.generator.to_numpy()
        loader = make_loader(df, train=False, batch_size=bs, workers=workers)
        res_ts = {}
        for flt in FILTERS:
            key = (ts_cond, flt)
            if key not in cache:   # K2/K3'te own == aligned, tekrar hesaplama
                p, y, idx, g, _ = predict(model, loader, device, mask=get_mask(flt), amp=amp)
                order = np.argsort(idx)
                cache[key] = (p[order], y[order], g[order])
                np.savez_compressed(run_dir / "eval" / f"{ts_cond}_{flt}.npz", probs=p[order], labels=y[order], gens=gens, gate_af=g[order])
            p, y, g = cache[key]
            m = metrics(p, y)
            m["auc_per_generator"] = per_generator_auc(p, y, gens)
            if a["arch"] == "dual":
                m["gate_af_mean"] = float(np.nanmean(g))
                m["gate_af_real"] = float(np.nanmean(g[y == 0]))
                m["gate_af_fake"] = float(np.nanmean(g[y == 1]))
                m["gate_af_per_generator"] = {gg: float(np.nanmean(g[(gens == gg) & (y == 1)]))
                                              for gg in C.GENERATORS if ((gens == gg) & (y == 1)).any()}
            res_ts[flt] = m
            print(f"  {run_dir.name:28s} {ts_name:8s} {flt:8s} acc={m['acc']:.4f} auc={m['auc']:.4f}")
        auc0 = res_ts["none"]["auc"]
        res_ts["delta_auc_peak"] = auc0 - res_ts["peak"]["auc"]
        res_ts["delta_auc_control"] = auc0 - res_ts["control"]["auc"]
        res_ts["D"] = res_ts["delta_auc_peak"] - res_ts["delta_auc_control"]
        res_ts["n"] = int(len(df))
        results["tests"][ts_name] = res_ts
        print(f"  -> {ts_name}: ΔAUC_P={res_ts['delta_auc_peak']:.4f}  ΔAUC_C={res_ts['delta_auc_control']:.4f}"
              f"  D={res_ts['D']:.4f}")
    save_json(results, out_json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--runs-dir", default=str(C.RUNS_DIR))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="hızlı deneme için test sınırı")
    ap.add_argument("--full-raw", action="store_true", help="tüm resmi test bölümünde (ham) de değerlendir")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    device = get_device(args.device)
    runs = [Path(r) for r in args.run]
    if args.all:
        runs += sorted(p for p in Path(args.runs_dir).iterdir() if (p / "best.pt").exists())
    for r in runs:
        print(f"[değerlendirme] {r.name}")
        evaluate_run(r, device, args.workers, args.bs, args.limit, args.full_raw, args.amp, args.force)


if __name__ == "__main__":
    main()
