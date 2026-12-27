"""JPEG ızgara hizası testi (yeniden eğitim gerektirmez).

Üretilmiş görüntülerin kenar uzunlukları 8'in katı olduğundan standart 5 parçalı testte
(4 köşe + merkez) üretilmiş görüntülerin parçaları her zaman 8x8'lik JPEG ızgarasıyla hizalıdır;
boyutları değişken olan gerçek görüntülerde bu her zaman böyle değildir. Bu betik, kayıtlı
modelleri hizalanmış test kümesinde (K2) iki parça yerleşimiyle yeniden test eder:

  hizali      : 5 parçanın sol üst köşesi 8'in katına yuvarlanır (iki sınıfta da tüm parçalar hizalı)
  kaydirilmis : aynı konumlar her iki eksende 4 piksel kaydırılır (iki sınıfta da hiçbir parça hizalı değil)

İki yerleşimde iki sınıfa da aynı işlem uygulandığından, modeller hiza farkından yararlanıyorsa
'kaydirilmis' testte AUC belirgin biçimde düşmelidir. BigGAN görüntüleri 128x128 olduğundan
kaydırılamaz; bu nedenle AUC BigGAN hariç olarak da raporlanır.

Kullanım:
  python scripts/12_grid_alignment.py                       # SpecGate K2 ve K3 (6 model)
  python scripts/12_grid_alignment.py --configs dual_mod_K2 dual_mod_K3 spatial_mod_K2 spatial_mod_K3
Çıktı: results/grid_alignment.json ve results/grid_alignment.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C  # noqa: E402
from src.datasets import load_manifest  # noqa: E402
from src.engine import predict  # noqa: E402
from src.models import build_model  # noqa: E402
from src.utils import get_device, save_json  # noqa: E402

PROTOCOLS = ["hizali", "kaydirilmis"]


def positions(w, h, c, protocol):
    """5 parçanın sol üst köşeleri (x, y)."""
    base = [(0, 0), (w - c, 0), (0, h - c), (w - c, h - c), ((w - c) // 2, (h - c) // 2)]
    out = []
    for x, y in base:
        x, y = x // 8 * 8, y // 8 * 8                       # 8'in katına yuvarla (hizalı)
        if protocol == "kaydirilmis":
            x = x + 4 if x + 4 <= w - c else max(x - 4, 0)  # 4 piksel kaydır
            y = y + 4 if y + 4 <= h - c else max(y - 4, 0)
        out.append((x, y))
    return out


class GridDataset(Dataset):
    def __init__(self, df, protocol, crop=C.CROP):
        self.paths, self.labels = df.path.tolist(), df.label.astype(int).tolist()
        self.protocol, self.crop = protocol, crop

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        c = self.crop
        w, h = img.size
        x = torch.stack([TF.to_tensor(img.crop((px, py, px + c, py + c)))
                         for px, py in positions(w, h, c, self.protocol)])
        return x, torch.tensor(self.labels[i], dtype=torch.float32), i


def auc_ex_biggan(p, y, gens):
    sel = ~((y == 1) & (gens == "BigGAN"))
    return float(roc_auc_score(y[sel], p[sel]))


def paired_boot_diff(pa, pb, y, n_boot=1000, seed=0):
    rng = np.random.RandomState(seed)
    d = []
    for _ in range(n_boot):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            d.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=["dual_mod_K2", "dual_mod_K3"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--runs-dir", default=str(C.RUNS_DIR))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="hızlı deneme için test sınırı")
    args = ap.parse_args()

    device = get_device(args.device)
    df = load_manifest("K2", "test", limit=args.limit)
    y = df.label.to_numpy().astype(int)
    gens = df.generator.to_numpy()
    results = {}
    for cfg in args.configs:
        for s in args.seeds:
            run = Path(args.runs_dir) / f"{cfg}_s{s}"
            ck_path = run / "best.pt"
            if not ck_path.exists():
                print(f"[atla] {ck_path} yok")
                continue
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            a = ck["args"]
            model = build_model(a["arch"], a["stem"], pretrained=False)
            model.load_state_dict(ck["model"])
            model.to(device).eval()
            probs = {}
            for proto in PROTOCOLS:
                loader = DataLoader(GridDataset(df, proto), batch_size=args.bs, shuffle=False,
                                    num_workers=args.workers)
                p, yy, idx, _, _ = predict(model, loader, device)
                probs[proto] = p[np.argsort(idx)]
            r = {}
            for proto in PROTOCOLS:
                p = probs[proto]
                r[proto] = {"auc": float(roc_auc_score(y, p)), "auc_ex_biggan": auc_ex_biggan(p, y, gens),
                            "acc": float(np.mean((p >= 0.5) == y))}
            r["diff_auc"] = r["hizali"]["auc"] - r["kaydirilmis"]["auc"]
            r["diff_auc_CI95"] = paired_boot_diff(probs["hizali"], probs["kaydirilmis"], y)
            results[run.name] = r
            print(f"{run.name:20s} hizalı AUC={r['hizali']['auc']:.4f}  kaydırılmış AUC={r['kaydirilmis']['auc']:.4f}"
                  f"  fark={r['diff_auc']:.4f} {r['diff_auc_CI95']}")
    out = Path(C.RESULTS_DIR)
    out.mkdir(exist_ok=True)
    save_json(results, out / "grid_alignment.json")

    lines = ["| Yapılandırma | Hizalı AUC | Kaydırılmış AUC | Fark | Hizalı AUC (BigGAN hariç) | Kaydırılmış AUC (BigGAN hariç) | Hizalı ACC | Kaydırılmış ACC |",
             "|---|---|---|---|---|---|---|---|"]
    for cfg in args.configs:
        rs = [v for k, v in results.items() if k.rsplit("_s", 1)[0] == cfg]
        if not rs:
            continue
        def ms(f):
            v = [f(r) for r in rs]
            return f"{np.mean(v):.4f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.4f}"
        lines.append(f"| {cfg} | {ms(lambda r: r['hizali']['auc'])} | {ms(lambda r: r['kaydirilmis']['auc'])} | "
                     f"{ms(lambda r: r['diff_auc'])} | {ms(lambda r: r['hizali']['auc_ex_biggan'])} | "
                     f"{ms(lambda r: r['kaydirilmis']['auc_ex_biggan'])} | {ms(lambda r: r['hizali']['acc'])} | "
                     f"{ms(lambda r: r['kaydirilmis']['acc'])} |")
    (out / "grid_alignment.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
