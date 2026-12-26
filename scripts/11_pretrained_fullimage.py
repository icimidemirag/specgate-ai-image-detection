"""Hazır eğitilmiş dedektörün (Wang ve ark., CVPR 2020) kendi test protokolüyle değerlendirilmesi.

Yazarların değerlendirme kodunda olduğu gibi görüntüler kırpılmadan ve yeniden boyutlandırılmadan,
tam çözünürlükte modele verilir (ResNet-50'nin global ortalama havuzlaması her boyutu kabul eder).
Ham (K1) ve hizalanmış (K2) test kümelerinde ACC, AUC (bootstrap %95 GA) ve üretici bazında AUC
hesaplanır. Tepe ve kontrol maskeleri 128x128 parçalar için tanımlı olduğundan bu protokolde
filtreli test yapılmaz; tepe bağımlılığı için 10_pretrained_baseline.py kullanılır.

Kullanım (ağırlıkları indirme komutları 10_pretrained_baseline.py dosyasının başındadır):
  python scripts/11_pretrained_fullimage.py --weights weights/blur_jpg_prob0.5.pth weights/blur_jpg_prob0.1.pth
Çıktı: results/pretrained_wang_fullimage.json, results/pretrained_wang_fullimage.md
"""
import argparse
import importlib.util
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
from src.engine import metrics  # noqa: E402
from src.utils import get_device, save_json  # noqa: E402

_spec = importlib.util.spec_from_file_location("wang10", Path(__file__).with_name("10_pretrained_baseline.py"))
_w = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_w)
WangDetector, per_generator_auc, TESTSETS = _w.WangDetector, _w.per_generator_auc, _w.TESTSETS


class FullImageDataset(Dataset):
    def __init__(self, df):
        self.paths, self.labels = df.path.tolist(), df.label.astype(int).tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = TF.to_tensor(im.convert("RGB"))
        return x, self.labels[i], i


def bootstrap_auc(p, y, n_boot, seed=0):
    rng = np.random.RandomState(seed)
    a = []
    for _ in range(n_boot):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            a.append(roc_auc_score(y[i], p[i]))
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


@torch.no_grad()
def run(model, df, device, workers):
    loader = DataLoader(FullImageDataset(df), batch_size=1, shuffle=False, num_workers=workers)
    p = np.zeros(len(df))
    for x, _, i in loader:
        p[int(i)] = torch.sigmoid(model(x.to(device))).item()
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True, help=".pth dosyaları")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="hızlı deneme için test sınırı")
    ap.add_argument("--n-boot", type=int, default=C.N_BOOTSTRAP)
    a = ap.parse_args()
    device = get_device(a.device)

    res, md = {}, ["| Model | Test | ACC | AUC | AUC için %95 GA | " + " | ".join(C.GENERATORS) + " |",
                   "|" + "---|" * (5 + len(C.GENERATORS))]
    for w in a.weights:
        name = Path(w).stem
        model = WangDetector(Path(w)).to(device).eval()
        res[name] = {}
        for cond in TESTSETS:
            df = load_manifest(cond, "test", limit=a.limit)
            y, gens = df.label.astype(int).to_numpy(), df.generator.to_numpy()
            p = run(model, df, device, a.workers)
            m, ci, pg = metrics(p, y), bootstrap_auc(p, y, a.n_boot), per_generator_auc(p, y, gens)
            res[name][cond] = {"acc": m["acc"], "auc": m["auc"], "auc_CI95": ci, "auc_per_generator": pg,
                               "n": int(len(y)),
                               "fake_called_real": int(((p < 0.5) & (y == 1)).sum()),
                               "real_called_fake": int(((p >= 0.5) & (y == 0)).sum())}
            md.append(f"| {name} | {cond} ({TESTSETS[cond]}) | {m['acc']:.4f} | {m['auc']:.4f} | "
                      f"[{ci[0]:.4f}, {ci[1]:.4f}] | " + " | ".join(f"{pg.get(g, float('nan')):.4f}"
                                                              for g in C.GENERATORS) + " |")
            print(md[-1])
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(res, C.RESULTS_DIR / "pretrained_wang_fullimage.json")
    (C.RESULTS_DIR / "pretrained_wang_fullimage.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
