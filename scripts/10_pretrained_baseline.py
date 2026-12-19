"""Hazır eğitilmiş bir dedektörle karşılaştırma: Wang ve ark. (CVPR 2020) ResNet-50.

Model, ProGAN görüntüleriyle bulanıklaştırma ve JPEG artırımı kullanılarak eğitilmiştir ve
bu çalışmanın verisiyle yeniden eğitilmez. Önerilen modellerle aynı test protokolü uygulanır:
ham (K1) ve hizalanmış (K2) test kümeleri, 5 adet 128x128 parça, filtresiz / tepe filtresi (M_P) /
kontrol filtresi (M_C). ACC, AUC, üretici bazında AUC, ΔAUC_P, ΔAUC_C, D ve D için eşleştirilmiş
bootstrap %95 güven aralığı hesaplanır.

Ağırlıklar (yazarların deposundaki bağlantı):
  mkdir -p weights
  curl -L "https://www.dropbox.com/s/2g2jagq2jn1fd0i/blur_jpg_prob0.5.pth?dl=1" -o weights/blur_jpg_prob0.5.pth
  curl -L "https://www.dropbox.com/s/h7tkpcgiwuftb6g/blur_jpg_prob0.1.pth?dl=1" -o weights/blur_jpg_prob0.1.pth

Kullanım:
  python scripts/10_pretrained_baseline.py --weights weights/blur_jpg_prob0.5.pth weights/blur_jpg_prob0.1.pth
Çıktı: results/pretrained_wang.json, results/pretrained_wang.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C  # noqa: E402
from src.datasets import load_manifest, make_loader  # noqa: E402
from src.engine import metrics, predict  # noqa: E402
from src.spectral import get_mask  # noqa: E402
from src.utils import get_device, save_json  # noqa: E402

FILTERS = ["none", "peak", "control"]
TESTSETS = {"K1": "ham", "K2": "hizalanmış"}


class WangDetector(nn.Module):
    """ResNet-50 (tek çıkışlı). Girdi [0,1] RGB; ImageNet normalizasyonu model içindedir."""

    def __init__(self, weights: Path):
        super().__init__()
        self.net = torchvision.models.resnet50(weights=None, num_classes=1)
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck) if isinstance(ck, dict) else ck
        sd = {k.removeprefix("module."): v for k, v in sd.items()}
        self.net.load_state_dict(sd)
        self.register_buffer("mean", torch.tensor(C.IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(C.IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x, return_gates: bool = False):
        logit = self.net((x - self.mean) / self.std).view(-1)
        return (logit, None) if return_gates else logit


def per_generator_auc(p, y, gens):
    out = {}
    for g in C.GENERATORS:
        sel = (y == 0) | ((y == 1) & (gens == g))
        if ((y == 1) & (gens == g)).any():
            out[g] = float(roc_auc_score(y[sel], p[sel]))
    return out


def bootstrap_D(p0, pP, pC, y, n_boot, seed=0):
    rng = np.random.RandomState(seed)
    ds = []
    n = len(y)
    for _ in range(n_boot):
        i = rng.randint(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        a0 = roc_auc_score(y[i], p0[i])
        ds.append((a0 - roc_auc_score(y[i], pP[i])) - (a0 - roc_auc_score(y[i], pC[i])))
    return [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True, help=".pth dosyaları")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="hızlı deneme için test sınırı")
    ap.add_argument("--n-boot", type=int, default=C.N_BOOTSTRAP)
    a = ap.parse_args()
    device = get_device(a.device)

    data = {}
    for cond in TESTSETS:
        df = load_manifest(cond, "test", limit=a.limit)
        data[cond] = (df, make_loader(df, train=False, batch_size=a.bs, workers=a.workers))

    res, md = {}, ["| Model | Test | ACC | AUC | ΔAUC_P | ΔAUC_C | D | D için %95 GA | "
                   + " | ".join(C.GENERATORS) + " |",
                   "|" + "---|" * (8 + len(C.GENERATORS))]
    for w in a.weights:
        name = Path(w).stem
        model = WangDetector(Path(w)).to(device).eval()
        res[name] = {}
        for cond, (df, loader) in data.items():
            gens = df.generator.to_numpy()
            P = {}
            for flt in FILTERS:
                p, y, idx, _, _ = predict(model, loader, device, mask=get_mask(flt))
                order = np.argsort(idx)
                P[flt], y = p[order], y[order].astype(int)
                m = metrics(P[flt], y)
                print(f"  {name:22s} {cond} {flt:8s} acc={m['acc']:.4f} auc={m['auc']:.4f}")
            m0 = metrics(P["none"], y)
            aucs = {f: metrics(P[f], y)["auc"] for f in FILTERS}
            dP, dC = aucs["none"] - aucs["peak"], aucs["none"] - aucs["control"]
            ci = bootstrap_D(P["none"], P["peak"], P["control"], y, a.n_boot)
            pg = per_generator_auc(P["none"], y, gens)
            r = {"acc": m0["acc"], "auc": m0["auc"], "auc_peak": aucs["peak"], "auc_control": aucs["control"],
                 "acc_peak": metrics(P["peak"], y)["acc"], "acc_control": metrics(P["control"], y)["acc"],
                 "delta_auc_peak": dP, "delta_auc_control": dC, "D": dP - dC, "D_CI95": ci,
                 "auc_per_generator": pg, "n": int(len(y)),
                 "fake_called_real": int(((P["none"] < 0.5) & (y == 1)).sum()),
                 "real_called_fake": int(((P["none"] >= 0.5) & (y == 0)).sum())}
            res[name][cond] = r
            md.append(f"| {name} | {cond} ({TESTSETS[cond]}) | {r['acc']:.4f} | {r['auc']:.4f} | {dP:.4f} | {dC:.4f} | "
                      f"{dP - dC:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | "
                      + " | ".join(f"{pg.get(g, float('nan')):.4f}" for g in C.GENERATORS) + " |")
            print(f"  -> {name} {cond}: ΔAUC_P={dP:.4f} ΔAUC_C={dC:.4f} D={dP - dC:.4f} GA={ci}")
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(res, C.RESULTS_DIR / "pretrained_wang.json")
    (C.RESULTS_DIR / "pretrained_wang.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
