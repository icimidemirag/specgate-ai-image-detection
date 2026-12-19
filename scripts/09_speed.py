"""Çıkarım süresi ölçümü.

Her model için bir görüntünün sınıflandırılma süresi ölçülür. Bir görüntü, testte olduğu
gibi 5 adet 128x128 parçadan oluşan bir yığındır. Isınma çalıştırmaları ölçüme katılmaz;
süre, çok sayıda çalıştırmanın ortalaması ve standart sapmasıdır. Ölçüm model
mimarisine bağlıdır, ağırlıklara bağlı değildir; bu nedenle checkpoint gerekmez.

  python scripts/09_speed.py                    # varsayılan cihaz (CUDA / MPS / CPU)
  python scripts/09_speed.py --device cpu
Çıktı: results/speed_<cihaz>.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C  # noqa: E402
from src.models import build_model, count_params  # noqa: E402
from src.utils import get_device  # noqa: E402

MODELS = [("SpecGate", "dual", "modified"),
          ("Uzamsal kol", "spatial", "modified"),
          ("Standart ResNet-18", "spatial", "standard")]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--runs", type=int, default=200)
    a = ap.parse_args()
    device = get_device(a.device)
    torch.manual_seed(0)
    x = torch.rand(5, 3, C.CROP, C.CROP, device=device)   # bir görüntü = 5 parça
    rows = []
    for name, arch, stem in MODELS:
        m = build_model(arch, stem, pretrained=False).to(device).eval()
        with torch.no_grad():
            for _ in range(a.warmup):
                m(x)
            sync(device)
            times = []
            for _ in range(a.runs):
                t0 = time.perf_counter()
                m(x)
                sync(device)
                times.append((time.perf_counter() - t0) * 1000)
        t = np.array(times)
        rows.append({"model": name, "parametre (M)": round(count_params(m)[0] / 1e6, 2),
                     "ms/görüntü (ort)": round(float(t.mean()), 2), "ms/görüntü (std)": round(float(t.std()), 2),
                     "görüntü/s": round(1000 / float(t.mean()), 1)})
        print(f"{name:20s} {rows[-1]['parametre (M)']:6.2f} M  {t.mean():8.2f} ± {t.std():6.2f} ms/görüntü")
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = C.RESULTS_DIR / f"speed_{device.type}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"cihaz: {device} | ısınma {a.warmup}, ölçüm {a.runs} çalıştırma -> {out}")


if __name__ == "__main__":
    main()
