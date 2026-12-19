"""Model parametre sayıları ve çıktı boyutu kontrolü.

  python scripts/00_model_summary.py            # ImageNet ağırlıklarını indirir
  python scripts/00_model_summary.py --no-pretrained
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models import build_model, count_params  # noqa: E402
from src.spectral import control_mask, peak_mask  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()
    x = torch.rand(2, 3, 128, 128)
    for arch, stem in [("dual", "modified"), ("spatial", "modified"), ("spatial", "standard"), ("dual", "standard")]:
        m = build_model(arch, stem, pretrained=not a.no_pretrained).eval()
        with torch.no_grad():
            logit, g = m(x, return_gates=True)
        tot, _ = count_params(m)
        parts = {"uzamsal kol": count_params(m.spatial)[0]}
        if arch == "dual":
            parts["frekans kolu"] = count_params(m.freq)[0]
            parts["birleştirme+sınıflandırıcı"] = tot - parts["uzamsal kol"] - parts["frekans kolu"]
        print(f"{arch:8s} {stem:9s} toplam={tot:>11,} ({tot / 1e6:.2f} M)  çıktı={tuple(logit.shape)}  "
              + "  ".join(f"{k}={v:,}" for k, v in parts.items()))
    print(f"M_P sildiği katsayı: {(peak_mask() == 0).sum()} / 16384  "
          f"M_C: {(control_mask() == 0).sum()} / 16384")

    # kütüphane sürümleri
    import platform

    import numpy
    import PIL
    import sklearn
    import torchvision
    print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | torchvision {torchvision.__version__}"
          f" | Pillow {PIL.__version__} | NumPy {numpy.__version__} | scikit-learn {sklearn.__version__}"
          f" | MPS: {torch.backends.mps.is_available()} | CUDA: {torch.cuda.is_available()}")


if __name__ == "__main__":
    main()
