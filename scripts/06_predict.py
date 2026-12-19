"""Eğitilmiş bir modelle tek tek görüntüleri sınıflandırma.

  python scripts/06_predict.py --run runs/dual_mod_K3_s0 foto1.jpg foto2.png
  python scripts/06_predict.py --run runs/dual_mod_K3_s0 --filter peak foto.jpg   # tepe filtresiyle

Her görüntü için: üretilmiş olma olasılığı, karar ve (çift kollu modelde)
frekans koluna verilen ağırlık a_f yazdırılır.
Not: Kısa kenarı 128 pikselden küçük görüntüler işlenemez.
"""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C  # noqa: E402
from src.models import build_model  # noqa: E402
from src.spectral import apply_notch, get_mask  # noqa: E402
from src.utils import get_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="eğitim klasörü (içinde best.pt olan)")
    ap.add_argument("--filter", choices=["none", "peak", "control"], default="none")
    ap.add_argument("--device", default="auto")
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()

    device = get_device(args.device)
    ck = torch.load(Path(args.run) / "best.pt", map_location="cpu", weights_only=False)
    a = ck["args"]
    model = build_model(a["arch"], a["stem"], pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    mask = get_mask(args.filter)
    print(f"model: {Path(args.run).name}  (koşul {a['cond']}, filtre: {args.filter})\n")

    for p in args.images:
        with Image.open(p) as im:
            img = im.convert("RGB")
        if min(img.size) < C.CROP:
            print(f"{p}: atlandı (kısa kenar < {C.CROP} piksel)")
            continue
        x = torch.stack([TF.to_tensor(c) for c in TF.five_crop(img, C.CROP)]).to(device)  # 5 parça
        if mask is not None:
            x = apply_notch(x, mask)
        with torch.no_grad():
            logit, g = model(x, return_gates=True)
        prob = torch.sigmoid(logit.float()).mean().item()
        karar = "ÜRETİLMİŞ (yapay zekâ)" if prob >= 0.5 else "GERÇEK"
        extra = f"  | frekans kolu ağırlığı a_f = {g[:, 1].mean().item():.2f}" if g is not None else ""
        print(f"{p}: p(üretilmiş) = {prob:.3f} -> {karar}{extra}")


if __name__ == "__main__":
    main()
