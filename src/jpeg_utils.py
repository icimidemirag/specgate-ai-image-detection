"""JPEG kalite (QF) kestirimi ve bellek içi JPEG sıkıştırma.

QF kestirimi: Pillow ile 1..100 kaliteleri için referans nicemleme tabloları
üretilir ve görüntünün parlaklık (luma) tablosu bunlarla karşılaştırılır.
Pillow aynı libjpeg ölçekleme formülünü kullandığından tam eşleşme beklenir.
"""
import io
from functools import lru_cache

import numpy as np
from PIL import Image


@lru_cache(maxsize=1)
def _reference_tables():
    dummy = Image.new("RGB", (16, 16), (128, 128, 128))
    refs = {}
    for q in range(1, 101):
        buf = io.BytesIO()
        dummy.save(buf, format="JPEG", quality=q, subsampling=2)
        buf.seek(0)
        with Image.open(buf) as im:
            refs[q] = np.array(im.quantization[0], dtype=np.int32)
    return refs


def estimate_qf(img: Image.Image):
    """(qf, exact) döndürür. JPEG değilse (None, False)."""
    q = getattr(img, "quantization", None)
    if not q:
        return None, False
    luma = np.array(q[0], dtype=np.int32)
    best_q, best_d = None, None
    for qf, ref in _reference_tables().items():
        if ref.shape != luma.shape:
            continue
        d = int(np.abs(ref - luma).sum())
        if best_d is None or d < best_d:
            best_q, best_d = qf, d
    return best_q, best_d == 0


def jpeg_compress(img: Image.Image, quality: int, subsampling: int = 2) -> Image.Image:
    """Bellek içinde JPEG sıkıştırıp geri açar. subsampling=2 -> 4:2:0."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality), subsampling=subsampling)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out.convert("RGB")
