"""Hizalanmış veri koşulundaki (K2) görüntülerin JPEG renk alt örneklemesi ve kalitesi.

Üretilmiş görüntüler 4:2:0 ile sıkıştırılmıştır; gerçek görüntülerin alt örneklemesi ise
veri setinden geldiği gibidir. Bu betik iki sınıftaki alt örnekleme dağılımını sayar.

Kullanım:
  python scripts/13_jpeg_subsampling.py
Çıktı: results/jpeg_subsampling.json ve results/jpeg_subsampling.md
"""
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image, JpegImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C  # noqa: E402
from src.jpeg_utils import estimate_qf  # noqa: E402
from src.utils import save_json  # noqa: E402

NAMES = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0", -1: "diğer"}


def info(path):
    with Image.open(path) as im:
        if im.format != "JPEG":
            return im.format, None
        return NAMES.get(JpegImagePlugin.get_sampling(im), "diğer"), estimate_qf(im)[0]


def main():
    df = pd.read_csv(C.DATA_DIR / "manifest_K2.csv")
    rows = []
    for r in df.itertuples():
        ss, qf = info(r.path)
        rows.append(dict(split=r.split, label=int(r.label), generator=r.generator, sampling=ss, qf=qf))
    d = pd.DataFrame(rows)
    d["sınıf"] = d.label.map({0: "gerçek", 1: "üretilmiş"})
    tab = d.groupby(["split", "sınıf", "sampling"]).size().unstack("sampling").fillna(0).astype(int)
    res = {"by_split_class": {f"{s}|{c}": {k: int(v) for k, v in row.items()} for (s, c), row in tab.iterrows()},
           "qf_counts": {c: {str(k): int(v) for k, v in Counter(d[d["sınıf"] == c].qf).items()}
                         for c in ["gerçek", "üretilmiş"]}}
    real = d[d.label == 0]
    res["real_by_generator_test"] = (real[real.split == "test"].groupby(["generator", "sampling"]).size()
                                     .unstack(fill_value=0).astype(int).to_dict("index"))
    save_json(res, C.RESULTS_DIR / "jpeg_subsampling.json")
    md = tab.reset_index().to_markdown(index=False)
    (C.RESULTS_DIR / "jpeg_subsampling.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    print("\nQF dağılımı:", res["qf_counts"])


if __name__ == "__main__":
    main()
