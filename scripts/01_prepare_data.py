"""Veri hazırlığı.

Yapılanlar:
  1. Tiny-GenImage klasörü taranır; her dosya için üretici, resmi bölüm
     (train/val), sınıf (gerçek/üretilmiş), format, boyut, JPEG kalitesi (QF)
     ve MD5 özeti çıkarılır  -> data/all_images.csv
  2. Kısa kenarı 128'den küçük görüntüler çıkarılır.
  3. Eğitim ve test arasında aynı (hash) görüntüler aranır; eğitimdeki
     kopyalar çıkarılır.
  4. Ortak görüntü seçimi: QF=96 olan gerçek görüntüler + her alt kümede
     aynı sayıda rastgele üretilmiş görüntü (sınıf dengesi).
  5. Eğitim seçiminin %10'u (üretici x sınıf tabakalı) doğrulama olur.
  6. Seçilen üretilmiş görüntüler QF=96, 4:2:0 ile sıkıştırılıp kaydedilir.
  7. Manifestler: data/manifest_K1.csv (ham), data/manifest_K2.csv (hizalanmış;
     K3 de bunu kullanır), data/manifest_test_full_raw.csv (tüm test, ham).
  8. Veri seti istatistikleri: data/dataset_stats.json.

Kullanım:
  python scripts/01_prepare_data.py --root /yol/tiny-genimage --workers 8
"""
import argparse
import hashlib
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C  # noqa: E402
from src.jpeg_utils import estimate_qf  # noqa: E402
from src.utils import save_json  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
GEN_PATTERNS = [
    ("ADM", r"(^|[^a-z])adm([^a-z]|$)"),
    ("BigGAN", r"biggan"),
    ("GLIDE", r"glide"),
    ("Midjourney", r"midjourney|(^|[^a-z])mj([^a-z]|$)"),
    ("SD V1.5", r"stable[_ -]?diffusion[_ -]?v?[_ -]?1[_.-]?5|(^|[^a-z])sd[_ -]?v?1[_.-]?5|sdv5|sd15"),
    ("VQDM", r"vqdm"),
    ("Wukong", r"wukong"),
]
SPLIT_WORDS = {"train": "train", "training": "train",
               "val": "test", "valid": "test", "validation": "test", "test": "test"}
LABEL_WORDS = {"ai": 1, "fake": 1, "generated": 1, "synthetic": 1,
               "nature": 0, "real": 0}


def parse_path(rel: str):
    low = rel.lower().replace("\\", "/")
    parts = low.split("/")[:-1]
    gens = [g for g, p in GEN_PATTERNS if re.search(p, "/".join(parts))]
    split = [SPLIT_WORDS[p] for p in parts if p in SPLIT_WORDS]
    label = [LABEL_WORDS[p] for p in parts if p in LABEL_WORDS]
    if len(set(gens)) != 1 or not split or not label:
        return None
    return gens[0], split[-1], label[-1]


def inspect(path: str):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    with Image.open(path) as im:
        fmt = im.format
        w, h_ = im.size
        mode = im.mode
        qf, exact = estimate_qf(im) if fmt == "JPEG" else (None, False)
    return dict(md5=h.hexdigest(), format=fmt, width=w, height=h_, mode=mode,
                qf=qf, qf_exact=exact)


def compress_one(args):
    src, dst, qf = args
    if os.path.exists(dst):
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    # tüm görüntü sıkıştırılır (gerçek görüntüler de bütün olarak sıkıştırılmıştı);
    # 128x128 kırpma eğitim sırasında yapılır. subsampling=2 -> 4:2:0
    with Image.open(src) as im:
        im.convert("RGB").save(dst, format="JPEG", quality=qf, subsampling=2)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Tiny-GenImage kök klasörü")
    ap.add_argument("--out", default=str(C.DATA_DIR))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--rescan", action="store_true", help="all_images.csv'yi yeniden oluştur")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_csv = out / "all_images.csv"

    # ---------- 1. tarama ----------
    if all_csv.exists() and not args.rescan:
        df = pd.read_csv(all_csv)
        print(f"[bilgi] {all_csv} okundu ({len(df)} satır)")
    else:
        files = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT and p.is_file()]
        rows, unknown = [], []
        for p in files:
            rel = str(p.relative_to(root))
            meta = parse_path(rel)
            if meta is None:
                unknown.append(rel)
                continue
            rows.append(dict(path=str(p), rel=rel, generator=meta[0], split=meta[1], label=meta[2]))
        if unknown:
            print(f"[uyarı] {len(unknown)} dosya üretici/bölüm/sınıf olarak eşlenemedi; ilk 10:")
            for u in unknown[:10]:
                print("   ", u)
            if len(unknown) > 0.01 * max(1, len(files)):
                sys.exit("Klasör yapısı tanınmadı. parse_path() içindeki eşlemeleri düzenleyin.")
        print(f"[bilgi] {len(rows)} görüntü bulundu, inceleniyor...")
        with ProcessPoolExecutor(args.workers) as ex:
            metas = list(tqdm(ex.map(inspect, [r["path"] for r in rows], chunksize=64), total=len(rows)))
        df = pd.DataFrame([{**r, **m} for r, m in zip(rows, metas)])
        df.to_csv(all_csv, index=False)

    stats = {}
    stats["counts_raw"] = (df.groupby(["generator", "split", "label"]).size()
                           .rename("n").reset_index().to_dict("records"))
    stats["format_by_label"] = {str(k): v for k, v in
                                df.groupby(["label", "format"]).size().to_dict().items()}
    real = df[df.label == 0]
    qf_counts = Counter(real.qf.dropna().astype(int))
    stats["real_qf_distribution"] = {int(k): int(v) for k, v in sorted(qf_counts.items(), key=lambda x: -x[1])}
    stats["real_qf96_total"] = int((real.qf == C.ALIGN_QF).sum())
    stats["real_qf96_by_split"] = {s: int(((real.qf == C.ALIGN_QF) & (real.split == s)).sum())
                                   for s in ("train", "test")}
    stats["real_qf_nonstandard_tables"] = int((real.format.eq("JPEG") & ~real.qf_exact.astype(bool)).sum())
    stats["fake_sizes"] = {g: sorted({f"{w}x{h}" for w, h in zip(d.width, d.height)})[:10]
                           for g, d in df[df.label == 1].groupby("generator")}

    # ---------- 2. küçük görüntüler ----------
    df["short_side"] = df[["width", "height"]].min(axis=1)
    small = df.short_side < C.MIN_SIDE
    stats["removed_small"] = {"real": int((small & (df.label == 0)).sum()),
                              "fake": int((small & (df.label == 1)).sum())}
    stats["removed_small_qf96_real"] = int((small & (df.label == 0) & (df.qf == C.ALIGN_QF)).sum())
    df = df[~small].copy()

    # ---------- 3. hash kontrolü ----------
    test_hashes = set(df.loc[df.split == "test", "md5"])
    leak = (df.split == "train") & df.md5.isin(test_hashes)
    stats["train_test_hash_overlap_removed_from_train"] = int(leak.sum())
    df = df[~leak]
    dup = df.duplicated(subset=["md5", "split"], keep="first")
    stats["within_split_duplicates_removed"] = int(dup.sum())
    df = df[~dup].copy()

    # tüm test kümesi (ham) — ek değerlendirme için
    full_test = df[df.split == "test"][["path", "label", "generator"]].assign(split="test")
    full_test.to_csv(out / "manifest_test_full_raw.csv", index=False)

    # ---------- 4. ortak seçim ----------
    rng = np.random.RandomState(C.SPLIT_SEED)
    sel_parts = []
    for (split, gen), d in df.groupby(["split", "generator"]):
        r = d[(d.label == 0) & (d.qf == C.ALIGN_QF)]
        f = d[d.label == 1]
        n = min(len(r), len(f))
        if n < len(r):
            r = r.sample(n=n, random_state=rng)
        f = f.sample(n=n, random_state=rng)
        sel_parts += [r, f]
    sel = pd.concat(sel_parts).copy()

    # ---------- 5. doğrulama ayrımı ----------
    sel["subset"] = sel.split
    tr = sel[sel.split == "train"]
    val_idx = []
    for _, d in tr.groupby(["generator", "label"]):
        k = int(round(len(d) * C.VAL_FRACTION))
        val_idx += list(d.sample(n=k, random_state=rng).index)
    sel.loc[val_idx, "subset"] = "val"

    # ---------- 6. hizalama: üretilmişleri QF96 ile sıkıştır ----------
    fake_sel = sel[sel.label == 1]
    aligned_dir = out / "aligned_fake_qf96"
    dsts = [str(aligned_dir / row.split / row.generator.replace(" ", "_") /
                (Path(row.rel).stem + ".jpg")) for row in fake_sel.itertuples()]
    print(f"[bilgi] {len(dsts)} üretilmiş görüntü QF{C.ALIGN_QF} ile sıkıştırılıyor...")
    with ProcessPoolExecutor(args.workers) as ex:
        list(tqdm(ex.map(compress_one, [(s, d, C.ALIGN_QF) for s, d in zip(fake_sel.path, dsts)],
                         chunksize=32), total=len(dsts)))
    sel["aligned_path"] = sel.path
    sel.loc[fake_sel.index, "aligned_path"] = dsts

    # ---------- 7. manifestler ----------
    cols = ["path", "label", "generator", "split", "md5"]
    k1 = sel.assign(split=sel.subset)[cols]
    k2 = sel.assign(split=sel.subset, path=sel.aligned_path)[cols]
    k1.to_csv(out / "manifest_K1.csv", index=False)
    k2.to_csv(out / "manifest_K2.csv", index=False)

    tab = (k1.groupby(["split", "generator", "label"]).size().unstack(["label"]).fillna(0).astype(int))
    print("\nSeçilen görüntü sayıları (label 0=gerçek, 1=üretilmiş):\n", tab)
    stats["selection_counts"] = {f"{s}|{g}|{l}": int(v) for (s, g), row in tab.iterrows()
                                 for l, v in row.items()}
    stats["selection_totals"] = {s: int((k1.split == s).sum()) for s in ("train", "val", "test")}
    stats["real_qf96_after_filter"] = int(((df.label == 0) & (df.qf == C.ALIGN_QF)).sum())
    save_json(stats, out / "dataset_stats.json")
    print(f"\n[tamam] Manifestler ve istatistikler {out} içine yazıldı.")


if __name__ == "__main__":
    main()
