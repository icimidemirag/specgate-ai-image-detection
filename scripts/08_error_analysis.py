"""Hata analizi: hizalanmış test kümesinde yanlış sınıflandırılan görüntüler.

Kullanım:
    python scripts/08_error_analysis.py                      # tüm runs/*_s<N> (değerlendirilmiş olanlar)
    python scripts/08_error_analysis.py --run runs/dual_mod_K3_s0 runs/spatial_std_K3_s0

Önce scripts/03_evaluate.py çalıştırılmış olmalıdır (runs/<ad>/eval/K2_none.npz).
Çıktılar:
    results/error_analysis.json, results/error_analysis.md
    figures/fig_errors_<ad>.png  (en emin olunan yanlış tahminler)
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.datasets import load_manifest  # noqa: E402
from src.utils import save_json  # noqa: E402


def short_side(path):
    with Image.open(path) as im:
        return min(im.size)


def analyse(run_dir: Path, df, n_show: int):
    z = np.load(run_dir / "eval" / "K2_none.npz", allow_pickle=True)
    p, y = z["probs"], z["labels"].astype(int)
    assert len(p) == len(df), "manifest ile tahmin sayısı uyuşmuyor"
    pred = (p >= 0.5).astype(int)
    wrong = pred != y
    gens = df.generator.to_numpy()
    out = {"n": int(len(y)), "n_wrong": int(wrong.sum()),
           "false_positive": int((wrong & (y == 0)).sum()),   # gerçek -> üretilmiş
           "false_negative": int((wrong & (y == 1)).sum()),   # üretilmiş -> gerçek
           "fn_per_generator": {}, "fp_rate": float((wrong & (y == 0)).sum() / max((y == 0).sum(), 1))}
    for g in C.GENERATORS:
        m = (gens == g) & (y == 1)
        if m.any():
            out["fn_per_generator"][g] = {"n": int(m.sum()), "fn": int((wrong & m).sum()),
                                          "fn_rate": float((wrong & m).sum() / m.sum())}
    # gerçek görüntülerin üreticisi = hangi alt kümeden geldiği
    out["fp_per_subset"] = {g: int((wrong & (y == 0) & (gens == g)).sum()) for g in C.GENERATORS}
    # yanlış sınıflandırılan gerçek görüntülerin boyutu, doğru sınıflandırılanlarla karşılaştırma
    real = np.where(y == 0)[0]
    sides = np.array([short_side(df.path[i]) for i in real])
    fp_mask = wrong[real]
    out["real_short_side_median"] = {"wrong": float(np.median(sides[fp_mask])) if fp_mask.any() else None,
                                     "correct": float(np.median(sides[~fp_mask]))}
    # en emin olunan yanlışlar
    conf = np.where(y == 1, 1 - p, p)            # yanlış sınıfa verilen olasılık
    order = np.argsort(-(conf * wrong))
    top_fp = [int(i) for i in order if wrong[i] and y[i] == 0][:n_show]
    top_fn = [int(i) for i in order if wrong[i] and y[i] == 1][:n_show]
    out["top_false_positive"] = [{"path": df.path[i], "subset": gens[i], "p_fake": float(p[i])} for i in top_fp]
    out["top_false_negative"] = [{"path": df.path[i], "generator": gens[i], "p_fake": float(p[i])} for i in top_fn]
    return out, top_fp, top_fn, p


def figure(run_name, df, top_fp, top_fn, p, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = max(len(top_fp), len(top_fn), 1)
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.6), squeeze=False)
    for row, (idx, title) in enumerate([(top_fp, "gerçek → üretilmiş"), (top_fn, "üretilmiş → gerçek")]):
        for k in range(n):
            ax = axes[row][k]
            ax.axis("off")
            if k >= len(idx):
                continue
            i = idx[k]
            with Image.open(df.path[i]) as im:
                im = im.convert("RGB")
                w, h = im.size
                l, t = (w - C.CROP) // 2, (h - C.CROP) // 2
                ax.imshow(im.crop((l, t, l + C.CROP, t + C.CROP)))
            ax.set_title(f"{df.generator[i]}\np={p[i]:.2f}", fontsize=7)
        axes[row][0].text(-0.15, 0.5, title, transform=axes[row][0].transAxes, rotation=90,
                          ha="right", va="center", fontsize=8)
    fig.suptitle(run_name, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="*", help="run klasörleri (varsayılan: tümü)")
    ap.add_argument("--show", type=int, default=6, help="şekilde gösterilecek örnek sayısı (sınıf başına)")
    a = ap.parse_args()
    runs = [Path(r) for r in a.run] if a.run else sorted(
        d for d in C.RUNS_DIR.iterdir() if re.search(r"_s\d+$", d.name) and (d / "eval" / "K2_none.npz").exists())
    if not runs:
        sys.exit("değerlendirilmiş run bulunamadı (önce 03_evaluate.py)")
    df = load_manifest("K2", "test")
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    res, md = {}, ["| Run | Yanlış | Gerçek→üretilmiş | Üretilmiş→gerçek | " +
                   " | ".join(f"FN {g}" for g in C.GENERATORS) + " | Kısa kenar medyanı (yanlış / doğru gerçek) |",
                   "|" + "---|" * (5 + len(C.GENERATORS))]
    for r in runs:
        out, top_fp, top_fn, p = analyse(r, df, a.show)
        res[r.name] = out
        figure(r.name, df, top_fp, top_fn, p, C.FIG_DIR / f"fig_errors_{r.name}.png")
        fn = " | ".join(str(out["fn_per_generator"].get(g, {}).get("fn", "-")) for g in C.GENERATORS)
        ss = out["real_short_side_median"]
        md.append(f"| {r.name} | {out['n_wrong']}/{out['n']} | {out['false_positive']} | {out['false_negative']} | "
                  f"{fn} | {ss['wrong']} / {ss['correct']} |")
        print(f"[hata] {r.name}: {out['n_wrong']} yanlış (gerçek→üretilmiş {out['false_positive']}, "
              f"üretilmiş→gerçek {out['false_negative']})")
    save_json(res, C.RESULTS_DIR / "error_analysis.json")
    (C.RESULTS_DIR / "error_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("->", C.RESULTS_DIR / "error_analysis.md")


if __name__ == "__main__":
    main()
