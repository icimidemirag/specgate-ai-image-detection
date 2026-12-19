"""Eğitim gerektirmeyen klasik karşılaştırma yöntemi: spektral tepe enerjisi oranı.

Her 128x128 parça için log-genlik spektrumu S (0-255 piksel ölçeği)
hesaplanır ve
    R = ortalama S (M_P'nin sildiği noktalar) - ortalama S (M_C'nin sildiği noktalar)
bulunur. Görüntünün skoru 5 test parçasının ortalamasıdır. Skorun yönü
(gerçek mi üretilmiş mi yüksek) ve sınıflandırma eşiği DOĞRULAMA kümesinde
belirlenir; test kümesinde değiştirilmez. K1 (ham) ve K2 (hizalanmış) için ayrı
ayrı çalıştırılır.

  python scripts/07_classical_baseline.py
Çıktı: results/classical_baseline.json ve results/classical_baseline.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C  # noqa: E402
from src.datasets import load_manifest, make_loader  # noqa: E402
from src.spectral import control_mask, log_magnitude_spectrum, peak_mask  # noqa: E402
from src.utils import save_json  # noqa: E402

P = torch.as_tensor(peak_mask() == 0)
Cm = torch.as_tensor(control_mask() == 0)


@torch.no_grad()
def scores(cond, split, workers, limit):
    df = load_manifest(cond, split, limit=limit)
    loader = make_loader(df, train=False, batch_size=64, workers=workers)
    R, Y, I = [], [], []
    for x, y, idx in tqdm(loader, leave=False, desc=f"{cond}/{split}"):
        b, k = x.shape[:2]
        S = log_magnitude_spectrum(x.view(b * k, *x.shape[2:]) * 255.0)[:, 0]   # (b*k, H, W)
        r = S[:, P].mean(1) - S[:, Cm].mean(1)
        R.append(r.view(b, k).mean(1))
        Y.append(y)
        I.append(idx)
    o = np.argsort(torch.cat(I).numpy())
    return torch.cat(R).numpy()[o], torch.cat(Y).numpy()[o].astype(int), df.generator.to_numpy()


def best_threshold(s, y):
    cand = np.unique(s)
    if len(cand) > 2000:
        cand = np.quantile(s, np.linspace(0, 1, 2001))
    accs = [((s >= t).astype(int) == y).mean() for t in cand]
    return float(cand[int(np.argmax(accs))])


def boot_auc(y, s, n=C.N_BOOTSTRAP, seed=0):
    rng = np.random.RandomState(seed)
    v = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            v.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out = {}
    for cond, name in (("K1", "K1 (ham)"), ("K2", "K2 (hizalanmış)")):
        sv, yv, _ = scores(cond, "val", args.workers, args.limit)
        sign = 1.0 if roc_auc_score(yv, sv) >= 0.5 else -1.0   # yön: doğrulamada seçilir
        thr = best_threshold(sign * sv, yv)                      # eşik: doğrulamada seçilir
        st, yt, gens = scores(cond, "test", args.workers, args.limit)
        st = sign * st
        res = {"direction": "üretilmiş yüksek R" if sign > 0 else "gerçek yüksek R",
               "threshold": thr, "val_auc": float(roc_auc_score(yv, sign * sv)),
               "test_acc": float(((st >= thr).astype(int) == yt).mean()),
               "test_auc": float(roc_auc_score(yt, st)), "test_auc_ci95": boot_auc(yt, st),
               "mean_R_real": float((sign * st)[yt == 0].mean()), "mean_R_fake": float((sign * st)[yt == 1].mean()),
               "auc_per_generator": {}}
        for g in C.GENERATORS:
            sel = (yt == 0) | ((yt == 1) & (gens == g))
            if ((yt == 1) & (gens == g)).any():
                res["auc_per_generator"][g] = float(roc_auc_score(yt[sel], st[sel]))
        out[name] = res
        print(f"{name}: test ACC={res['test_acc']:.4f}  AUC={res['test_auc']:.4f} "
              f"[{res['test_auc_ci95'][0]:.4f}, {res['test_auc_ci95'][1]:.4f}]  yön: {res['direction']}")

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(out, C.RESULTS_DIR / "classical_baseline.json")
    with open(C.RESULTS_DIR / "classical_baseline.md", "w", encoding="utf-8") as f:
        f.write("| Test kümesi | ACC | AUC | AUC %95 GA | " + " | ".join(C.GENERATORS) + " |\n")
        f.write("|---" * (4 + len(C.GENERATORS)) + "|\n")
        for k, r in out.items():
            f.write(f"| {k} | {r['test_acc']:.4f} | {r['test_auc']:.4f} | "
                    f"[{r['test_auc_ci95'][0]:.4f}, {r['test_auc_ci95'][1]:.4f}] | "
                    + " | ".join(f"{r['auc_per_generator'].get(g, float('nan')):.4f}" for g in C.GENERATORS) + " |\n")
    print(open(C.RESULTS_DIR / "classical_baseline.md", encoding="utf-8").read())


if __name__ == "__main__":
    main()
