"""Sonuçların toplanması (ACC/AUC, tepe bağımlılığı, üretici bazında AUC, öngörüler Ö1-Ö4).

runs/*/eval altındaki sonuçlar okunur; tohumlar üzerinden ortalama ± std
hesaplanır, test kümesinden 1000 kez yerine koyarak örnekleme (bootstrap) ile
%95 güven aralıkları ve yapılandırmalar arasındaki farkların aralıkları
(eşleştirilmiş bootstrap: aynı örnek indeksleri her iki yapılandırmaya
uygulanır) bulunur.

Çıktılar results/ altında: table4_acc_auc.csv, table5_dependency.csv,
table6_per_generator.csv, gates.csv, hypotheses.csv, params.csv, tables.md
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C  # noqa: E402
from src.utils import load_json  # noqa: E402

FILTERS = ["none", "peak", "control"]


def fast_auc(y, p):
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


def ms(x, d=4):
    x = np.asarray(x, dtype=float)
    return f"{x.mean():.{d}f} ± {x.std(ddof=1) if len(x) > 1 else 0:.{d}f}"


def config_key(r):
    return f"{r['arch']}_{'mod' if r['stem'] == 'modified' else 'std'}_{r['cond']}"


def load_npz(run_dir, cond, flt):
    z = np.load(Path(run_dir) / "eval" / f"{cond}_{flt}.npz", allow_pickle=True)
    return z["probs"], z["labels"].astype(int)


def bootstrap_config(run_dirs, cond, idx_mat):
    """idx_mat: (B, n) bootstrap indeksleri. Her örnek için tohumların ortalaması
    alınmış AUC_none, D döner (B,)."""
    B = len(idx_mat)
    auc0 = np.zeros(B)
    D = np.zeros(B)
    for rd in run_dirs:
        p = {f: load_npz(rd, cond, f) for f in FILTERS}
        y = p["none"][1]
        for b, idx in enumerate(idx_mat):
            yy = y[idx]
            a = {f: fast_auc(yy, p[f][0][idx]) for f in FILTERS}
            auc0[b] += a["none"]
            D[b] += (a["none"] - a["peak"]) - (a["none"] - a["control"])
    return auc0 / len(run_dirs), D / len(run_dirs)


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return f"[{lo:.4f}, {hi:.4f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(C.RUNS_DIR))
    ap.add_argument("--out", default=str(C.RESULTS_DIR))
    ap.add_argument("--n-boot", type=int, default=C.N_BOOTSTRAP)
    ap.add_argument("--tag", default="", help="yalnızca bu ekle biten çalışmalar (ör. smoke)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = []
    for p in sorted(Path(args.runs_dir).iterdir()):
        mj = p / "eval" / "metrics.json"
        if not mj.exists():
            continue
        if args.tag and not p.name.endswith("_" + args.tag):
            continue
        if not args.tag and not re.search(r"_s\d+$", p.name):
            continue   # etiketli (ör. smoke) çalışmaları ana tablolara katma
        r = load_json(mj)
        r["dir"] = str(p)
        info = p / "run_info.json"
        r["info"] = load_json(info) if info.exists() else {}
        runs.append(r)
    if not runs:
        sys.exit("Değerlendirilmiş çalışma bulunamadı.")
    groups = defaultdict(list)
    for r in runs:
        groups[config_key(r)].append(r)
    order = sorted(groups, key=lambda k: (k.split("_")[2], k.split("_")[0], k.split("_")[1]))

    # ---------- ACC / AUC ----------
    rows = []
    for k in order:
        g = groups[k]
        row = {"config": k, "n_seeds": len(g)}
        for ts in ("own", "aligned", "full_raw"):
            if ts in g[0]["tests"]:
                row[f"{ts}_acc"] = ms([r["tests"][ts]["none"]["acc"] for r in g])
                row[f"{ts}_auc"] = ms([r["tests"][ts]["none"]["auc"] for r in g])
        rows.append(row)
    t4 = pd.DataFrame(rows)
    t4.to_csv(out / "table4_acc_auc.csv", index=False)

    # ---------- tepe bağımlılığı + bootstrap ----------
    rng = np.random.RandomState(0)
    n_test = len(load_npz(groups[order[0]][0]["dir"], "K2", "none")[1])
    idx_mat = rng.randint(0, n_test, size=(args.n_boot, n_test))   # ortak (eşleştirilmiş) indeksler
    boot = {}
    rows = []
    for k in order:
        g = groups[k]
        for ts in ("own", "aligned"):
            cond = "K1" if (ts == "own" and g[0]["cond"] == "K1") else "K2"
            if ts == "own" and cond == "K2":
                continue  # K2/K3'te own == aligned
            T = [r["tests"][ts] for r in g]
            row = {"config": k, "test": "K1 (ham)" if cond == "K1" else "K2 (hizalanmış)",
                   "AUC": ms([t["none"]["auc"] for t in T]),
                   "AUC_P": ms([t["peak"]["auc"] for t in T]),
                   "AUC_C": ms([t["control"]["auc"] for t in T]),
                   "dAUC_P": ms([t["delta_auc_peak"] for t in T]),
                   "dAUC_C": ms([t["delta_auc_control"] for t in T]),
                   "D": ms([t["D"] for t in T])}
            if cond == "K2" or len(load_npz(g[0]["dir"], cond, "none")[1]) == n_test:
                b_auc, b_D = bootstrap_config([r["dir"] for r in g], cond, idx_mat)
                row["AUC_CI95"] = ci(b_auc)
                row["D_CI95"] = ci(b_D)
                boot[(k, cond)] = (b_auc, b_D)
            rows.append(row)
    t5 = pd.DataFrame(rows)
    t5.to_csv(out / "table5_dependency.csv", index=False)

    # ---------- üretici bazında AUC (hizalanmış test, filtresiz) ----------
    rows = []
    for k in order:
        g = groups[k]
        row = {"config": k}
        for gen in C.GENERATORS:
            v = [r["tests"]["aligned"]["none"]["auc_per_generator"].get(gen, np.nan) for r in g]
            row[gen] = ms(v)
            vp = [r["tests"]["aligned"]["none"]["auc_per_generator"].get(gen, np.nan)
                  - r["tests"]["aligned"]["peak"]["auc_per_generator"].get(gen, np.nan) for r in g]
            row[f"{gen}_dAUC_P"] = ms(vp)
        rows.append(row)
    t6 = pd.DataFrame(rows)
    t6.to_csv(out / "table6_per_generator.csv", index=False)

    # ---------- Kapı ağırlıkları ----------
    rows = []
    for k in order:
        g = groups[k]
        if g[0]["arch"] != "dual":
            continue
        t = [r["tests"]["aligned"]["none"] for r in g]
        rows.append({"config": k, "a_f_mean": ms([x["gate_af_mean"] for x in t]),
                     "a_f_real": ms([x["gate_af_real"] for x in t]),
                     "a_f_fake": ms([x["gate_af_fake"] for x in t]),
                     "a_f_peakfiltered": ms([r["tests"]["aligned"]["peak"]["gate_af_mean"] for r in g])})
    gates = pd.DataFrame(rows)
    gates.to_csv(out / "gates.csv", index=False)

    # ---------- Parametre sayıları / süre ----------
    rows = []
    for k in order:
        g = groups[k]
        rows.append({"config": k,
                     "params_M": round(g[0]["info"].get("params_total", np.nan) / 1e6, 3),
                     "best_epoch": ms([r["info"].get("best_epoch", np.nan) for r in g], 1),
                     "train_hours_total": round(sum(r["info"].get("train_seconds", 0) for r in g) / 3600, 2)})
    params = pd.DataFrame(rows)
    params.to_csv(out / "params.csv", index=False)

    # ---------- Öngörüler (hizalanmış test kümesinde eşleştirilmiş bootstrap) ----------
    def diff(name, a, b, what="D"):
        if (a, "K2") not in boot or (b, "K2") not in boot:
            return None
        j = 1 if what == "D" else 0
        d = boot[(a, "K2")][j] - boot[(b, "K2")][j]
        return {"hypothesis": name, "comparison": f"{what}[{a}] - {what}[{b}]",
                "mean": round(float(d.mean()), 4), "CI95": ci(d),
                "significant(>0)": bool(np.percentile(d, 2.5) > 0)}

    hyp = []
    for arch in ("dual_mod", "spatial_mod"):
        hyp.append(diff("Ö1", f"{arch}_K1", f"{arch}_K2"))
        hyp.append(diff("Ö3", f"{arch}_K2", f"{arch}_K3"))
    for cond in ("K1", "K2", "K3"):
        hyp.append(diff("Ö4", f"dual_mod_{cond}", f"spatial_mod_{cond}"))
        for arch in ("dual_mod", "spatial_mod"):
            if (f"{arch}_{cond}", "K2") in boot:
                d = boot[(f"{arch}_{cond}", "K2")][1]
                hyp.append({"hypothesis": "Ö2", "comparison": f"D[{arch}_{cond}] > 0",
                            "mean": round(float(d.mean()), 4), "CI95": ci(d),
                            "significant(>0)": bool(np.percentile(d, 2.5) > 0)})
    hyp.append(diff("giriş katmanı", "spatial_mod_K3", "spatial_std_K3", what="AUC"))
    hyp.append(diff("frekans kolu (AUC)", "dual_mod_K3", "spatial_mod_K3", what="AUC"))
    hyp = pd.DataFrame([h for h in hyp if h])
    hyp.to_csv(out / "hypotheses.csv", index=False)

    with open(out / "tables.md", "w", encoding="utf-8") as f:
        for title, t in [("ACC / AUC (ortalama ± std, 3 tohum)", t4),
                         ("Tepe bağımlılığı (ΔAUC, D) ve %95 bootstrap GA", t5),
                         ("Üretici bazında AUC (hizalanmış test)", t6),
                         ("Kapı ağırlıkları a_f (hizalanmış test)", gates),
                         ("Öngörüler – eşleştirilmiş bootstrap (hizalanmış test)", hyp),
                         ("Parametre sayısı / eğitim süresi", params)]:
            f.write(f"## {title}\n\n{t.to_markdown(index=False)}\n\n")
    print(open(out / "tables.md", encoding="utf-8").read())


if __name__ == "__main__":
    main()
