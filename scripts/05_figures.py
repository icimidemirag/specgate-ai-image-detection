"""Şekiller.

  python scripts/05_figures.py samples   # örnek parçalar + ortalama spektrumlar (K1/K2)
  python scripts/05_figures.py masks     # maskeler + maske enerji kontrolü
  python scripts/05_figures.py curves    # kayıp / doğrulama AUC eğrileri (runs/*/history.csv)
  python scripts/05_figures.py spectra   # üretici bazında ortalama spektrum farkları
  python scripts/05_figures.py gates     # kapı ağırlığı a_f dağılımları
  python scripts/05_figures.py gradcam   # Grad-CAM örnekleri
  python scripts/05_figures.py all
"""
import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision.transforms import functional as TF  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C  # noqa: E402
from src.datasets import load_manifest  # noqa: E402
from src.models import build_model  # noqa: E402
from src.spectral import apply_notch, control_mask, log_magnitude_spectrum, mask_energy, peak_mask  # noqa: E402
from src.utils import get_device, save_json  # noqa: E402

plt.rcParams.update({"font.size": 9, "savefig.dpi": 300, "savefig.bbox": "tight"})
EXT = [-64, 63, 63, -64]


def center_crop(path, c=C.CROP):
    with Image.open(path) as im:
        return TF.to_tensor(TF.center_crop(im.convert("RGB"), c))


def mean_spectrum(paths, max_n=500):
    acc, n = None, 0
    for p in paths[:max_n]:
        S = log_magnitude_spectrum(center_crop(p)[None])[0, 0].double()
        acc = S if acc is None else acc + S
        n += 1
    return (acc / n).numpy()


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / f"{name}.png")
    fig.savefig(C.FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"[kaydedildi] figures/{name}.png")


def fig_samples(args):
    k1 = load_manifest("K1", "test")
    k2 = load_manifest("K2", "test")
    rng = np.random.RandomState(args.seed)
    fig = plt.figure(figsize=(12, 5))
    srcs = [("Gerçek", k1[k1.label == 0])] + [(g, k1[(k1.label == 1) & (k1.generator == g)]) for g in C.GENERATORS]
    for i, (t, d) in enumerate(srcs):
        ax = fig.add_subplot(2, 8, i + 1)
        ax.imshow(center_crop(d.path.iloc[rng.randint(len(d))]).permute(1, 2, 0))
        ax.set_title(t)
        ax.axis("off")
    panels = [("K1 – gerçek", k1[k1.label == 0]), ("K1 – üretilmiş", k1[k1.label == 1]),
              ("K2 – gerçek (QF 96)", k2[k2.label == 0]), ("K2 – üretilmiş (QF 96)", k2[k2.label == 1])]
    for i, (t, d) in enumerate(panels):
        ax = fig.add_subplot(2, 4, 5 + i)
        S = mean_spectrum(d.sample(frac=1, random_state=args.seed).path.tolist())
        ax.imshow(S, cmap="magma", extent=EXT)
        ax.set_title(t)
    _save(fig, "fig2_samples_spectra")


def fig_masks(args):
    k2 = load_manifest("K2", "test")
    k1 = load_manifest("K1", "test")
    real = k2[(k2.label == 0) & (k2.generator == "ADM")]
    x = center_crop(real.path.iloc[args.seed % len(real)])[None]
    MP, MC = peak_mask(), control_mask()
    S = log_magnitude_spectrum(x)[0, 0].numpy()
    removed = (x - apply_notch(x, MP))[0]
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
    ax[0].imshow(x[0].permute(1, 2, 0))
    ax[0].set_title("(a) 128×128 görüntü parçası")
    ax[0].axis("off")
    for a, M, t, col in [(ax[1], MP, "(b) Spektrum ve tepe maskesi $M_P$", "cyan"),
                         (ax[2], MC, "(c) Spektrum ve kontrol maskesi $M_C$", "lime")]:
        a.imshow(S, cmap="gray", extent=EXT)
        vv, uu = np.where(M == 0)
        a.scatter(uu - 64, vv - 64, s=4, c=col)
        a.set_title(t)
        a.set_xlabel("u")
        a.set_ylabel("v", rotation=0, labelpad=8)
    r = removed.mean(0).numpy()
    lim = np.abs(r).max()
    ax[3].imshow(r, cmap="coolwarm", vmin=-lim, vmax=lim)
    ax[3].set_title("(d) Tepe filtresinin sildiği bileşen")
    ax[3].axis("off")
    _save(fig, "fig3_masks")

    # maske enerji kontrolü
    def stack(paths):
        return torch.stack([center_crop(p) for p in paths])
    rs = stack(k2[k2.label == 0].sample(n=min(500, (k2.label == 0).sum()), random_state=0).path)
    fs = stack(k1[k1.label == 1].sample(n=min(500, (k1.label == 1).sum()), random_state=0).path)
    res = {"n_removed_peak": int((MP == 0).sum()), "n_removed_control": int((MC == 0).sum()),
           "frac_peak": float((MP == 0).mean()), "frac_control": float((MC == 0).mean()),
           "real_qf96_mean_logmag_peak": mask_energy(rs, MP), "real_qf96_mean_logmag_control": mask_energy(rs, MC),
           "fake_raw_mean_logmag_peak": mask_energy(fs, MP), "fake_raw_mean_logmag_control": mask_energy(fs, MC)}
    save_json(res, C.RESULTS_DIR / "mask_energy.json")
    print(res)


def fig_curves(args):
    runs = sorted(p for p in C.RUNS_DIR.iterdir() if (p / "history.csv").exists()
                  and re.search(r"_s\d+$", p.name))
    if not runs:
        print("history.csv bulunamadı")
        return
    configs = sorted({"_".join(p.name.split("_")[:3]) for p in runs})
    fig, axes = plt.subplots(2, len(configs), figsize=(3.2 * len(configs), 5.5), squeeze=False)
    for j, cfg in enumerate(configs):
        for p in [r for r in runs if r.name.startswith(cfg + "_s")]:
            h = pd.read_csv(p / "history.csv")
            s = p.name.split("_")[-1]
            axes[0, j].plot(h.epoch, h.train_loss, "-", label=f"eğitim {s}")
            axes[0, j].plot(h.epoch, h.val_loss, "--", label=f"doğrulama {s}")
            axes[1, j].plot(h.epoch, h.val_auc, "-o", ms=2, label=s)
        axes[0, j].set_title(cfg)
        axes[1, j].set_xlabel("epoch")
    axes[0, 0].set_ylabel("BCE kaybı")
    axes[1, 0].set_ylabel("doğrulama AUC")
    axes[0, -1].legend(fontsize=6)
    _save(fig, "fig_loss_curves")


def fig_spectra(args):
    fig, axes = plt.subplots(2, len(C.GENERATORS) + 1, figsize=(2.2 * (len(C.GENERATORS) + 1), 4.6))
    for i, cond in enumerate(("K1", "K2")):
        df = load_manifest(cond, "test")
        Sr = mean_spectrum(df[df.label == 0].sample(frac=1, random_state=0).path.tolist())
        axes[i, 0].imshow(Sr, cmap="magma", extent=EXT)
        axes[i, 0].set_title(f"{cond} gerçek")
        for j, g in enumerate(C.GENERATORS):
            Sf = mean_spectrum(df[(df.label == 1) & (df.generator == g)].path.tolist())
            d = Sf - Sr
            lim = np.percentile(np.abs(d), 99)
            axes[i, j + 1].imshow(d, cmap="coolwarm", vmin=-lim, vmax=lim, extent=EXT)
            axes[i, j + 1].set_title(f"{cond} {g} − gerçek", fontsize=7)
    for a in axes.ravel():
        a.set_xticks([])
        a.set_yticks([])
    _save(fig, "fig5_mean_spectra")


def fig_gates(args):
    data, labels = [], []
    for cond in ("K1", "K2", "K3"):
        for cls, name in ((0, "gerçek"), (1, "üretilmiş")):
            vals = []
            for p in sorted(C.RUNS_DIR.glob(f"dual_mod_{cond}_s*")):
                if not re.search(r"_s\d+$", p.name):
                    continue
                f = p / "eval" / "K2_none.npz"
                if f.exists():
                    z = np.load(f, allow_pickle=True)
                    vals.append(z["gate_af"][z["labels"] == cls])
            if vals:
                data.append(np.concatenate(vals))
                labels.append(f"{cond}\n{name}")
    if not data:
        print("Değerlendirilmiş dual model yok")
        return
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.set_ylabel("frekans kolu ağırlığı $a_f$")
    ax.set_title("Hizalanmış test kümesinde kapı ağırlıkları")
    _save(fig, "fig6_gates")


class GradCAM:
    def __init__(self, model):
        self.model = model
        layer = model.spatial.last_conv
        self.h1 = layer.register_forward_hook(lambda m, i, o: setattr(self, "act", o))
        self.h2 = layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grad", go[0]))

    def __call__(self, x):
        self.model.zero_grad()
        logit = self.model(x)
        # tahmin edilen sınıfa göre: üretilmiş -> +logit, gerçek -> -logit
        sign = torch.where(logit.detach() >= 0, 1.0, -1.0)
        (sign * logit).sum().backward()
        w = self.grad.mean((2, 3), keepdim=True)
        cam = torch.relu((w * self.act).sum(1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        lo = cam.amin((2, 3), keepdim=True)
        cam = (cam - lo) / (cam.amax((2, 3), keepdim=True) - lo + 1e-8)
        return cam[:, 0].detach().cpu(), torch.sigmoid(logit).detach().cpu()


def fig_gradcam(args):
    device = get_device("cpu")
    run_names = args.runs or [f"dual_mod_{c}_s0" for c in ("K1", "K2", "K3")]
    runs = [C.RUNS_DIR / r for r in run_names if (C.RUNS_DIR / r / "best.pt").exists()]
    if not runs:
        print("Grad-CAM için checkpoint bulunamadı")
        return
    df = load_manifest("K2", "test")
    rng = np.random.RandomState(args.seed)
    picks = [df[df.label == 0].iloc[rng.randint((df.label == 0).sum())]] + \
            [df[(df.label == 1) & (df.generator == g)].iloc[0] for g in ("ADM", "Midjourney", "SD V1.5")]
    x = torch.stack([center_crop(p.path) for p in picks])
    fig, axes = plt.subplots(len(runs) + 1, len(picks), figsize=(2.3 * len(picks), 2.3 * (len(runs) + 1)))
    for j, p in enumerate(picks):
        axes[0, j].imshow(x[j].permute(1, 2, 0))
        axes[0, j].set_title("gerçek" if p.label == 0 else p.generator)
    for i, rd in enumerate(runs):
        ck = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
        m = build_model(ck["args"]["arch"], ck["args"]["stem"], pretrained=False)
        m.load_state_dict(ck["model"])
        m.to(device).eval()
        cam, prob = GradCAM(m)(x.to(device).requires_grad_(False))
        for j in range(len(picks)):
            axes[i + 1, j].imshow(x[j].permute(1, 2, 0))
            axes[i + 1, j].imshow(cam[j], cmap="jet", alpha=0.45)
            axes[i + 1, j].set_title(f"{rd.name.split('_')[2]}  p={prob[j]:.2f}", fontsize=8)
    for a in axes.ravel():
        a.axis("off")
    _save(fig, "fig7_gradcam")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["samples", "masks", "curves", "spectra", "gates", "gradcam", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", nargs="*", default=None, help="gradcam için çalışma adları")
    args = ap.parse_args()
    fns = dict(samples=fig_samples, masks=fig_masks, curves=fig_curves, spectra=fig_spectra,
               gates=fig_gates, gradcam=fig_gradcam)
    for k in (fns if args.what == "all" else [args.what]):
        fns[k](args)


if __name__ == "__main__":
    main()
