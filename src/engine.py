"""Eğitim döngüsü ve tahmin fonksiyonları."""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm

from .spectral import apply_notch, log_magnitude_spectrum


def train_one_epoch(model, loader, opt, device, amp=False):
    model.train()
    tot, n = 0.0, 0
    for x, y, _ in tqdm(loader, leave=False, desc="train"):
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logit = model(x)
        loss = F.binary_cross_entropy_with_logits(logit.float(), y)   # ikili çapraz entropi
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tot += loss.item() * len(y)
        n += len(y)
    return tot / max(n, 1)


@torch.no_grad()
def predict(model, loader, device, mask=None, amp=False):
    """5 parçalı test: her parçanın olasılıkları ortalanır.
    mask verilirse her parçaya çentik filtresi uygulanır.
    Dönen: probs, labels, indices, gate_af (dual için; yoksa NaN), loss"""
    model.eval()
    P, Y, I, G = [], [], [], []
    for x, y, idx in tqdm(loader, leave=False, desc="eval"):
        b, k = x.shape[:2]
        x = x.view(b * k, *x.shape[2:]).to(device)
        if mask is not None:
            x = apply_notch(x, mask)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logit, a = model(x, return_gates=True)
        p = torch.sigmoid(logit.float()).view(b, k).mean(1).cpu()
        P.append(p)
        Y.append(y)
        I.append(idx)
        G.append(a[:, 1].float().view(b, k).mean(1).cpu() if a is not None else torch.full((b,), float("nan")))
    probs = torch.cat(P).numpy()
    labels = torch.cat(Y).numpy()
    eps = 1e-7
    loss = float(-np.mean(labels * np.log(probs + eps) + (1 - labels) * np.log(1 - probs + eps)))
    return probs, labels, torch.cat(I).numpy(), torch.cat(G).numpy(), loss


def metrics(probs, labels, thr=0.5):
    out = {"acc": float(accuracy_score(labels, probs >= thr))}
    out["auc"] = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) == 2 else float("nan")
    return out


@torch.no_grad()
def spectrum_stats(loader, device, max_batches=100):
    """Frekans kolu standartlaştırması için eğitim spektrumlarının ortalama/std'si."""
    s, s2, n = 0.0, 0.0, 0
    for bi, (x, _, _) in enumerate(loader):
        if bi >= max_batches:
            break
        S = log_magnitude_spectrum(x.to(device)).cpu().double()   # MPS float64 desteklemez
        s += S.sum().item()
        s2 += (S ** 2).sum().item()
        n += S.numel()
    mean = s / n
    std = max((s2 / n - mean ** 2) ** 0.5, 1e-6)
    return mean, std
