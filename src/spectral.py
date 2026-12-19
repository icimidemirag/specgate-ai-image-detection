"""Fourier spektrumu, tepe maskesi M_P, kontrol maskesi M_C ve çentik filtresi.

Koordinatlar: sıfır frekans merkezde (fftshift), u, v ∈ [-N/2, N/2-1].
Maske değeri 0 olan katsayılar silinir, 1 olanlar korunur.
"""
import numpy as np
import torch

from . import config as C


def _centered_coords(n: int):
    k = np.arange(n) - n // 2          # fftshift sonrası indeks -> frekans
    v, u = np.meshgrid(k, k, indexing="ij")  # satır=v, sütun=u
    return u, v


def peak_mask(n: int = C.CROP, grid: int = C.GRID, r_min: float = C.LOW_FREQ_RADIUS) -> np.ndarray:
    """M_P: u ve v'nin ikisi de `grid`'in katı olan ve merkeze uzaklığı >= r_min
    olan noktalarda 0. N=128 için 8'in katları hem 8 (16'nın katları) hem de
    16 (8'in katları) piksel periyotlu JPEG tepelerini kapsar."""
    u, v = _centered_coords(n)
    r = np.sqrt(u ** 2 + v ** 2)
    hit = (u % grid == 0) & (v % grid == 0) & (r >= r_min)
    return (~hit).astype(np.float32)


def control_mask(n: int = C.CROP, grid: int = C.GRID, shift: int = C.CONTROL_SHIFT,
                 r_min: float = C.LOW_FREQ_RADIUS) -> np.ndarray:
    """M_C: aynı ızgaranın her iki eksende `shift` kaydırılmış hali
    (u ≡ v ≡ shift mod grid) + eksenler üzerinde (u=0 veya v=0) diğer ekseni
    shift kaydırılmış noktalar. Aynı düşük frekans sınırı uygulanır."""
    u, v = _centered_coords(n)
    r = np.sqrt(u ** 2 + v ** 2)
    off = ((u % grid == shift) & (v % grid == shift))
    axes = ((u == 0) & (v % grid == shift)) | ((v == 0) & (u % grid == shift))
    hit = (off | axes) & (r >= r_min)
    return (~hit).astype(np.float32)


def get_mask(name: str, n: int = C.CROP):
    if name in (None, "none"):
        return None
    if name == "peak":
        return peak_mask(n)
    if name == "control":
        return control_mask(n)
    raise ValueError(name)


def _fft_safe(fn, x):
    """Bazı PyTorch sürümlerinde FFT MPS'te desteklenmeyebilir -> CPU'ya düş."""
    try:
        return fn(x)
    except (RuntimeError, NotImplementedError):
        return fn(x.cpu()).to(x.device)


def log_magnitude_spectrum(x: torch.Tensor) -> torch.Tensor:
    """x: (B,3,H,W) [0,1] RGB -> (B,1,H,W) log(1+|F|), merkezlenmiş.
    Gri seviye: ITU-R BT.601 ağırlıkları."""
    w = torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    g = (x * w).sum(1, keepdim=True)

    def f(t):
        F = torch.fft.fftshift(torch.fft.fft2(t.float(), norm="backward"), dim=(-2, -1))
        return torch.log1p(F.abs())

    return _fft_safe(f, g).to(x.dtype)


def apply_notch(x: torch.Tensor, mask) -> torch.Tensor:
    """Çentik filtresi: her renk kanalına x̃_c = IDFT{ M ⊙ DFT{x_c} }.
    mask: (H,W) numpy/tensor veya None. Çıktı kırpılmaz (filtre doğrusal)."""
    if mask is None:
        return x
    m = torch.as_tensor(mask, dtype=torch.float32)

    def f(t):
        mm = m.to(t.device)
        F = torch.fft.fftshift(torch.fft.fft2(t.float()), dim=(-2, -1))
        F = F * mm
        out = torch.fft.ifft2(torch.fft.ifftshift(F, dim=(-2, -1)))
        return out.real

    return _fft_safe(f, x).to(x.dtype)


def mask_energy(images: torch.Tensor, mask: np.ndarray) -> float:
    """Maskenin sildiği katsayıların ortalama log-genliği
    (tepe ve kontrol maskelerinin eşleştirilmesi için). images: (B,3,H,W), [0,1].
    0-255 piksel ölçeği kullanılır
    (modelde spektrum zaten standartlaştırıldığından ölçek eğitimi etkilemez)."""
    S = log_magnitude_spectrum(images * 255.0)[:, 0]  # (B,H,W)
    sel = torch.as_tensor(mask == 0)
    return float(S[:, sel].mean())
