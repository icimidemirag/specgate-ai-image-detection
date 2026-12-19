"""SpecGate ve karşılaştırma modellerinin mimarileri.

- SpatialBranch : ResNet-18, giriş katmanı 3x3/adım 1, maxpool yok ("modified")
                  veya standart 7x7/adım 2 + maxpool ("standard").
- FrequencyBranch: log|F| -> 4 blok (Conv3x3+BN+ReLU+MaxPool) 32-64-128-256 -> GAP.
- DetectorModel  : arch="dual"    -> kapılı birleştirme (SpecGate)
                   arch="spatial" -> yalnızca uzamsal kol, aynı sınıflandırıcı.
Model girdisi [0,1] aralığında RGB'dir; normalizasyonlar model içindedir.
Böylece test sırasındaki çentik filtresi her iki kolun gördüğü görüntüye
birlikte uygulanmış olur.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from . import config as C
from .spectral import log_magnitude_spectrum


class SpatialBranch(nn.Module):
    out_dim = 512

    def __init__(self, stem: str = "modified", pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet18(weights=weights)
        if stem == "modified":
            # yeni ilk katman rastgele başlatılır, maxpool kaldırılır
            net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            nn.init.kaiming_normal_(net.conv1.weight, mode="fan_out", nonlinearity="relu")
            net.maxpool = nn.Identity()
        elif stem != "standard":
            raise ValueError(stem)
        net.fc = nn.Identity()
        self.net = net
        self.register_buffer("mean", torch.tensor(C.IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(C.IMAGENET_STD).view(1, 3, 1, 1))

    @property
    def last_conv(self):
        return self.net.layer4  # Grad-CAM hedef katmanı

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


class FrequencyBranch(nn.Module):
    def __init__(self, channels=C.FREQ_CHANNELS):
        super().__init__()
        layers, cin = [], 1
        for c in channels:
            layers += [nn.Conv2d(cin, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            cin = c
        self.features = nn.Sequential(*layers)
        self.out_dim = cin
        # eğitim kümesinden hesaplanan spektrum ortalaması / std'si (skaler)
        self.register_buffer("spec_mean", torch.tensor(0.0))
        self.register_buffer("spec_std", torch.tensor(1.0))

    def spectrum(self, x):
        return log_magnitude_spectrum(x)

    def forward(self, x):
        s = (self.spectrum(x) - self.spec_mean) / self.spec_std
        return F.adaptive_avg_pool2d(self.features(s), 1).flatten(1)


class DetectorModel(nn.Module):
    def __init__(self, arch: str = "dual", stem: str = "modified", pretrained: bool = True,
                 fusion_dim: int = C.FUSION_DIM, dropout: float = C.DROPOUT):
        super().__init__()
        self.arch = arch
        self.spatial = SpatialBranch(stem, pretrained)
        self.Ps = nn.Linear(self.spatial.out_dim, fusion_dim)
        if arch == "dual":
            self.freq = FrequencyBranch()
            self.Pf = nn.Linear(self.freq.out_dim, fusion_dim)
            self.gate = nn.Linear(2 * fusion_dim, 2)        # W, b
        elif arch != "spatial":
            raise ValueError(arch)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(fusion_dim, 1)

    def forward(self, x, return_gates: bool = False):
        hs = self.Ps(self.spatial(x))
        if self.arch == "dual":
            hf = self.Pf(self.freq(x))
            a = torch.softmax(self.gate(torch.cat([hs, hf], 1)), dim=1)   # [a_s, a_f]
            z = a[:, :1] * hs + a[:, 1:] * hf
        else:
            z, a = hs, None
        logit = self.fc(self.dropout(z)).squeeze(1)
        return (logit, a) if return_gates else logit


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, train


def build_model(arch, stem, pretrained=True):
    return DetectorModel(arch=arch, stem=stem, pretrained=pretrained)
