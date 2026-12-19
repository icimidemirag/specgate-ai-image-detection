"""Veri yükleyiciler.

Eğitim: 128x128 rastgele kırpma + 0,5 olasılıkla yatay çevirme
        (+ K3'te 0,5 olasılıkla QF∈[70,100] JPEG, her iki sınıfa).
Test/doğrulama: 4 köşe + merkez = 5 parça (FiveCrop).
Çıktı tensörleri [0,1] aralığındadır; normalizasyon model içindedir.
"""
import random

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from . import config as C
from .jpeg_utils import jpeg_compress


def load_manifest(cond: str, split: str, data_dir=C.DATA_DIR, limit: int = 0, seed: int = 0):
    """cond: K1 -> ham, K2/K3 -> hizalanmış. 'full_raw' -> tüm test kümesi (ham)."""
    if cond == "full_raw":
        df = pd.read_csv(data_dir / "manifest_test_full_raw.csv")
    else:
        name = "K1" if cond == "K1" else "K2"
        df = pd.read_csv(data_dir / f"manifest_{name}.csv")
    df = df[df.split == split].reset_index(drop=True)
    if limit and len(df) > limit:   # hızlı deneme için dengeli alt küme
        df = (df.groupby(["generator", "label"]).sample(frac=limit / len(df), random_state=seed)
                .reset_index(drop=True))
    return df


class ImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool, jpeg_aug: bool = False, crop: int = C.CROP):
        self.paths = df.path.tolist()
        self.labels = df.label.astype(int).tolist()
        self.gens = df.generator.tolist()
        self.train, self.jpeg_aug, self.crop = train, jpeg_aug, crop

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        c = self.crop
        if self.train:
            w, h = img.size
            x, y = random.randint(0, w - c), random.randint(0, h - c)
            img = img.crop((x, y, x + c, y + c))
            if random.random() < 0.5:
                img = TF.hflip(img)
            if self.jpeg_aug and random.random() < C.JPEG_AUG_P:
                img = jpeg_compress(img, random.randint(*C.JPEG_AUG_QF))
            x = TF.to_tensor(img)                                  # (3,c,c)
        else:
            x = torch.stack([TF.to_tensor(p) for p in TF.five_crop(img, c)])  # (5,3,c,c)
        return x, torch.tensor(self.labels[i], dtype=torch.float32), i


def _worker_init(wid):
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed + wid)


def make_loader(df, train, jpeg_aug=False, batch_size=C.BATCH_SIZE, workers=4, seed=0):
    ds = ImageDataset(df, train=train, jpeg_aug=jpeg_aug)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size if train else max(1, batch_size // 2),
                      shuffle=train, num_workers=workers, drop_last=train,
                      worker_init_fn=_worker_init, generator=g,
                      persistent_workers=workers > 0, pin_memory=False)
