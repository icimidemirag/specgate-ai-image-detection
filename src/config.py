"""Proje genelindeki sabitler ve hiperparametreler."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Ortam değişkenleriyle değiştirilebilir (ör. veriyi harici diskte tutmak için)
DATA_DIR = Path(os.environ.get("AIGEN_DATA", ROOT / "data"))          # manifest ve önişlenmiş dosyalar
RUNS_DIR = Path(os.environ.get("AIGEN_RUNS", ROOT / "runs"))          # checkpoint ve eğitim günlükleri
RESULTS_DIR = Path(os.environ.get("AIGEN_RESULTS", ROOT / "results")) # tablolar
FIG_DIR = Path(os.environ.get("AIGEN_FIGURES", ROOT / "figures"))     # şekiller

GENERATORS = ["ADM", "BigGAN", "GLIDE", "Midjourney", "SD V1.5", "VQDM", "Wukong"]

# --- Ön işleme ---
CROP = 128                 # parça boyutu
MIN_SIDE = 128             # kısa kenarı bundan küçük görüntüler çıkarılır
ALIGN_QF = 96              # K2 hizalama kalitesi
VAL_FRACTION = 0.10        # eğitim bölümünden ayrılan doğrulama oranı
SPLIT_SEED = 0             # bölümleme / örnekleme tohumu (sabit)

# --- K3 JPEG artırımı ---
JPEG_AUG_P = 0.5
JPEG_AUG_QF = (70, 100)

# --- Spektral maskeler ---
GRID = 8                   # 8 ve 16 piksel periyotlu tepeler -> 128/16=8 katları
LOW_FREQ_RADIUS = 16       # merkeze uzaklığı bundan küçük noktalar silinmez
CONTROL_SHIFT = 4          # kontrol maskesi kaydırması

# --- Eğitim ---
LR = 1e-4
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 32
MAX_EPOCHS = 20
PATIENCE = 5
DROPOUT = 0.3
FUSION_DIM = 256
FREQ_CHANNELS = (32, 64, 128, 256)
SEEDS = (0, 1, 2)

# ImageNet normalizasyonu (uzamsal kol)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

N_BOOTSTRAP = 1000
