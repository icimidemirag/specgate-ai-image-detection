#!/usr/bin/env bash
# 18 ana eğitim (2 model x 3 koşul x 3 tohum)
#                  + 3 ablasyon (standart giriş katmanlı ResNet-18, K3) = 21 eğitim.
# Yarıda kesilirse yeniden çalıştırın: tamamlanmış (run_info.json'ı olan) eğitimler atlanır.
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1
WORKERS=${WORKERS:-6}
RUNS=${AIGEN_RUNS:-runs}

train () {  # arch stem cond seed
  local tag; [[ $2 == modified ]] && tag=mod || tag=std
  local name="$1_${tag}_$3_s$4"
  if [[ -f "$RUNS/$name/run_info.json" ]]; then echo "[atla] $name"; return; fi
  python scripts/02_train.py --arch "$1" --stem "$2" --cond "$3" --seed "$4" --workers "$WORKERS" \
    2>&1 | tee "logs/train_${name}.log" | grep -vE "it/s|s/it"
}

mkdir -p "$RUNS" logs
for seed in 0 1 2; do
  for cond in K1 K2 K3; do
    for arch in dual spatial; do
      train "$arch" modified "$cond" "$seed"
    done
  done
  train spatial standard K3 "$seed"
done

python scripts/03_evaluate.py --all --workers "$WORKERS"
python scripts/04_aggregate.py
python scripts/05_figures.py all
python scripts/08_error_analysis.py
