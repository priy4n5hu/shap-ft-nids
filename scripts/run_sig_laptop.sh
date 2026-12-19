#!/bin/bash
# Main evaluation (80 flows, 500 SHAP samples) for the five "sig" models:
# seeds 50-52 on NSL-KDD and 50-51 on NF-UNSW-NB15-v2. Each run first checks that the
# model reproduces its stored test results. Takes about 30 minutes per NSL-KDD model
# and 70 per NF-UNSW-NB15-v2 model on a laptop CPU.
# Needs the prepared datasets in data/ and the released weights in weights/.
# New results go to results_rev/, not to the stored ones in results/.
set -u
cd "$(dirname "$0")/.."   # repository folder

run() {  # dataset, label
  case $1 in nsl) pre="" ;; nfunsw) pre="nf_unsw_" ;; esac
  seed=${2: -2}
  echo "=== START $1 $2 $(date) ==="
  python revision_eval_fo.py --dataset "$1" --label "$2" \
      --weights "weights/${pre}baseline_model_seed$seed.weights.h5" \
      --expect "results/detection/${pre}baseline_results_seed$seed.json" \
      --feature-order "feature_orders/$1_laptop.json" \
      --n-per-class 40 --sigmas 0.03 --out-dir results_rev
  echo "=== END $1 $2 rc=$? $(date) ==="
}

for label in sig50 sig51 sig52; do run nsl $label; done
for label in sig50 sig51; do run nfunsw $label; done
