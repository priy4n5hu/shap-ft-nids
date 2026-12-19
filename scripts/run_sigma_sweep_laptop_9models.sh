#!/bin/bash
# Sigma sweep, 9 models, 20 flows per model: stability at sigma = 0.01, 0.03, 0.05, 0.1.
# Uses the same flow and background seeds as the main runs. Takes about 2-2.5 hours
# on a laptop CPU.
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
      --n-per-class 10 --sigmas 0.01,0.03,0.05,0.1 --out-dir results_rev
  echo "=== END $1 $2 rc=$? $(date) ==="
}

for label in lap47 lap48 sig50 sig51 sig52; do run nsl $label; done
for label in lap42 lap46 sig50 sig51; do run nfunsw $label; done
