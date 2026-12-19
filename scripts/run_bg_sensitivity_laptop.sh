#!/bin/bash
# Sensitivity to the KernelSHAP background, 9 models, 20 flows per model.
# Same models, flows and settings as the sigma sweep at sigma = 0.03, but with a
# class-balanced background (20 benign + 20 attack flows) instead of a random one,
# so the two can be compared flow by flow. Takes about 1.5-2 hours on a laptop CPU.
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
      --n-per-class 10 --sigmas 0.03 --bg-mode stratified --out-dir results_rev
  echo "=== END $1 $2 rc=$? $(date) ==="
}

for label in lap47 lap48 sig50 sig51 sig52; do run nsl $label; done
for label in lap42 lap46 sig50 sig51; do run nfunsw $label; done
