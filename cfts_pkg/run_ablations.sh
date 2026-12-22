#!/usr/bin/env bash
# Optional experiments for the paper. Each block writes to its OWN output folder so nothing is mixed.
# Usage:  DATA=./dataset SODRA_FILE=./dataset/dataset-sodra2.xlsx SODRA_TARGET=412A1051_MV bash run_ablations.sh [band|mutable|lam|margin|all]
set -euo pipefail
DATA=${DATA:-./dataset}
SODRA_FILE=${SODRA_FILE:-./dataset/dataset-sodra2.xlsx}
SODRA_TARGET=${SODRA_TARGET:-412A1051_MV}
SEEDS=${SEEDS:-0,1,2,3,4}
WHAT=${1:-all}
run() { python run_experiment.py --data-root "$DATA" --seeds "$SEEDS" "$@"; }

# A. Different target band: explain a less extreme set of windows (NN5 had 99% violating windows).
if [[ $WHAT == band || $WHAT == all ]]; then
  for ds in nn5 tourism sp500 cif2016; do
    run --dataset "$ds" --band percentile:0.1,0.9 --out ./out_band_10_90
  done
fi

# B. Actionability: only the LAST 10 input steps may be edited.
if [[ $WHAT == mutable || $WHAT == all ]]; then
  for ds in cif2016 nn5 tourism; do
    run --dataset "$ds" --mutable-last 10 --out ./out_mutable10
  done
  run --dataset sodra --sodra-file "$SODRA_FILE" --sodra-target "$SODRA_TARGET" --band abs:18,25 \
      --mutable-last 10 --out ./out_mutable10
fi

# C. Smoothness weight of the QP objective (lam = 0, 1 (default, = main runs), 10): QP methods only.
if [[ $WHAT == lam || $WHAT == all ]]; then
  for lam in 0 10; do
    for ds in nn5 tourism; do
      run --dataset "$ds" --methods qp1,qp3 --qp-lam "$lam" --out "./out_lam${lam}"
    done
  done
fi

# D. Can a larger margin / more iterations close the robustness gap of qp3 vs forecastcf_ens on NN5?
if [[ $WHAT == margin || $WHAT == all ]]; then
  for m in 0.02 0.05; do
    run --dataset nn5 --methods forecastcf_ens,qp3 --margin "$m" --qp-max-iter 12 --out "./out_margin${m}"
  done
fi

# E. Feasible box: widen the box (default 0.1 x training range) to see whether it causes the "unreachable" instances / the M4 edit size.
#    Compare with ./out (box 0.1). ForecastCF clips to the same box, so it is run too.
if [[ $WHAT == box || $WHAT == all ]]; then
  for pad in 0.5 1.0; do
    for ds in tourism m4_finance nn5 sp500; do
      run --dataset "$ds" --methods forecastcf,forecastcf_ens,qp1,qp3 --box-pad "$pad" --out "./out_box${pad}"
    done
  done
fi

echo "Now aggregate each folder, e.g.:  python aggregate.py --out ./out_band_10_90"
