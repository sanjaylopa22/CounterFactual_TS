#!/usr/bin/env bash
# Full benchmark: 7 datasets x 5 seeds. Edit DATA / OUT. Run one dataset at a time if you prefer.
# Sodra: set the Kappa column name below (check it first!), band in RAW units (the manuscript used 18-25).
set -euo pipefail
DATA=${DATA:-./data}
OUT=${OUT:-./out}
SEEDS=${SEEDS:-0,1,2,3,4}
SODRA_FILE=${SODRA_FILE:-./data/dataset-sodra2.xlsx}
EXTRA=${EXTRA:-}                 # e.g. EXTRA=patchtst,tide,tsmixer,tft,doflow  (extra held-out architectures; use a NEW OUT folder)
SODRA_TARGET=${SODRA_TARGET:-}   # e.g. "KappaNumber"; empty = last column

for ds in cif2016 nn5 tourism m4_finance sp500 electricity; do
  python run_experiment.py --dataset "$ds" --data-root "$DATA" --out "$OUT" --seeds "$SEEDS" ${EXTRA:+--extra-archs "$EXTRA"}
done
python run_experiment.py --dataset sodra --sodra-file "$SODRA_FILE" ${SODRA_TARGET:+--sodra-target "$SODRA_TARGET"} \
  --band abs:18,25 --data-root "$DATA" --out "$OUT" --seeds "$SEEDS" ${EXTRA:+--extra-archs "$EXTRA"}
python aggregate.py --out "$OUT"
