#!/usr/bin/env bash
# Appendix experiments: scaling, number/diversity of models, difficulty strata, forecaster size.
# Usage: DATA=./dataset bash run_appendix.sh [scaling|kmodels|strata|size|all]
# Each block writes its own folder with a CSV, a LaTeX table and a PDF figure. CPU only.
set -euo pipefail
DATA=${DATA:-./dataset}
SEEDS=${SEEDS:-0,1,2}
WHAT=${1:-all}

# 4. Scaling of run time in L, H, K (NN5; about 30-60 min on 2 CPU cores for 3 seeds)
if [[ $WHAT == scaling || $WHAT == all ]]; then
  python run_scaling.py --dataset nn5 --data-root "$DATA" --out ./out_scaling --seeds "$SEEDS"
fi

# 5. Number and diversity of optimised models (NN5 and Tourism)
if [[ $WHAT == kmodels || $WHAT == all ]]; then
  for ds in nn5 tourism; do
    python run_kmodels.py --dataset "$ds" --data-root "$DATA" --out "./out_kmodels_${ds}" --seeds "$SEEDS"
  done
fi

# 6. Difficulty strata: reads the finished main run in ./out, no new method runs
#    (retrains the explained GRU once per seed unless the main run used --save-forecasts)
if [[ $WHAT == strata || $WHAT == all ]]; then
  python run_strata.py --out ./out --datasets nn5,tourism,cif2016,m4_finance --data-root "$DATA" --report ./out_strata
fi

# 7. Forecaster size (NN5 and Tourism)
if [[ $WHAT == size || $WHAT == all ]]; then
  for ds in nn5 tourism; do
    python run_size.py --dataset "$ds" --data-root "$DATA" --out "./out_size_${ds}" --seeds "$SEEDS"
  done
fi
echo "done. Tables: out_*/..._table.tex   Figures: out_*/fig_*.pdf"
