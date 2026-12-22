
# cfts: counterfactual explanations for time-series forecasting

## Contents

0. [Layout](#0-layout)
1. [Install](#1-install)
2. [Data](#2-data)
3. [Tests](#3-tests)
4. [Smoke run](#4-smoke-run)
5. [Main experiments](#5-main-experiments)
6. [Methods](#6-methods-and-what-they-optimise-on)
7. [Metrics](#7-metrics)
8. [Ablations](#8-ablations-manuscript-appendix-i)
9. [Extra architectures](#9-extra-architectures-held-out-only)
10. [Figures and comparisons](#10-figures-comparisons-and-checks)
11. [Appendix experiments: scaling, number of models, difficulty, model size](#11-appendix-experiments-scaling-number-of-models-difficulty-model-size)
12. [Södra multivariate case study](#12-södra-multivariate-case-study-appendix-j)
13. [From output folder to manuscript](#13-from-output-folder-to-manuscript)
14. [Known limits](#14-known-limits-state-them-in-the-paper)
15. [Troubleshooting](#15-troubleshooting)

## 0. Layout

```
cfts/data.py                 loaders + windowing (per-series 60/20/20 time split, train-only min-max scaling)
cfts/models.py               GRU, MLP, DLinear forecasters; training; Jacobians
cfts/models_extra.py         PatchTST, TiDE, TSMixer, TFT-lite, DoFlow-lite (same interface)
cfts/bounds.py               per-step target bounds [L_t, U_t]; picks the test windows that violate them
cfts/methods/forecastcf.py   gradient baseline ForecastCF (fixed) and its multi-model variant
cfts/methods/baselines.py    BaseNN, BaseShift
cfts/methods/qp_cf.py        PROPOSED: iterative linearise-and-solve QP (hard bounds, K models, infeasibility report)
cfts/metrics.py              validity, cross-model validity, proximity, sparsity, smoothness, plausibility, runtime, ...

run_experiment.py            one dataset, several seeds -> out/<dataset>/seed<k>/{metrics.csv, forecast_accuracy.csv, cf_*.npz, config.json}
aggregate.py                 mean +- sd over seeds -> <out>/summary.{csv,md,tex}
compare.py                   paired comparison over seeds -> <out>/compare.{csv,md}
run_all.sh                   all datasets x 5 seeds
run_ablations.sh             band, mutable window, smoothness weight, margin, box padding

exp_common.py                shared helpers of the appendix scripts (same split, bands, methods, metrics as the main runs)
run_scaling.py               run time against window length L, horizon H, number of models K
run_kmodels.py               number and diversity of the jointly optimised models
run_strata.py                validity and edit size by difficulty of the window (reads a finished main run)
run_size.py                  size of the explained forecaster (GRU hidden size, MLP depth)
run_appendix.sh              the four appendix experiments

make_figures.py              trade-off and sparsity figures
plot_transfer.py             cross-architecture transfer figure (needs --extra-archs)
plot_intro.py                introduction figure (needs --save-forecasts)
plot_examples.py             original input and each method's edit
check_data.py                tries every loader
tests/                       unit tests on synthetic data (no dataset needed)
```

## 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # numpy pandas openpyxl torch scikit-learn cvxpy clarabel tabulate
```
`matplotlib` is needed by the plotting scripts (`pip install matplotlib` if it is not already there).
Torch is limited to 2 threads in `cfts/models.py` (`torch.set_num_threads`); run times in the paper are CPU wall time with 2 threads.

## 2. Data

Put all files below one folder (the scripts find them recursively). The shell scripts default to `./data` (`run_all.sh`)
or `./dataset` (`run_ablations.sh`, `run_appendix.sh`); set `DATA=...` or pass `--data-root` to use another folder.

| dataset | files expected |
|---|---|
| cif2016 | `cif_2016_dataset.tsf` (the 57 series with horizon 12 are used) |
| nn5 | `nn5_daily_dataset_without_missing_values.tsf` |
| tourism | `tourism_monthly_dataset.tsf` |
| sp500 | `all_stocks_5yr.csv` (468 tickers with 1259 rows and no missing `open`) |
| m4_finance | `M4-info.csv`, `Monthly-train.csv`, `Monthly-test.csv` (Monthly, Finance) |
| electricity | `electricity_hourly_dataset.tsf` (Monash), or `electricity.csv` (Time-Series-Library layout), or `LD2011_2014.txt` (UCI) |
| sodra | the xlsx: pass `--sodra-file path.xlsx --sodra-target <Kappa column>` (default: last column) |

Defaults per dataset (look-back / horizon): CIF2016 15/12, NN5 70/56, Tourism 30/24, M4-Finance 27/18, S&P 500 120/60,
Electricity 96/24, Södra 36/12. M4-Finance, S&P 500 and Electricity are subsampled to 300, 100 and 100 series
(`RUN_DEFAULTS` in `cfts/data.py`; `--max-series 0` uses all). Check the loaders first:

```bash
python check_data.py --data-root ./dataset --sodra-file ./dataset/dataset-sodra2.xlsx --sodra-target 412A1051_MV
```

## 3. Tests

```bash
python -m unittest discover -s tests -v          # about a minute
python tests/test_extra_models.py -v             # the five extra architectures
```
The core tests check: no leakage between time chunks and train-only scaling; the QP is compiled once and re-solved
(DPP); exactness on a linear forecaster in one step; the L1 cost equals an independently solved LP; an impossible target is
reported as `infeasible_local` and never returned as a counterfactual; immutable positions never change; K-model
counterfactuals are valid for each of the K models; ForecastCF checks validity on the edited input; BaseNN and BaseShift
return valid edits; train, explain and score end to end.

## 4. Smoke run

A few minutes per dataset; checks that loaders and the pipeline work.

```bash
python run_experiment.py --dataset cif2016 --data-root ./data --out ./out_smoke --seeds 0 --epochs 5 --n-eval 50
python run_experiment.py --dataset nn5     --data-root ./data --out ./out_smoke --seeds 0 --epochs 3 --n-eval 30 --max-train-windows 6000
```
Look at three things: `forecast_accuracy.csv` (the test MSE should be at or below `naive_last_value_mse`, otherwise the
forecaster is too weak to explain), the printed share of test windows that violate the band (a very high or very low share
means the band is badly chosen), and the `status` counts in `cf_*.npz`.

## 5. Main experiments

One dataset, five seeds:
```bash
python run_experiment.py --dataset nn5 --data-root ./data --out ./out --seeds 0,1,2,3,4
```
Södra, with the band in raw Kappa units (18 to 25) and the right target column:
```bash
python run_experiment.py --dataset sodra --sodra-file ./data/dataset-sodra2.xlsx --sodra-target 412A1051_MV \
       --band abs:18,25 --out ./out --seeds 0,1,2,3,4
```
Everything: `bash run_all.sh`, then `python aggregate.py --out ./out`.

Per seed the runner (1) builds windows with a 60/20/20 temporal split, (2) trains six forecasters (GRU, MLP, DLinear, two
seeds each), (3) defines per-step target bounds, (4) selects up to `--n-eval` (default 200) random test windows whose primary
forecast violates the band, (5) runs every method on them, (6) scores the result.

Options (defaults are the main-run settings):

| option | default | meaning |
|---|---|---|
| `--band` | `percentile:0.25,0.75` | `percentile:lo,hi` (quantiles of the explained model's training forecasts per step) or `abs:lo,hi` (raw units) |
| `--n-eval` | 200 | explained windows per seed |
| `--epochs`, `--max-train-windows` | 20, 30000 | forecaster training |
| `--mutable-last q` | 0 (all) | only the last q input steps may be edited (actionability) |
| `--qp-lam` | 1.0 | smoothness weight of the QP objective |
| `--qp-max-iter` | 8 | linearise-and-solve iterations |
| `--margin` | 0.01 | safety margin inside the band (scaled units), same for all margin-aware methods |
| `--box-pad` | 0.1 | feasible box = training range widened by this fraction on each side |
| `--cf-steps`, `--cf-lr` | 300, 0.01 | ForecastCF optimiser |
| `--extra-archs` | none | extra held-out architectures (section 9) |
| `--primary-arch` | gru | architecture of the explained model |
| `--save-forecasts` | off | store the forecasts of all models before and after the edit |

## 6. Methods and what they optimise on

| method | optimises on models | idea |
|---|---|---|
| basenn | 0 | nearest training window whose forecast is in the band |
| baseshift | 0 | add a constant to the whole window |
| forecastcf | 0 | gradient (Adam), first valid iterate, no margin (the published recipe) |
| forecastcf_m | 0 | same with a hinge margin |
| forecastcf_ens | 0, 1, 2 | same, sum of violations over three different forecasters (ForecastCF-3) |
| qp1 | 0 | linearise and solve a QP with hard bound constraints, repeat |
| qp3 | 0, 1, 2 | same with the constraints of three forecasters at once |

Model roles: 0 = gru_s0 (explained), 1 = mlp_s0, 2 = dlinear_s0, 3, 4, 5 = gru_s1, mlp_s1, dlinear_s1. Models 3 to 5 are
never optimised on: `validity_held` is the share of counterfactuals that are also valid for them (cross-model validity).

QP status values: `found`, `infeasible_local`, `max_iter`, `solver_error`. **`infeasible_local` means that no feasible edit
was found for the linearisation at the original input. It is exact for linear forecasters (DLinear) and is not a proof for
non-linear ones.** Gradient search can find valid edits for windows where the QP finds none. Write "no edit found by the
solver" in the manuscript, never "provably unreachable".

## 7. Metrics

All edits are in scaled units (see `cfts/metrics.py`).

| metric | meaning |
|---|---|
| `validity_opt` | share of all explained windows whose counterfactual is in the band at every step under the optimised models; windows without a counterfactual count as failures |
| `validity_held` | same for the three held-out models (3, 4, 5), mean |
| `xvalid_<arch>` | validity under one extra architecture (section 9) |
| `validity_held_all` | mean over the held-out models and the extra architectures |
| `stepval_held` | mean share of forecast steps in the band under held-out models (original input if no edit) |
| `prox_l1`, `prox_l2` | mean absolute edit per input step, RMS edit (returned counterfactuals only) |
| `sparsity` | share of input steps with an edit above 1e-3 (returned counterfactuals only) |
| `smoothness` | mean absolute difference of neighbouring edits |
| `plaus_ratio` | 5-NN distance to training windows of the counterfactual / of the original (below 1 is good) |
| `feasible` | share of counterfactuals inside the feasible box |
| `unreachable` | share of windows with status `infeasible_local` |
| `runtime_ms`, `mean_iters` | wall time per window; mean iterations of the returned edits |

Edit statistics are over returned counterfactuals only, validity counts missing counterfactuals as failures; say both in the
paper. "Stepwise validity" is the mean share of forecast steps in the band, not the exact AUC definition of the ForecastCF
paper: align it before comparing numbers with theirs.

## 8. Ablations (manuscript Appendix I)

```bash
DATA=./dataset SODRA_FILE=./dataset/dataset-sodra2.xlsx SODRA_TARGET=412A1051_MV bash run_ablations.sh [band|mutable|lam|margin|box|all]
```
Each block writes its own folder; aggregate each with `python aggregate.py --out ./out_<name>`.

| block | folder | what changes |
|---|---|---|
| band | `out_band_10_90` | wider band (10 to 90 percentile) on NN5, Tourism, S&P 500, CIF2016 |
| mutable | `out_mutable10` | only the last 10 input steps may be edited (CIF2016, NN5, Tourism, Södra) |
| lam | `out_lam0`, `out_lam10` | QP smoothness weight 0 and 10 (QP methods, NN5 and Tourism) |
| margin | `out_margin0.02`, `out_margin0.05` | larger margin, 12 QP iterations (NN5). The default run uses 8 iterations, so part of the change may come from the iteration limit |
| box | `out_box0.5`, `out_box1.0` | feasible box widened to 50% and 100% padding (Tourism, M4-Finance, NN5, S&P 500) |

## 9. Extra architectures (held-out only)

`cfts/models_extra.py` has compact univariate re-implementations of PatchTST, TiDE, TSMixer, TFT (TFT-lite: no covariates,
point output) and DoFlow (DoFlow-lite: LSTM plus conditional flow matching, forecast decoded at z=0). They are used as
held-out models only (no method optimises on them), which answers whether a counterfactual made for GRU, MLP and DLinear
still holds on a different architecture.

```bash
python run_experiment.py --dataset nn5 --data-root ./data --out ./out_arch --seeds 0,1,2,3,4 \
       --extra-archs patchtst,tide,tsmixer,tft,doflow
# everything:  EXTRA=patchtst,tide,tsmixer,tft,doflow OUT=./out_arch DATA=./data bash run_all.sh
python aggregate.py --out ./out_arch && python compare.py --out ./out_arch && python plot_transfer.py --out ./out_arch
```
Use a new output folder so earlier results are not overwritten. `--primary-arch patchtst` (or tide, tsmixer, tft, doflow,
gru, mlp, dlinear) replaces model 0. State in the paper that these are re-implementations, not the authors' code.

## 10. Figures, comparisons and checks

| script | what it does |
|---|---|
| `compare.py --out ./out` | paired comparison over seeds (mean difference, sd, "A better in k of n seeds", exact sign test) for qp1 vs forecastcf, qp3 vs forecastcf_ens and others. With 5 seeds the smallest two-sided p-value is 0.0625, so read the counts |
| `make_figures.py --out ./out --figdir ./figures [--pdf]` | `fig_tradeoff` (edit size against held-out validity) and `fig_sparsity` |
| `plot_transfer.py --out ./out_arch` | cross-architecture transfer figure and `transfer.csv` |
| `plot_intro.py` | introduction figure of one explained window; needs a run with `--save-forecasts` |
| `plot_examples.py --out ./out --dataset nn5 --seed 0 --k 3` | original input and each method's edit for the first k windows solved by all methods |
| `check_data.py --data-root ./dataset` | tries every loader and prints series and window counts |

## 11. Appendix experiments: scaling, number of models, difficulty, model size

Four experiments that reuse the main pipeline unchanged (same split, band, box, margin, lambda, iterations, metrics).
`exp_common.py` holds the shared code. Each script writes a raw CSV, a LaTeX table and a PDF figure into its output folder
and accepts `--report-only` to rebuild the table and figure from the CSV without new runs.

```bash
DATA=./dataset bash run_appendix.sh [scaling|kmodels|strata|size|all]      # SEEDS=0,1,2 by default
```

| experiment | script | what it does | outputs |
|---|---|---|---|
| Scaling | `run_scaling.py` | one-factor sweeps of window length L (30 to 240), horizon H (12 to 96) and number of models K (1 to 7) on NN5; times QP and ForecastCF; records QP variables (L) and constraint rows (2KH+2L), mean iterations and found rate | `scaling.csv`, `scaling_table.tex`, `fig_scaling.pdf` |
| Number and diversity of models | `run_kmodels.py` | explains gru_s0 with K = 1, 3, 5 jointly optimised models, either further GRU seeds ("same") or different architectures ("mixed": GRU, MLP, DLinear, PatchTST, TiDE). Held-out: fresh GRU, MLP, DLinear and the unseen TSMixer and TFT | `kmodels.csv`, `kmodels_table.tex`, `fig_kmodels.pdf` |
| Difficulty strata | `run_strata.py` | reads a finished main run, bins the explained windows by the distance of the forecast from the band relative to the band width (equal-count strata), reports returned share, unreachable share, edit size and, if available, held-out validity per stratum | `strata_instances.csv`, `strata_table.tex`, `fig_strata.pdf` |
| Forecaster size | `run_size.py` | sweeps the GRU hidden size (8 to 128) or the MLP depth (1 to 4) of the explained model; its held-out twin changes with it, the other models keep their main-run size | `size.csv`, `size_table.tex`, `fig_size.pdf` |

Run them one at a time:

```bash
python run_scaling.py --dataset nn5 --data-root ./dataset --out ./out_scaling --seeds 0,1,2
python run_kmodels.py --dataset nn5     --data-root ./dataset --out ./out_kmodels_nn5     --seeds 0,1,2
python run_kmodels.py --dataset tourism --data-root ./dataset --out ./out_kmodels_tourism --seeds 0,1,2
python run_strata.py  --out ./out --datasets nn5,tourism,cif2016,m4_finance --data-root ./dataset --report ./out_strata
python run_size.py --dataset nn5     --data-root ./dataset --out ./out_size_nn5     --seeds 0,1,2
python run_size.py --dataset tourism --data-root ./dataset --out ./out_size_tourism --seeds 0,1,2
```

Defaults and options shared by `run_scaling.py`, `run_kmodels.py` and `run_size.py`: `--n-eval 100` (50 for scaling),
`--epochs 20` (10 for scaling), `--seeds 0,1,2`, `--band`, `--box-pad`, `--margin`, `--qp-lam`, `--qp-max-iter`,
`--cf-steps`, `--cf-lr`. Use `--seeds 0 --epochs 2 --n-eval 6` for a quick check of the setup before the full runs.

Things to know:

* **Run times** include building the QP, amortised over the windows of one call, and depend on the machine. Compare only
  ratios. Windows that the QP declares infeasible leave after the first solve, so a low found rate makes the QP look faster;
  the table prints the found rate. Differences between small K (for example K = 1 and 3) can be within seed noise.
* **Strata** need the explained model's forecast. If the main run was made with `--save-forecasts` it is read from
  `cf_*.npz`; otherwise `run_strata.py` retrains gru_s0 with the seed formula of `run_experiment.py` (1000 x seed) and checks
  that all explained windows still violate the band. A seed where this fails is skipped (`--force` keeps it). Held-out
  validity per stratum is available only for runs with `--save-forecasts`. Edit sizes in a stratum are over returned
  edits, so strata with few returned edits describe the easier windows of that stratum.
* **Number of models:** "same" and "mixed" use the same explained windows (the band and windows come from gru_s0).
  K = 1 is identical in both and is run once. The mixed set has five models, so `--ks` may not exceed 5.
* **Forecaster size:** with the explained model of another size, the band, and so the set of explained windows, changes
  slightly between settings.
* The scripts were smoke-tested on synthetic data; the numbers in the manuscript come from the runs on the real data.

## 12. Södra multivariate case study (Appendix J)

`LSTM_counterfactual.py` (next to `cfts_pkg`, not part of the package) is a separate early pipeline: an LSTM forecaster on
the 33 process variables of the last 10 steps (the Kappa number is the target), explained with gradient search of the
ForecastCF type. It is an illustration, not evaluated with the metrics above.

```bash
python LSTM_counterfactual.py --file dataset-sodra2.xlsx --window 0 --features 0 1 2
```
Settings: chronological 60/20/20 split with windows built inside each segment, scalers fitted on the training rows, linear
output (the model can forecast outside the band), early stopping on the validation loss (patience 10), band [18, 25] in
scaled units, Adam on the input (learning rate 0.01, lambda 0.1, at most 300 steps), stopping check before each update,
coordinates clipped to the training range. It prints the test MSE, the number of test windows outside the band, a summary
over up to 100 such windows (`--n-summary`), and the change of the chosen variables for one window (`--window`,
`--features`), and writes `counterfactual_adjustments_table.csv` and `counterfactual_adjustments_forecastCF.png`.

Limits to state: the same model is explained and used for the search, there is no held-out model and no mask of
changeable variables; with Adam all variables and time steps change, so the edit is dense; with the first 100 windows the
summary uses consecutive, overlapping windows (draw them at random if you need independent ones).

## 13. From output folder to manuscript

| manuscript part | produced by | files |
|---|---|---|
| main results table, full results, paired tests | `run_experiment.py`, `aggregate.py`, `compare.py` | `out/summary.*`, `out/compare.*` |
| architectures and transfer | `--extra-archs`, `plot_transfer.py` | `out_arch/`, `fig_transfer.*` |
| ablations (band, mask, box, lambda, margin) | `run_ablations.sh`, `aggregate.py` | `out_band_10_90`, `out_mutable10`, `out_box*`, `out_lam*`, `out_margin*` |
| run-time scaling | `run_scaling.py` | `out_scaling/scaling_table.tex`, `fig_scaling.pdf` |
| number and diversity of models | `run_kmodels.py` | `out_kmodels_nn5`, `out_kmodels_tourism` |
| difficulty strata | `run_strata.py` | `out_strata/strata_table.tex`, `fig_strata.pdf` |
| forecaster size | `run_size.py` | `out_size_nn5`, `out_size_tourism` |
| Södra case study | `LSTM_counterfactual.py` | `counterfactual_adjustments_*` |

## 14. Known limits (state them in the paper)

* QP linearisation is local. `infeasible_local` at iteration 0 is a certificate for the linearised problem at the original
  input and is exact only for linear forecasters. A global check (interval bound propagation) is not implemented.
* A counterfactual is valid for the models it was optimised on (within a tolerance of 1e-6) but not necessarily for
  other models; the held-out and extra-architecture validities show how much transfers. In the appendix runs on the
  number of models, ForecastCF with the same models transfers at least as well as the QP, at larger edits; report this
  and do not claim better transfer for the QP.
* The explained models are univariate. The multivariate case study (section 12) is only an illustration.
* Windows overlap, so test instances are correlated. Seeds change the model initialisation, the series subsample and the
  explained windows, but the temporal split is fixed.
* The extra architectures are compact re-implementations, not the original code.
* Run times are CPU wall time with 2 threads on one machine.

## 15. Troubleshooting

* `No module named 'cvxpy'` or `clarabel`: `pip install cvxpy clarabel`. Clarabel is the solver; OSQP stalled on these problems.
* `FileNotFoundError ... not found under <root>`: check `--data-root` and the file names in section 2 (`check_data.py`).
* Almost all windows violate the band, or none: the band does not fit the data (`--band percentile:0.1,0.9` or `abs:lo,hi`).
* The QP returns few edits on one dataset (for example Tourism): see `status` in `cf_qp*.npz` (`infeasible_local`,
  `max_iter`, `solver_error`) and the ablations on the box, margin and iteration limit.
* `run_strata.py` skips a seed: the retrained explained model does not reproduce the stored windows. Re-run the main
  experiment with `--save-forecasts`, or pass `--force`.
* Slow runs: lower `--n-eval`, `--epochs`, `--max-train-windows`, `--max-series`, or run one dataset at a time.
