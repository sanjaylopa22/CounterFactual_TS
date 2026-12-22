# LSTM_counterfactual.py: Södra Kappa-number case study

Trains an LSTM on the 33 process variables of the last 10 time steps to forecast the Kappa number, then searches for a
counterfactual input (gradient search of the ForecastCF type) that moves the forecast into the target band 18 to 25.

## Install

```bash
pip install numpy pandas openpyxl scikit-learn torch matplotlib
```
CPU is enough.

## Run

Put the Excel file next to the script, then:

```bash
python LSTM_counterfactual.py --file dataset-sodra2.xlsx --window 0 --features 0 1 2
```

## Options

| option | default | meaning |
|---|---|---|
| `--file` | `dataset-sodra2.xlsx` | input Excel file (34 columns: 33 process variables, last column = Kappa target) |
| `--time-steps` | 10 | input window length |
| `--epochs`, `--batch-size`, `--lr` | see `--help` | LSTM training |
| `--patience` | 10 | early stopping on the validation loss |
| `--seed` | 0 | random seed |
| `--band-lo`, `--band-hi` | 18, 25 | target band, in raw Kappa units |
| `--cf-lr`, `--cf-steps`, `--cf-lambda` | 0.01, 300, 0.1 | counterfactual search (Adam on the input) |
| `--window` | 0 | which out-of-band test window to explain and plot |
| `--features` | 0 1 2 | which variables to show in the plot (column indices) |
| `--n-summary` | 100 | number of out-of-band test windows in the summary statistics |
| `--show` | off | also open the figure on screen |

Run `python LSTM_counterfactual.py --help` for the exact defaults.

## What it does

1. Drops rows with missing values and splits chronologically 60/20/20 (windows are built inside each segment).
2. Fits the scalers on the training rows only. The output layer is linear, so the model can forecast outside the band.
3. Trains the LSTM with early stopping on the validation loss and prints the test MSE.
4. Counts the test windows whose forecast is outside the band.
5. For each of up to `--n-summary` such windows, runs Adam on the input until the forecast is inside the band (the check is
   made before each update; at most `--cf-steps` steps; values clipped to the training range). Reports the share that became valid
   and the mean edit.
6. For the window chosen by `--window`, prints the change of every variable at the last time step and plots the chosen variables.

## Output

* Console: test MSE, number of out-of-band test windows, summary over the explained windows, per-variable changes for one window.
* `counterfactual_adjustments_table.csv`: original and counterfactual values of the chosen window.
* `counterfactual_adjustments_forecastCF.png`: original input and counterfactual for the variables in `--features`.

## Notes and limits

* The same LSTM is explained and used for the search. There is no held-out model and no mask of changeable variables.
* Adam moves almost every coordinate by about the learning rate, so the edit is dense (almost all entries change).
* The explained windows are the first out-of-band test windows, which are consecutive and overlap. Draw them at random if you need independent ones.
* The test MSE (about 0.006 in our run) is higher than the validation MSE (about 0.002), which points to drift in the process.
