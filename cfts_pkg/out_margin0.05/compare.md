| dataset   | A   | B              | metric        |   n_seeds |   mean_diff |   sd_diff | A_better   |   sign_p |
|:----------|:----|:---------------|:--------------|----------:|------------:|----------:|:-----------|---------:|
| nn5       | qp3 | forecastcf_ens | validity_held |         5 |      -0.082 |     0.089 | 1/5        |    0.375 |
| nn5       | qp3 | forecastcf_ens | validity_opt  |         5 |      -0.234 |     0.078 | 0/5        |    0.062 |
| nn5       | qp3 | forecastcf_ens | prox_l1       |         5 |      -0.046 |     0.004 | 5/5        |    0.062 |
| nn5       | qp3 | forecastcf_ens | sparsity      |         5 |      -0.468 |     0.012 | 5/5        |    0.062 |
| nn5       | qp3 | forecastcf_ens | smoothness    |         5 |      -0.004 |     0.004 | 4/5        |    0.375 |
| nn5       | qp3 | forecastcf_ens | plaus_ratio   |         5 |       0.097 |     0.037 | 0/5        |    0.062 |