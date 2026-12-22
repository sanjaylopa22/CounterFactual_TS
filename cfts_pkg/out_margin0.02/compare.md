| dataset   | A   | B              | metric        |   n_seeds |   mean_diff |   sd_diff | A_better   |   sign_p |
|:----------|:----|:---------------|:--------------|----------:|------------:|----------:|:-----------|---------:|
| nn5       | qp3 | forecastcf_ens | validity_held |         5 |      -0.009 |     0.015 | 1/5        |    0.375 |
| nn5       | qp3 | forecastcf_ens | validity_opt  |         5 |      -0.041 |     0.011 | 0/5        |    0.062 |
| nn5       | qp3 | forecastcf_ens | prox_l1       |         5 |      -0.07  |     0.003 | 5/5        |    0.062 |
| nn5       | qp3 | forecastcf_ens | sparsity      |         5 |      -0.573 |     0.01  | 5/5        |    0.062 |
| nn5       | qp3 | forecastcf_ens | smoothness    |         5 |      -0.036 |     0.002 | 5/5        |    0.062 |
| nn5       | qp3 | forecastcf_ens | plaus_ratio   |         5 |       0.001 |     0.031 | 3/5        |    1     |