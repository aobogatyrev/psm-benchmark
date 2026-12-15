| diagnostic                   | description                                                          |   lalonde_dw_psid |   lalonde_dw_cps |   lalonde_nsw_exp |    ihdp |
|:-----------------------------|:---------------------------------------------------------------------|------------------:|-----------------:|------------------:|--------:|
| n_treated                    | N1                                                                   |           185.000 |          185.000 |           185.000 | 139.000 |
| n_control                    | N0                                                                   |          2490.000 |        15992.000 |           260.000 | 608.000 |
| ratio_n1_n0                  | N1 / N0                                                              |             0.074 |            0.012 |             0.712 |   0.229 |
| mean_abs_smd_before          | mean |SMD| before adjustment                                         |             0.860 |            0.813 |             0.070 |   0.098 |
| max_abs_smd_before           | max |SMD| before adjustment                                          |             1.774 |            1.746 |             0.141 |   0.282 |
| frac_treated_outside_support | share of treated outside the control support (logit e)               |             0.124 |            0.000 |             0.022 |   0.036 |
| frac_control_e_lt_001        | share of controls with e(X) < 0.01                                   |             0.784 |            0.907 |             0.000 |   0.002 |
| frac_treated_e_gt_099        | share of treated with e(X) > 0.99                                    |             0.000 |            0.000 |             0.000 |   0.000 |
| overlap_coef                 | overlap coefficient of logit-e densities (1 = identical)             |             0.120 |            0.167 |             0.690 |   0.595 |
| bhattacharyya                | Bhattacharyya distance of logit-e densities (0 = identical)          |             1.302 |            1.120 |             0.135 |   0.191 |
| ess_control_ipw              | ESS of controls after normalised logistic IPW (untrimmed)            |            42.638 |          418.007 |           217.683 | 306.262 |
| ess_control_ipw_rel          | ESS of controls / N0                                                 |             0.017 |            0.026 |             0.837 |   0.504 |
| ess_control_per_treated      | ESS of controls / N1 (< 1: fewer usable controls than treated units) |             0.230 |            2.259 |             1.177 |   2.203 |
| max_control_weight_share     | largest control weight / sum of control weights                      |             0.059 |            0.005 |             0.010 |   0.010 |
| auc_lr                       | AUC of the logistic propensity model                                 |             0.977 |            0.971 |             0.614 |   0.743 |