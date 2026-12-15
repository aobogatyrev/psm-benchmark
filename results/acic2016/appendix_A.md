# Appendix A. Selected ACIC 2016 settings (protocol v1.1)

Diagnostics on replication 1; overlap_coef terciles: low <= 0.759 < mid <= 0.824 < high; 2 settings per stratum closest to the stratum median of ess_control_per_treated.

Stratum sizes: high/nonlinear: 26, low/linear: 6, low/nonlinear: 20, mid/nonlinear: 25

|   setting | model.trt   | overlap.trt   |   root.trt | model.rsp   | te.hetero   | stratum        |   n_treated |   overlap_coef |   ess_control_per_treated |   frac_control_e_lt_001 |   frac_treated_outside_support |   max_abs_smd_before |   auc_lr |
|----------:|:------------|:--------------|-----------:|:------------|:------------|:---------------|------------:|---------------:|--------------------------:|------------------------:|-------------------------------:|---------------------:|---------:|
|         1 | linear      | one-term      |      0.350 | linear      | high        | low/linear     |         858 |          0.473 |                     1.291 |                   0.007 |                          0.000 |                1.118 |    0.798 |
|        13 | linear      | one-term      |      0.650 | exponential | high        | low/linear     |        2663 |          0.733 |                     0.530 |                   0.000 |                          0.000 |                0.388 |    0.663 |
|        16 | polynomial  | one-term      |      0.650 | exponential | high        | low/nonlinear  |        2551 |          0.731 |                     0.482 |                   0.000 |                          0.000 |                0.383 |    0.674 |
|        55 | step        | full          |      0.350 | step        | med         | mid/nonlinear  |        1826 |          0.802 |                     1.271 |                   0.000 |                          0.000 |                0.402 |    0.638 |
|        60 | step        | full          |      0.350 | exponential | high        | mid/nonlinear  |        1911 |          0.771 |                     1.047 |                   0.000 |                          0.002 |                0.444 |    0.659 |
|        63 | step        | one-term      |      0.650 | step        | med         | high/nonlinear |        2937 |          0.835 |                     0.541 |                   0.000 |                          0.001 |                0.187 |    0.609 |
|        64 | step        | one-term      |      0.650 | step        | high        | low/nonlinear  |        2569 |          0.689 |                     0.497 |                   0.000 |                          0.001 |                0.524 |    0.698 |
|        65 | step        | one-term      |      0.650 | step        | med         | high/nonlinear |        2837 |          0.841 |                     0.582 |                   0.000 |                          0.001 |                0.207 |    0.607 |

Stage B export:

    Rscript data/acic2016/export_acic2016.R --settings 1,13,16,55,60,63,64,65 --reps 1:30
