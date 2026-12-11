# Within-cohort nested CV: nsclc_radiogenomics (ADC vs SCC)

112 adenocarcinoma, 29 squamous cell; logistic regression, stratified 5 folds x 5 repeats, inner 3-fold grid search (as step 4).

| Features | Patients | AUC (95% CI) | AUC per repeat (mean ± SD) | Balanced acc. |
|---|---|---|---|---|
| size | 141 | 0.531 (0.402-0.659) | 0.525 ± 0.028 | 0.536 |
| radiomics_tumour | 141 | 0.478 (0.370-0.591) | 0.505 ± 0.049 | 0.445 |
| radiomics_box | 141 | 0.533 (0.422-0.640) | 0.552 ± 0.033 | 0.514 |
| radiomics_gtv | 141 | 0.642 (0.537-0.745) | 0.631 ± 0.030 | 0.640 |

Paired bootstrap: AUC(run) - AUC(size)

| Run | Difference (95% CI) | p |
|---|---|---|
| radiomics_tumour | -0.054 (-0.190 to +0.083) | 0.441 |
| radiomics_box | +0.001 (-0.151 to +0.155) | 0.994 |
| radiomics_gtv | +0.111 (-0.031 to +0.252) | 0.139 |
