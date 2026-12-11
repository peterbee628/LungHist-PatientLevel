# Within-cohort nested CV: nsclc_radiomics (ADC vs SCC)

51 adenocarcinoma, 152 squamous cell; logistic regression, stratified 5 folds x 5 repeats, inner 3-fold grid search (as step 4).

| Features | Patients | AUC (95% CI) | AUC per repeat (mean ± SD) | Balanced acc. |
|---|---|---|---|---|
| size | 203 | 0.392 (0.300-0.479) | 0.424 ± 0.027 | 0.436 |
| radiomics_tumour | 203 | 0.525 (0.435-0.614) | 0.527 ± 0.020 | 0.505 |
| radiomics_box | 203 | 0.481 (0.393-0.574) | 0.492 ± 0.043 | 0.495 |
| radiomics_gtv | 203 | 0.516 (0.425-0.604) | 0.510 ± 0.030 | 0.518 |

Paired bootstrap: AUC(run) - AUC(size)

| Run | Difference (95% CI) | p |
|---|---|---|
| radiomics_tumour | +0.134 (+0.032 to +0.238) | 0.014 |
| radiomics_box | +0.089 (-0.010 to +0.195) | 0.091 |
| radiomics_gtv | +0.124 (+0.017 to +0.237) | 0.023 |
