# External validation of the 2.5D MIL model: nsclc_radiogenomics (ADC vs SCC)

Patients: 112 adenocarcinoma, 29 squamous cell. Model trained on all internal patients (5 seeds, probabilities averaged); applied unchanged.

| Model | Patients | AUC (95% CI) | Balanced acc. | Brier | Cal. intercept | Cal. slope |
|---|---|---|---|---|---|---|
| deep_mil2d | 141 | 0.746 (0.660-0.829) | 0.572 | 0.310 | -0.11 | 0.68 |

AUC per seed: 0.796, 0.667, 0.742, 0.683, 0.749

Paired bootstrap: AUC(deep_mil2d) - AUC(reference), same patients

| Reference | Patients | Difference (95% CI) | p |
|---|---|---|---|
| size | 141 | +0.142 (+0.038 to +0.247) | 0.006 |
| radiomics_tumour | 141 | +0.120 (+0.004 to +0.234) | 0.043 |
