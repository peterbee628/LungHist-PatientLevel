# External validation of the 2.5D MIL model: nsclc_radiomics (ADC vs SCC)

Patients: 51 adenocarcinoma, 152 squamous cell. Model trained on all internal patients (5 seeds, probabilities averaged); applied unchanged.

| Model | Patients | AUC (95% CI) | Balanced acc. | Brier | Cal. intercept | Cal. slope |
|---|---|---|---|---|---|---|
| deep_mil2d | 203 | 0.626 (0.540-0.703) | 0.590 | 0.540 | +1.39 | 0.33 |

AUC per seed: 0.622, 0.621, 0.624, 0.614, 0.627

Paired bootstrap: AUC(deep_mil2d) - AUC(reference), same patients

| Reference | Patients | Difference (95% CI) | p |
|---|---|---|---|
| size | 203 | +0.117 (+0.032 to +0.207) | 0.008 |
| radiomics_tumour | 203 | +0.072 (-0.005 to +0.159) | 0.078 |
