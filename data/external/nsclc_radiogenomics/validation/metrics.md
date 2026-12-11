# External validation: nsclc_radiogenomics (ADC vs SCC)

Patients: 112 adenocarcinoma, 29 squamous cell. Median tumour volume A 4.4 mL, G 6.8 mL.
Models fitted once on all internal Lung-PET-CT-Dx A/G patients; applied unchanged.

| Features | Patients | AUC (95% CI) | Balanced acc. | Brier | Cal. intercept | Cal. slope |
|---|---|---|---|---|---|---|
| size | 141 | 0.604 (0.493-0.718) | 0.572 | 0.359 | -0.30 | 0.34 |
| radiomics_tumour | 141 | 0.626 (0.512-0.738) | 0.567 | 0.376 | -0.01 | 0.24 |
| radiomics_box | 141 | 0.671 (0.562-0.781) | 0.623 | 0.347 | -0.46 | 0.42 |
| radiomics_gtv | 141 | 0.621 (0.514-0.724) | 0.512 | 0.410 | +1.87 | 0.15 |

Paired bootstrap: AUC(run) - AUC(size)

| Run | Difference (95% CI) | p |
|---|---|---|
| radiomics_tumour | +0.021 (-0.034 to +0.079) | 0.458 |
| radiomics_box | +0.067 (+0.018 to +0.122) | 0.007 |
| radiomics_gtv | +0.016 (-0.067 to +0.095) | 0.716 |
