# External validation: nsclc_radiomics (ADC vs SCC)

Patients: 51 adenocarcinoma, 152 squamous cell. Median tumour volume A 50.3 mL, G 61.4 mL.
Models fitted once on all internal Lung-PET-CT-Dx A/G patients; applied unchanged.

| Features | Patients | AUC (95% CI) | Balanced acc. | Brier | Cal. intercept | Cal. slope |
|---|---|---|---|---|---|---|
| size | 203 | 0.509 (0.413-0.612) | 0.538 | 0.534 | +1.04 | 0.03 |
| radiomics_tumour | 203 | 0.553 (0.457-0.651) | 0.580 | 0.659 | +2.05 | 0.09 |
| radiomics_box | 203 | 0.572 (0.479-0.663) | 0.551 | 0.607 | +1.68 | 0.12 |
| radiomics_gtv | 203 | 0.536 (0.444-0.633) | 0.554 | 0.661 | +1.88 | 0.04 |

Paired bootstrap: AUC(run) - AUC(size)

| Run | Difference (95% CI) | p |
|---|---|---|
| radiomics_tumour | +0.044 (-0.007 to +0.098) | 0.085 |
| radiomics_box | +0.063 (+0.007 to +0.125) | 0.027 |
| radiomics_gtv | +0.027 (-0.030 to +0.085) | 0.348 |
