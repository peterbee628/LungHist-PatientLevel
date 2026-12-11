# sclc_vs_nsclc: Small cell (1) vs non-small cell (0: A, G)

| Run | Patients | AUC (95% CI) | Balanced acc. | Repeats |
|---|---|---|---|---|
| radiomics_box__random_forest | 349 | 0.693 (0.607-0.772) | 0.505 | 5 |
| size__logreg | 349 | 0.691 (0.599-0.776) | 0.703 | 5 |
| radiomics_box__logreg | 349 | 0.679 (0.595-0.755) | 0.652 | 5 |
| clinical_radiomics_tumour__logreg | 349 | 0.669 (0.582-0.751) | 0.629 | 5 |
| deep_mil2d | 349 | 0.669 (0.567-0.760) | 0.551 | 5 |
| radiomics_tumour__random_forest | 349 | 0.667 (0.581-0.745) | 0.495 | 5 |
| clinical_size__logreg | 349 | 0.664 (0.570-0.749) | 0.693 | 5 |
| radiomics_tumour__logreg | 349 | 0.663 (0.577-0.744) | 0.621 | 5 |
| deep_ctfm3d | 349 | 0.636 (0.544-0.729) | 0.497 | 5 |
| size__random_forest | 349 | 0.631 (0.541-0.716) | 0.541 | 5 |
| metadata__random_forest | 349 | 0.624 (0.537-0.710) | 0.531 | 5 |
| ctfm__logreg | 349 | 0.602 (0.511-0.689) | 0.587 | 5 |
| metadata__logreg | 349 | 0.556 (0.467-0.641) | 0.528 | 5 |
| clinical__logreg | 349 | 0.314 (0.222-0.410) | 0.397 | 5 |

Paired bootstrap: AUC(run) - AUC(size__logreg)

| Run | Difference (95% CI) | p |
|---|---|---|
| radiomics_box__random_forest | +0.002 (-0.060 to +0.059) | 0.951 |
| radiomics_box__logreg | -0.012 (-0.062 to +0.035) | 0.661 |
| clinical_radiomics_tumour__logreg | -0.022 (-0.065 to +0.018) | 0.287 |
| deep_mil2d | -0.022 (-0.124 to +0.078) | 0.673 |
| radiomics_tumour__random_forest | -0.025 (-0.093 to +0.047) | 0.508 |
| clinical_size__logreg | -0.028 (-0.051 to -0.008) | 0.005 |
| radiomics_tumour__logreg | -0.028 (-0.078 to +0.016) | 0.230 |
| deep_ctfm3d | -0.056 (-0.171 to +0.051) | 0.323 |
| size__random_forest | -0.060 (-0.133 to +0.012) | 0.092 |
| metadata__random_forest | -0.067 (-0.183 to +0.062) | 0.277 |
| ctfm__logreg | -0.089 (-0.186 to +0.011) | 0.079 |
| metadata__logreg | -0.135 (-0.260 to -0.002) | 0.044 |
| clinical__logreg | -0.378 (-0.497 to -0.248) | 0.000 |

Paired bootstrap: AUC(run) - AUC(clinical_size__logreg)

| Run | Difference (95% CI) | p |
|---|---|---|
| radiomics_box__random_forest | +0.029 (-0.035 to +0.090) | 0.372 |
| size__logreg | +0.028 (+0.008 to +0.051) | 0.005 |
| radiomics_box__logreg | +0.015 (-0.036 to +0.068) | 0.509 |
| clinical_radiomics_tumour__logreg | +0.006 (-0.040 to +0.050) | 0.748 |
| deep_mil2d | +0.006 (-0.094 to +0.104) | 0.908 |
| radiomics_tumour__random_forest | +0.003 (-0.067 to +0.076) | 0.940 |
| radiomics_tumour__logreg | -0.001 (-0.049 to +0.046) | 0.980 |
| deep_ctfm3d | -0.028 (-0.145 to +0.085) | 0.662 |
| size__random_forest | -0.032 (-0.107 to +0.043) | 0.432 |
| metadata__random_forest | -0.040 (-0.158 to +0.088) | 0.524 |
| ctfm__logreg | -0.062 (-0.159 to +0.043) | 0.245 |
| metadata__logreg | -0.108 (-0.235 to +0.024) | 0.113 |
| clinical__logreg | -0.350 (-0.467 to -0.223) | 0.000 |

Paired bootstrap: AUC(run) - AUC(radiomics_tumour__logreg)

| Run | Difference (95% CI) | p |
|---|---|---|
| radiomics_box__random_forest | +0.030 (-0.033 to +0.093) | 0.377 |
| size__logreg | +0.028 (-0.016 to +0.078) | 0.230 |
| radiomics_box__logreg | +0.016 (-0.029 to +0.060) | 0.492 |
| clinical_radiomics_tumour__logreg | +0.006 (-0.006 to +0.021) | 0.361 |
| deep_mil2d | +0.006 (-0.094 to +0.102) | 0.892 |
| radiomics_tumour__random_forest | +0.004 (-0.061 to +0.069) | 0.907 |
| clinical_size__logreg | +0.001 (-0.046 to +0.049) | 0.980 |
| deep_ctfm3d | -0.027 (-0.139 to +0.082) | 0.665 |
| size__random_forest | -0.032 (-0.125 to +0.061) | 0.494 |
| metadata__random_forest | -0.039 (-0.153 to +0.081) | 0.515 |
| ctfm__logreg | -0.061 (-0.165 to +0.042) | 0.256 |
| metadata__logreg | -0.107 (-0.221 to +0.012) | 0.088 |
| clinical__logreg | -0.349 (-0.467 to -0.214) | 0.000 |
