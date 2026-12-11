# three_class: Adenocarcinoma vs squamous cell vs small cell

| Run | Patients | AUC (95% CI) | Balanced acc. | Repeats |
|---|---|---|---|---|
| clinical_radiomics_tumour__logreg | 349 | 0.766 (0.716-0.810) | 0.559 | 5 |
| radiomics_tumour__logreg | 349 | 0.764 (0.715-0.808) | 0.537 | 5 |
| radiomics_box__random_forest | 349 | 0.760 (0.712-0.804) | 0.493 | 5 |
| radiomics_tumour__random_forest | 349 | 0.743 (0.694-0.788) | 0.479 | 5 |
| radiomics_box__logreg | 349 | 0.742 (0.692-0.788) | 0.522 | 5 |
| deep_mil2d | 349 | 0.741 (0.686-0.791) | 0.448 | 5 |
| clinical_size__logreg | 349 | 0.729 (0.678-0.775) | 0.543 | 5 |
| size__logreg | 349 | 0.723 (0.672-0.770) | 0.445 | 5 |
| deep_ctfm3d | 349 | 0.703 (0.650-0.755) | 0.385 | 5 |
| size__random_forest | 349 | 0.686 (0.634-0.738) | 0.444 | 5 |
| ctfm__logreg | 349 | 0.669 (0.615-0.720) | 0.447 | 5 |
| metadata__random_forest | 349 | 0.592 (0.539-0.643) | 0.424 | 5 |
| clinical__logreg | 349 | 0.561 (0.516-0.602) | 0.401 | 5 |
| metadata__logreg | 349 | 0.530 (0.480-0.579) | 0.367 | 5 |

Paired bootstrap: AUC(run) - AUC(size__logreg)

| Run | Difference (95% CI) | p |
|---|---|---|
| clinical_radiomics_tumour__logreg | +0.042 (+0.010 to +0.076) | 0.012 |
| radiomics_tumour__logreg | +0.041 (+0.009 to +0.073) | 0.017 |
| radiomics_box__random_forest | +0.037 (+0.002 to +0.072) | 0.039 |
| radiomics_tumour__random_forest | +0.020 (-0.020 to +0.059) | 0.304 |
| radiomics_box__logreg | +0.019 (-0.013 to +0.054) | 0.260 |
| deep_mil2d | +0.018 (-0.041 to +0.074) | 0.536 |
| clinical_size__logreg | +0.005 (-0.030 to +0.039) | 0.752 |
| deep_ctfm3d | -0.020 (-0.079 to +0.043) | 0.523 |
| size__random_forest | -0.037 (-0.073 to -0.002) | 0.041 |
| ctfm__logreg | -0.054 (-0.116 to +0.010) | 0.095 |
| metadata__random_forest | -0.131 (-0.201 to -0.058) | 0.000 |
| clinical__logreg | -0.162 (-0.228 to -0.097) | 0.000 |
| metadata__logreg | -0.193 (-0.264 to -0.121) | 0.000 |

Paired bootstrap: AUC(run) - AUC(clinical_size__logreg)

| Run | Difference (95% CI) | p |
|---|---|---|
| clinical_radiomics_tumour__logreg | +0.037 (+0.004 to +0.073) | 0.028 |
| radiomics_tumour__logreg | +0.035 (-0.000 to +0.073) | 0.057 |
| radiomics_box__random_forest | +0.031 (-0.004 to +0.068) | 0.081 |
| radiomics_tumour__random_forest | +0.014 (-0.027 to +0.055) | 0.491 |
| radiomics_box__logreg | +0.014 (-0.025 to +0.053) | 0.473 |
| deep_mil2d | +0.013 (-0.044 to +0.064) | 0.622 |
| size__logreg | -0.005 (-0.039 to +0.030) | 0.752 |
| deep_ctfm3d | -0.026 (-0.088 to +0.035) | 0.424 |
| size__random_forest | -0.042 (-0.086 to +0.005) | 0.084 |
| ctfm__logreg | -0.060 (-0.121 to +0.002) | 0.059 |
| metadata__random_forest | -0.136 (-0.204 to -0.066) | 0.000 |
| clinical__logreg | -0.168 (-0.212 to -0.120) | 0.000 |
| metadata__logreg | -0.199 (-0.269 to -0.130) | 0.000 |

Paired bootstrap: AUC(run) - AUC(radiomics_tumour__logreg)

| Run | Difference (95% CI) | p |
|---|---|---|
| clinical_radiomics_tumour__logreg | +0.002 (-0.004 to +0.007) | 0.542 |
| radiomics_box__random_forest | -0.004 (-0.031 to +0.021) | 0.779 |
| radiomics_tumour__random_forest | -0.021 (-0.046 to +0.005) | 0.103 |
| radiomics_box__logreg | -0.021 (-0.041 to -0.003) | 0.022 |
| deep_mil2d | -0.023 (-0.075 to +0.028) | 0.371 |
| clinical_size__logreg | -0.035 (-0.073 to +0.000) | 0.057 |
| size__logreg | -0.041 (-0.073 to -0.009) | 0.017 |
| deep_ctfm3d | -0.061 (-0.119 to -0.004) | 0.033 |
| size__random_forest | -0.077 (-0.123 to -0.032) | 0.000 |
| ctfm__logreg | -0.095 (-0.151 to -0.037) | 0.004 |
| metadata__random_forest | -0.171 (-0.237 to -0.106) | 0.000 |
| clinical__logreg | -0.203 (-0.261 to -0.143) | 0.000 |
| metadata__logreg | -0.234 (-0.298 to -0.167) | 0.000 |
