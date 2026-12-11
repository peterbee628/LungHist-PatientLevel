# adc_vs_scc: Adenocarcinoma (0) vs squamous cell (1)

| Run | Patients | AUC (95% CI) | Balanced acc. | Repeats |
|---|---|---|---|---|
| clinical_radiomics_tumour__logreg | 311 | 0.847 (0.792-0.897) | 0.770 | 5 |
| radiomics_tumour__logreg | 311 | 0.838 (0.785-0.888) | 0.782 | 5 |
| radiomics_tumour__random_forest | 311 | 0.837 (0.785-0.886) | 0.733 | 5 |
| radiomics_box__logreg | 311 | 0.835 (0.781-0.885) | 0.747 | 5 |
| radiomics_box__random_forest | 311 | 0.822 (0.767-0.874) | 0.670 | 5 |
| clinical_size__logreg | 311 | 0.812 (0.756-0.864) | 0.749 | 5 |
| deep_mil2d | 311 | 0.804 (0.736-0.862) | 0.638 | 5 |
| size__logreg | 311 | 0.771 (0.712-0.827) | 0.713 | 5 |
| deep_ctfm3d | 311 | 0.757 (0.684-0.821) | 0.595 | 5 |
| ctfm__logreg | 311 | 0.742 (0.669-0.806) | 0.646 | 5 |
| size__random_forest | 311 | 0.710 (0.649-0.770) | 0.593 | 5 |
| clinical__logreg | 311 | 0.687 (0.621-0.751) | 0.618 | 5 |
| metadata__random_forest | 311 | 0.587 (0.504-0.668) | 0.589 | 5 |
| metadata__logreg | 311 | 0.500 (0.422-0.572) | 0.552 | 5 |

Paired bootstrap: AUC(run) - AUC(size__logreg)

| Run | Difference (95% CI) | p |
|---|---|---|
| clinical_radiomics_tumour__logreg | +0.076 (+0.024 to +0.130) | 0.005 |
| radiomics_tumour__logreg | +0.067 (+0.019 to +0.117) | 0.010 |
| radiomics_tumour__random_forest | +0.067 (+0.016 to +0.117) | 0.013 |
| radiomics_box__logreg | +0.064 (+0.016 to +0.114) | 0.015 |
| radiomics_box__random_forest | +0.051 (+0.003 to +0.098) | 0.038 |
| clinical_size__logreg | +0.041 (+0.001 to +0.084) | 0.042 |
| deep_mil2d | +0.034 (-0.037 to +0.101) | 0.386 |
| deep_ctfm3d | -0.014 (-0.096 to +0.065) | 0.699 |
| ctfm__logreg | -0.029 (-0.114 to +0.051) | 0.471 |
| size__random_forest | -0.060 (-0.105 to -0.019) | 0.005 |
| clinical__logreg | -0.083 (-0.162 to -0.003) | 0.033 |
| metadata__random_forest | -0.184 (-0.281 to -0.087) | 0.000 |
| metadata__logreg | -0.271 (-0.365 to -0.177) | 0.000 |

Paired bootstrap: AUC(run) - AUC(clinical_size__logreg)

| Run | Difference (95% CI) | p |
|---|---|---|
| clinical_radiomics_tumour__logreg | +0.035 (-0.002 to +0.071) | 0.060 |
| radiomics_tumour__logreg | +0.026 (-0.016 to +0.067) | 0.238 |
| radiomics_tumour__random_forest | +0.025 (-0.016 to +0.066) | 0.232 |
| radiomics_box__logreg | +0.023 (-0.023 to +0.067) | 0.317 |
| radiomics_box__random_forest | +0.010 (-0.030 to +0.049) | 0.619 |
| deep_mil2d | -0.007 (-0.076 to +0.052) | 0.797 |
| size__logreg | -0.041 (-0.084 to -0.001) | 0.042 |
| deep_ctfm3d | -0.055 (-0.133 to +0.015) | 0.129 |
| ctfm__logreg | -0.070 (-0.147 to +0.002) | 0.057 |
| size__random_forest | -0.101 (-0.161 to -0.044) | 0.000 |
| clinical__logreg | -0.124 (-0.175 to -0.077) | 0.000 |
| metadata__random_forest | -0.225 (-0.316 to -0.133) | 0.000 |
| metadata__logreg | -0.312 (-0.399 to -0.228) | 0.000 |

Paired bootstrap: AUC(run) - AUC(radiomics_tumour__logreg)

| Run | Difference (95% CI) | p |
|---|---|---|
| clinical_radiomics_tumour__logreg | +0.009 (-0.006 to +0.026) | 0.234 |
| radiomics_tumour__random_forest | -0.000 (-0.019 to +0.019) | 0.996 |
| radiomics_box__logreg | -0.003 (-0.028 to +0.021) | 0.808 |
| radiomics_box__random_forest | -0.016 (-0.043 to +0.013) | 0.280 |
| clinical_size__logreg | -0.026 (-0.067 to +0.016) | 0.238 |
| deep_mil2d | -0.033 (-0.100 to +0.027) | 0.282 |
| size__logreg | -0.067 (-0.117 to -0.019) | 0.010 |
| deep_ctfm3d | -0.081 (-0.156 to -0.012) | 0.025 |
| ctfm__logreg | -0.095 (-0.168 to -0.025) | 0.011 |
| size__random_forest | -0.127 (-0.190 to -0.066) | 0.000 |
| clinical__logreg | -0.150 (-0.215 to -0.083) | 0.000 |
| metadata__random_forest | -0.250 (-0.338 to -0.169) | 0.000 |
| metadata__logreg | -0.337 (-0.415 to -0.259) | 0.000 |
