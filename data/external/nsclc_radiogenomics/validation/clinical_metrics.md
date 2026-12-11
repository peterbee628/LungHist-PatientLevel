# Clinical comparators: nsclc_radiogenomics (ADC vs SCC)

Variables available in this cohort: age, male, smoker. Missing values imputed inside the pipeline.

| Features | Transferred AUC (95% CI) | Cal. slope | Δ vs size (95% CI), p | Within-cohort nested CV AUC (95% CI) |
|---|---|---|---|---|
| clinical | 0.677 (0.570-0.775) | 0.94 | +0.073 (-0.073 to +0.215), 0.331 | 0.656 (0.547-0.757) |
| clinical_size | 0.667 (0.561-0.768) | 0.52 | +0.062 (-0.009 to +0.126), 0.084 | 0.646 (0.536-0.752) |
