# Figure plan

Every figure exists in three formats:

- `figN_*.py` — the script that draws it from the pipeline's result files
- `figN_*.png` — 600 dpi raster, for submission systems and Word
- `figN_*.svg` — vector, with editable text (fonts not converted to paths)

Width is 7.2 in (183 mm), the double-column width of most journals. Regenerate everything with:

```bash
python manuscript/figures/make_all_figures.py
```

Shared colours, fonts and helpers are in `_style.py`. Each model keeps one colour in every figure: size is orange, tumour-mask radiomics blue, clinical + size red and clinical dark grey.

| Figure | Message (one sentence) | Panels | Reads |
|---|---|---|---|
| Graphical abstract (`fig0_graphical_abstract`) | In the development data, CT "histology" is mostly tumour size. The size relation does not exist elsewhere, and only clinical variables transport. | a dev AUCs · b SCC/ADC volume ratio per cohort · c external AUCs | `results/adc_vs_scc/comparison.md`, `data/cohort/cohort.csv`, `data/external/*/validation/` |
| Fig 1 `fig1_study_design` | Three cohorts go through one input pipeline and three levels of evaluation. | a cohorts · b pipeline · c evaluation levels | none (schematic) |
| Fig 2 `fig2_internal_performance` | In the development cohort, no model is far above the two-feature size model. | a ROC, ADC vs SCC · b forest plot, all models × 3 tasks | `results/<task>/comparison.md`, `oof_predictions.csv` |
| Fig 3 `fig3_tumour_size` | The 3.7-fold SCC/ADC volume gap is unique to the development cohort. Within volume tertiles, radiomics keeps some signal. | a volumes by histology × cohort · b AUC within volume tertiles | `data/cohort/cohort.csv`, `data/external/*/cohort.csv` + `clinical.csv`, OOF predictions |
| Fig 4 `fig4_transportability` | Every image model falls to AUC 0.5–0.67 externally, and re-training inside the external cohorts does not recover it. | a NSCLC-Radiomics · b NSCLC Radiogenomics | `comparison.md`, `data/external/*/validation/*.md`, `within_cv/metrics.md` |
| Fig 5 `fig5_calibration` | Transferred models are badly mis-calibrated (slopes 0.03–0.42). | a NSCLC-Radiomics · b NSCLC Radiogenomics | `data/external/*/validation/predictions.csv`, `metrics.json` |

Supplementary Tables S1–S3 carry the full numbers behind Fig 2 and Fig 3b.

## Journal-specific notes

- Most journals accept PNG/TIFF at ≥ 300 dpi for submission. For production, convert the SVG to PDF or EPS if requested (Inkscape: `inkscape fig2.svg --export-type=pdf`).
- A graphical abstract is requested by *European Radiology*, *Insights into Imaging*, *eBioMedicine* and MDPI journals. Radiology journals ask for a "visual abstract" in their own template; reuse panels b and c.
