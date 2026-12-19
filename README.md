# LungHist-PatientLevel

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25115536.svg)](https://doi.org/10.5281/zenodo.25115536)

Code, fixed folds and patient-level predictions for:

> Chou L-F, Chien S-W, Yang F-J. **Tumour size as a shortcut in CT-based prediction of lung cancer histology: a patient-level study with external validation of radiomics and deep learning models.** Manuscript under review (2026).

The study asks how well CT predicts lung cancer histology when the **patient** is the unit of analysis. It measures what the models add beyond **tumour size** and **simple clinical variables**, and tests whether they **transport** to independent cohorts.

![Graphical abstract](manuscript/figures/fig0_graphical_abstract.png)

## Main findings (ADC vs SCC)

| | Development (Lung-PET-CT-Dx, nested CV) | NSCLC-Radiomics (transferred) | NSCLC Radiogenomics (transferred) |
|---|---|---|---|
| Size only (2 features) | 0.771 | 0.509 | 0.604 |
| Tumour-mask radiomics | 0.838 | 0.553 | 0.626 |
| 2.5D attention MIL (deep) | 0.804 | — | — |
| Clinical (age, sex ± smoking) | 0.687 | 0.619 | 0.677 |

- SCC tumours are 3.7 times larger than ADC in Lung-PET-CT-Dx but only 1.2–1.6 times larger in the external cohorts.
- Image models lose discrimination and calibration externally. Clinical variables keep both.

## What is in this repository

| Path | Content |
|---|---|
| `lunghist/` | Library code: annotations, DICOM loading, masks, features, nested CV, metrics, deep models, external contours |
| `scripts/00–15` | The pipeline, step by step (see below) |
| `tests/` | Unit tests, including a leakage check and a synthetic TCIA-layout phantom |
| `data/splits.json` | The fixed patient-level folds (5 folds × 5 repeats, seed 42) used by every model |
| `results/<task>/<run>/` | Patient-level out-of-fold predictions, metrics with 95% CIs and chosen hyper-parameters for every model |
| `results/<task>/comparison.md` | All models of a task with paired bootstrap comparisons |
| `data/external/<cohort>/validation/`, `within_cv/` | External predictions and metrics (transferred and re-trained) |
| `data/external/<cohort>/validation_deep/` | External validation of the 2.5D MIL model and its paired comparisons |
| `manuscript/figures/` | Every figure as a `.py` script, a 600 dpi `.png` and an editable `.svg`; see `FIGURES.md` |

No images or clinical files are redistributed. Everything is rebuilt from TCIA with the scripts below. Patient identifiers in the result files are the public TCIA identifiers.

## Quick start: reproduce the figures from the shipped results

```bash
git clone https://github.com/peterbee628/LungHist-PatientLevel.git
cd LungHist-PatientLevel
pip install matplotlib pandas scipy scikit-learn
python manuscript/figures/fig1_study_design.py
python manuscript/figures/fig2_internal_performance.py
python manuscript/figures/fig4_transportability.py
python manuscript/figures/fig5_calibration.py
```

`fig0_graphical_abstract.py` and `fig3_tumour_size.py` also need per-patient tumour volumes and the external histology labels. Those files are produced by steps 1, 8 and the TCIA clinical downloads.

## Installation

```bash
# radiomics pipeline (pyradiomics 3.1.0 has Windows wheels only for Python <= 3.9)
pip install -r requirements.txt
# deep models and figures (install PyTorch for your CUDA version first)
pip install -r requirements-deep.txt
# CT-FM weights for steps 5-6
huggingface-cli download project-lighter/ct_fm_feature_extractor
python -m pytest -q
```

## Pipeline

```bash
# 0. environment (Windows: Python 3.9, see requirements.txt)
pip install -r requirements.txt

# 0b. data: CT series from the public TCIA API (resumable; ~123 GB for all CT)
python scripts/00_download_tcia.py --out data/raw/Lung-PET-CT-Dx --modality CT
#     The annotation XMLs are only on the collection web page
#     (https://doi.org/10.7937/TCIA.2020.NNC2-0461): extract them so that
#     data/raw/Annotation/A0001/<SOPInstanceUID>.xml exists.
#     Faster: with the annotations in place, find the annotated CT series and
#     download only the best one per patient (~40 GB instead of 123 GB):
python scripts/00b_find_annotated_series.py --annotation_dir data/raw/Annotation \
    --out data/raw/needed_series.txt
#     (needed_series.csv lists annotated SOPs per series; take the series with
#      the most per patient -> stage1_series.txt, then)
python scripts/00_download_tcia.py --out data/raw/Lung-PET-CT-Dx --series_list data/raw/stage1_series.txt
#     Known gaps in the collection: A0060, A0067, A0076, A0266 have annotations
#     but no images on TCIA; A0058 has no annotations; A0057's annotations match
#     no CT slice. 352 patients are usable.

# 1. cohort: match VOC boxes to CT slices by SOPInstanceUID, load the series in
#    HU, build a 3D box mask (gaps between annotated slices filled), crop with a
#    10 mm margin, resample to 1 mm isotropic, segment the tumour inside the box
python scripts/01_build_cohort.py --dicom_dir data/raw/Lung-PET-CT-Dx \
    --annotation_dir data/raw/Annotation --out_dir data/cohort

# 2. features: PyRadiomics (tumour mask and raw box) + acquisition metadata
python scripts/02_extract_features.py --cohort data/cohort/cohort.csv --out_dir data/features

# 3. fixed folds shared by every model in every stage (5 folds x 5 repeats)
python scripts/03_make_splits.py --cohort data/cohort/cohort.csv --out data/splits.json

# 4. nested cross-validation of the baselines, per task
python scripts/04_run_baselines.py --task three_class \
    --features radiomics_tumour radiomics_box metadata

# 5-7. deep models on the same folds (system Python with torch; step 1 run
#      with --context_mm 128 so each npz holds a 128 mm cube)
python scripts/05_ctfm_features.py           # frozen CT-FM embeddings -> data/features/ctfm.csv
python scripts/06_train_deep.py --model mil2d  --repeats 0 1 2 3 4
python scripts/06_train_deep.py --model ctfm3d --repeats 0 1 2 3 4
python scripts/07_compare.py --task adc_vs_scc --refs size__logreg clinical_size__logreg radiomics_tumour__logreg

# 8-9. external validation (ADC vs SCC only: no small cell in these cohorts)
python scripts/08_external_cohort.py --collection NSCLC-Radiomics --out data/external/nsclc_radiomics
python scripts/08_external_cohort.py --collection "NSCLC Radiogenomics" --out data/external/nsclc_radiogenomics
python scripts/02_extract_features.py --cohort data/external/nsclc_radiomics/cohort.csv \
    --out_dir data/external/nsclc_radiomics/features --masks tumour box gtv
python scripts/09_external_validate.py --external data/external/nsclc_radiomics \
    --clinical data/external/nsclc_radiomics/clinical.csv
# 10. the same models cross-validated inside the external cohort (is there any signal there?)
python scripts/10_within_cohort_cv.py --external data/external/nsclc_radiomics \
    --clinical data/external/nsclc_radiomics/clinical.csv
# 11. clinical comparators (age, sex, smoking) from the collection's clinical spreadsheet
python scripts/11_clinical_features.py --clinical data/raw/statistics-clinical-20201221.xlsx
python scripts/04_run_baselines.py --task adc_vs_scc --features clinical clinical_size clinical_radiomics_tumour --models logreg
# 12. the clinical comparators in the external cohorts (transferred + within-cohort CV)
python scripts/12_external_clinical.py
# 13. subgroup AUCs (sex, smoking) for ADC vs SCC -> results/adc_vs_scc/subgroups.md
python scripts/13_subgroups.py
# 14. external validation of the 2.5D MIL model: context cubes for the external A/G
#     patients (re-downloads their CT; the crops above are unchanged), then five
#     seed models trained on all internal patients and applied unchanged (GPU)
python scripts/08_external_cohort.py --collection NSCLC-Radiomics \
    --out data/external/nsclc_radiomics/context_build \
    --patients_file data/external/nsclc_radiomics/deep_patients.txt --context_mm 128
python scripts/08_external_cohort.py --collection "NSCLC Radiogenomics" \
    --out data/external/nsclc_radiogenomics/context_build \
    --patients_file data/external/nsclc_radiogenomics/deep_patients.txt --context_mm 128
python scripts/14_external_deep.py --external data/external/nsclc_radiomics data/external/nsclc_radiogenomics
# 15. paired comparison of the MIL model with every transferred comparator
python scripts/15_external_deep_compare.py
```

### External validation

Step 8 streams each patient from the TCIA API (segmentation, then the CT it
references), converts the expert contour (RTSTRUCT `GTV-1` in NSCLC-Radiomics,
DICOM SEG in NSCLC-Radiogenomics) into one box per axial slice, and runs the
same crop and threshold-mask step as step 1, so the models see the same kind of
input as in Lung-PET-CT-Dx. The expert contour is saved as `gtv` for a
sensitivity analysis. Raw DICOM is deleted after each patient.

Histology is not in the images: download each collection's clinical file from
its TCIA page and save it as `data/external/<cohort>/clinical.csv`. Step 9 fits
each pre-specified logistic model once on all internal A/G patients and applies
it unchanged (no refitting or recalibration), reporting AUC, calibration and
the paired AUC difference against the size model.

Outputs per run (`results/<task>/<features>__<model>/`): `metrics.json`
(AUC and balanced accuracy with 95% CIs, per-class sensitivity/specificity,
confusion matrix, Brier score, AUC spread over repeats), `oof_predictions.csv`,
`chosen_params.csv`; plus `results/<task>/summary.md` with a comparison table
and paired-bootstrap AUC differences.

### The metadata model is a shortcut check

`metadata` uses only acquisition parameters (scanner, kernel, slice thickness,
kVp, pixel spacing, study year). These should not predict histology. If its
AUC confidence interval excludes 0.5, the cohort is confounded (e.g. subtypes
scanned in different periods or on different scanners) and image-based models
may be learning that instead of tumour biology. Even random acquisition
parameters can, by chance, be unevenly distributed across subtypes in a
cohort of a few hundred patients (this happened in the synthetic test set:
scanner vendor vs adenocarcinoma/squamous, chi-square p = 0.004), so always
inspect the cross-tabulations behind a positive shortcut check.

### The size model is the bar to beat

Subtypes differ strongly in size (median tumour volume: adenocarcinoma 22 mL,
squamous 81 mL, small cell 93 mL). `size` (log tumour and box volume) is
therefore a required comparator: a texture or deep model only shows something
beyond size if it beats `size` in the paired comparison. Create it with

```bash
python -c "import pandas as pd, numpy as np; c=pd.read_csv('data/cohort/cohort.csv'); c=c[c.status=='ok']; pd.DataFrame({'patient':c.patient,'log_tumour_volume':np.log(c.tumour_volume_ml),'log_box_volume':np.log(c.box_volume_ml)}).to_csv('data/features/size.csv',index=False)"
```

### Acquisitions and series

Some series contain several acquisitions (contrast phases) at the same table
positions, and some annotated series are derived fused MPR images without
slice geometry. Step 01 skips the latter and keeps only the acquisition holding
most of the annotated slices (`cohort.csv: n_acquisitions`).

### Tumour mask

The collection only has bounding boxes. The default mask is the largest
connected component above -500 HU inside the 3D box (falls back to the box for
lesions with too little solid tissue; recorded in `cohort.csv:mask_method`).
`radiomics_box` features use the raw box as a sensitivity analysis.

## Testing without the real data

```bash
python -m pytest -q                                      # unit tests
python scripts/make_synthetic_dataset.py --out data/synthetic_raw
```

The synthetic set is a phantom in the TCIA folder layout (with localizer
images and annotation gaps) to exercise the full pipeline. Its results say
nothing about real performance. The unit tests include a leakage check:
with pure-noise features, nested CV must give AUC near 0.5.

## Citation

Please cite the article (see `CITATION.cff`). Journal, volume and DOI will be added on publication.

## Licence

Code: MIT (see `LICENSE`). The TCIA collections have their own licences and data-usage policies. Check each collection's page and cite the collections when you use them:

- Lung-PET-CT-Dx: https://doi.org/10.7937/TCIA.2020.NNC2-0461
- NSCLC-Radiomics: https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI
- NSCLC Radiogenomics: https://doi.org/10.7937/K9/TCIA.2017.7hs46erv

Reporting follows TRIPOD+AI and CLAIM.
