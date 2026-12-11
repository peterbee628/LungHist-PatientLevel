#!/usr/bin/env python3
"""
Step 11 - clinical comparators for the development cohort.

    python scripts/11_clinical_features.py --clinical data/raw/statistics-clinical-20201221.xlsx
    python scripts/04_run_baselines.py --task adc_vs_scc --features clinical clinical_size clinical_radiomics_tumour --models logreg

The Lung-PET-CT-Dx collection page provides a clinical spreadsheet (sex, age,
weight, TNM, grading, smoking history). TNM and grading are NOT used as
predictors: T stage encodes tumour size, and grade is partly defined by
histology. Writes to data/features/:
    clinical.csv                   age, male sex, smoking history
    clinical_size.csv              clinical + log tumour / box volume
    clinical_radiomics_tumour.csv  clinical + tumour-mask radiomics
    clinical_table.csv             all spreadsheet fields per patient (Table 1)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clinical", default=Path("data/raw/statistics-clinical-20201221.xlsx"), type=Path)
    ap.add_argument("--cohort", default=Path("data/cohort/cohort.csv"), type=Path)
    ap.add_argument("--feature_dir", default=Path("data/features"), type=Path)
    args = ap.parse_args()

    cl = pd.read_excel(args.clinical, engine="openpyxl")
    cl.columns = [c.strip().replace("Ｍ", "M") for c in cl.columns]   # full-width M in 'M-Stage'
    cl["patient"] = cl["NewPatientID"].astype(str).str.strip()
    cohort = pd.read_csv(args.cohort)
    cohort = cohort[cohort.status == "ok"]
    cl = cl[cl.patient.isin(set(cohort.patient))].drop_duplicates("patient").set_index("patient")
    print(f"clinical rows matched to the cohort: {len(cl)} of {len(cohort)}")

    clinical = pd.DataFrame({
        "age": pd.to_numeric(cl["Age"], errors="coerce"),
        "male": cl["Sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0}),
        "smoker": pd.to_numeric(cl["Smoking History"], errors="coerce"),
    }).reindex(cohort.patient)          # missing patients stay NaN (imputed inside the CV folds)
    clinical.index.name = "patient"

    c = cohort.set_index("patient")
    size = pd.DataFrame({"log_tumour_volume": np.log(c.tumour_volume_ml), "log_box_volume": np.log(c.box_volume_ml)})
    rad = pd.read_csv(args.feature_dir / "radiomics_tumour.csv", index_col="patient")

    clinical.to_csv(args.feature_dir / "clinical.csv")
    clinical.join(size).to_csv(args.feature_dir / "clinical_size.csv")
    clinical.join(rad, how="inner").to_csv(args.feature_dir / "clinical_radiomics_tumour.csv")
    cl.drop(columns=["No."], errors="ignore").to_csv(args.feature_dir / "clinical_table.csv")
    print(clinical.describe().round(2).to_string())


if __name__ == "__main__":
    main()
