#!/usr/bin/env python3
"""
Step 15 - paired comparison of the externally validated 2.5D MIL model with
every transferred comparator (ADC vs SCC).

    python scripts/15_external_deep_compare.py

Reads, for each external cohort, the MIL predictions of step 14
(validation_deep/predictions.csv), the image-model predictions of step 9
(validation/predictions.csv) and the clinical predictions of step 12
(validation/clinical_predictions.csv). Reports the paired bootstrap AUC
difference MIL - reference on the same patients.
Writes <external>/validation_deep/comparisons.md.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lunghist.metrics import paired_bootstrap_difference  # noqa: E402

COHORTS = ["nsclc_radiomics", "nsclc_radiogenomics"]
REFS = ["size", "radiomics_tumour", "radiomics_box", "radiomics_gtv", "clinical", "clinical_size"]


def main():
    for folder in COHORTS:
        base = ROOT / "data" / "external" / folder
        deep = pd.read_csv(base / "validation_deep" / "predictions.csv", index_col="patient")
        img = pd.read_csv(base / "validation" / "predictions.csv", index_col="patient")
        clin = pd.read_csv(base / "validation" / "clinical_predictions.csv", index_col="patient")
        refs = img.drop(columns="label").join(clin.drop(columns="label"), how="outer")
        lines = [f"# 2.5D MIL vs transferred comparators: {folder} (ADC vs SCC)", "",
                 "| Reference | Patients | Difference AUC(MIL) - AUC(ref) (95% CI) | p |", "|---|---|---|---|"]
        for ref in REFS:
            common = deep.index.intersection(refs[ref].dropna().index)
            y = deep.loc[common, "label"].to_numpy()
            pm = deep.loc[common, "deep_mil2d"].to_numpy()
            pr = refs.loc[common, ref].to_numpy()
            d = paired_bootstrap_difference(y, np.c_[1 - pm, pm], np.c_[1 - pr, pr])
            lines.append(f"| {ref} | {len(common)} | {d['difference']:+.3f} ({d['ci_low']:+.3f} to "
                         f"{d['ci_high']:+.3f}) | {d['p_value']:.3f} |")
        (base / "validation_deep" / "comparisons.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print("\n".join(lines), "\n")


if __name__ == "__main__":
    main()
