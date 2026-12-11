#!/usr/bin/env python3
"""
Step 13 - subgroup performance (ADC vs SCC, development cohort) by sex and smoking.

    python scripts/13_subgroups.py

Uses the out-of-fold predictions of steps 4/6 and data/features/clinical.csv.
Writes results/adc_vs_scc/subgroups.md (AUC with 95% class-stratified
patient-bootstrap CI per subgroup and model).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "adc_vs_scc"
RUNS = [("radiomics_tumour__logreg", "Radiomics, tumour (LR)"), ("clinical_size__logreg", "Clinical + size (LR)"),
        ("size__logreg", "Size (LR)"), ("deep_mil2d", "2.5D MIL")]


def auc_ci(y, p, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(y == c) for c in (0, 1)]
    stats = [roc_auc_score(y[s], p[s]) for s in
             (np.concatenate([rng.choice(ix, len(ix)) for ix in idx]) for _ in range(n_boot))]
    return roc_auc_score(y, p), np.quantile(stats, 0.025), np.quantile(stats, 0.975)


def main():
    clin = pd.read_csv(ROOT / "data" / "features" / "clinical.csv", index_col="patient")
    groups = [("Women", clin.male == 0), ("Men", clin.male == 1),
              ("Never-smokers", clin.smoker == 0), ("Ever-smokers", clin.smoker == 1)]
    lines = ["# ADC vs SCC: subgroup AUC, development cohort (out-of-fold predictions)", "",
             "| Subgroup | ADC / SCC | " + " | ".join(lab for _, lab in RUNS) + " |",
             "|---|---|" + "---|" * len(RUNS)]
    preds = {r: pd.read_csv(RES / r / "oof_predictions.csv", index_col="patient") for r, _ in RUNS}
    for name, mask in groups:
        pats = mask[mask].index
        cells = []
        for r, _ in RUNS:
            d = preds[r].loc[preds[r].index.intersection(pats)]
            y, p = d.label.to_numpy(), d.p_squamous_cell.to_numpy()
            est, lo, hi = auc_ci(y, p)
            cells.append(f"{est:.3f} ({lo:.3f}-{hi:.3f})")
        n_g = int(y.sum())
        lines.append(f"| {name} | {len(y) - n_g} / {n_g} | " + " | ".join(cells) + " |")
    (RES / "subgroups.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
