"""Figure 5 - calibration of the transferred models in the external cohorts.

Observed SCC proportion against mean predicted probability in quintiles of the
prediction (logistic models fitted on all internal ADC/SCC patients, applied
unchanged; 2.5D MIL: five seed models trained on all internal patients,
averaged). Calibration slope from the validation metrics.

    python manuscript/figures/fig5_calibration.py
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _style import DATA, GRID, INK, INK2, MODEL_COLOR, MODEL_LABEL, save, setup

setup()
COHORTS = [("nsclc_radiomics", "NSCLC-Radiomics"), ("nsclc_radiogenomics", "NSCLC Radiogenomics")]
SETS = ["size", "radiomics_tumour", "radiomics_box", "deep_mil2d"]

fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.4), gridspec_kw={"wspace": 0.3})
for a, (folder, title) in enumerate(COHORTS):
    ax = axes[a]
    pred = pd.read_csv(DATA / "external" / folder / "validation" / "predictions.csv")
    meta = json.loads((DATA / "external" / folder / "validation" / "metrics.json").read_text())
    deep = pd.read_csv(DATA / "external" / folder / "validation_deep" / "predictions.csv")
    pred = pred.merge(deep[["patient", "deep_mil2d"]], on="patient", how="left")
    meta["deep_mil2d"] = json.loads((DATA / "external" / folder / "validation_deep" / "metrics.json").read_text())
    ax.plot([0, 1], [0, 1], color=GRID, lw=0.9, zorder=0)
    prev = pred.label.mean()
    ax.axhline(prev, color=INK2, lw=0.7, ls=(0, (2, 2)))
    ax.text(0.98, 0.03, f"dashed line: observed\nSCC prevalence {prev:.2f}", fontsize=5.8, color=INK2, ha="right")
    for fs in SETS:
        d = pred[["label", fs]].dropna()
        q = pd.qcut(d[fs].rank(method="first"), 5, labels=False)
        g = d.groupby(q).agg(p=(fs, "mean"), o=("label", "mean"), n=("label", "size"))
        se = np.sqrt(g.o * (1 - g.o) / g.n)
        ax.errorbar(g.p, g.o, yerr=1.96 * se, color=MODEL_COLOR[fs], lw=1.2, marker="o", ms=3.8, mec="white",
                    mew=0.5, elinewidth=0.6, capsize=0,
                    label=f"{MODEL_LABEL[fs]} (slope {meta[fs]['calibration_slope']:.2f})")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted probability of SCC", aspect="equal")
    if a == 0:
        ax.set_ylabel("Observed proportion SCC")
    ax.set_title(f"{title} (n = {len(pred)})", fontsize=7.8)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=5.9)
    ax.text(-0.2, 1.04, "ab"[a], transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", color=INK)
save(fig, "fig5_calibration")
