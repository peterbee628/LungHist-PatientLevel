"""Figure 2 - internal (Lung-PET-CT-Dx) patient-level nested cross-validation.

a  ROC curves, ADC vs SCC (out-of-fold probabilities averaged over 5 repeats)
b  AUC with 95% patient-bootstrap CI for every model and task

    python manuscript/figures/fig2_internal_performance.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from _style import (GRID, INK, INK2, MODEL_COLOR, MODEL_LABEL, RESULTS, panel_label, parse_ci,
                    read_md_table, save, setup)

setup()
RUNS = [("radiomics_tumour", "radiomics_tumour__logreg"), ("radiomics_box", "radiomics_box__logreg"),
        ("clinical_size", "clinical_size__logreg"), ("size", "size__logreg"), ("clinical", "clinical__logreg"), ("ctfm", "ctfm__logreg"), ("deep_mil2d", "deep_mil2d"),
        ("deep_ctfm3d", "deep_ctfm3d"), ("metadata", "metadata__logreg")]
TASKS = [("three_class", "Three-class\n(macro OvR AUC)"), ("sclc_vs_nsclc", "SCLC vs NSCLC"),
         ("adc_vs_scc", "ADC vs SCC")]

fig = plt.figure(figsize=(7.2, 4.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.55], wspace=0.95)

# a) ROC, ADC vs SCC
ax = fig.add_subplot(gs[0])
ax.plot([0, 1], [0, 1], color=GRID, lw=0.8, zorder=0)
tab = read_md_table(RESULTS / "adc_vs_scc" / "comparison.md", "| Run |").set_index("Run")
for key, run in [r for r in RUNS if r[0] != "clinical"]:
    df = pd.read_csv(RESULTS / "adc_vs_scc" / run / "oof_predictions.csv")
    fpr, tpr, _ = roc_curve(df.label, df.p_squamous_cell)
    est = parse_ci(tab.loc[run, "AUC (95% CI)"])[0]
    ax.plot(fpr, tpr, color=MODEL_COLOR[key], lw=1.6 if key in ("radiomics_tumour", "size") else 1.0,
            label=f"{MODEL_LABEL[key]}  {est:.2f}", zorder=3 if key == "radiomics_tumour" else 2)
ax.set(xlim=(0, 1), ylim=(0, 1.005), xlabel="1 - specificity", ylabel="Sensitivity", aspect="equal")
ax.set_title("ADC vs SCC (n = 311)")
ax.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.2), fontsize=5.9, handlelength=1.4, ncol=1,
          title="Model (AUC)", title_fontsize=6.2, alignment="left")
fig.text(0.02, 0.97, "a", fontsize=10, fontweight="bold", va="top")

# b) forest plot
ax = fig.add_subplot(gs[1])
n_runs = len(RUNS)
gap = 1.6
yticks, ylabels = [], []
for t, (task, tname) in enumerate(TASKS):
    tab = read_md_table(RESULTS / task / "comparison.md", "| Run |").set_index("Run")
    base = t * (n_runs + gap)
    for i, (key, run) in enumerate(RUNS):
        est, lo, hi = parse_ci(tab.loc[run, "AUC (95% CI)"])
        y = base + i
        ax.plot([lo, hi], [y, y], color=MODEL_COLOR[key], lw=1.2, solid_capstyle="round")
        ax.plot(est, y, "o", ms=4.2, color=MODEL_COLOR[key], mec="white", mew=0.6, zorder=3)
        ax.text(1.005, y, f"{est:.3f}", va="center", fontsize=6, color=INK2, transform=ax.get_yaxis_transform())
    ax.text(0.205, base - 0.95, tname.replace("\n", " "), fontsize=7, fontweight="bold", color=INK, va="center")
    yticks += [base + i for i in range(n_runs)]
    ylabels += [MODEL_LABEL[k] for k, _ in RUNS]
ax.axvline(0.5, color=INK2, lw=0.7, ls=(0, (2, 2)))
ax.set_yticks(yticks, ylabels, fontsize=6.2)
ax.set_ylim(len(TASKS) * (n_runs + gap) - gap + 0.2, -2.0)
ax.set_xlim(0.2, 0.92)
ax.set_xlabel("AUC (95% CI)")
ax.grid(axis="x", color=GRID, lw=0.5)
ax.tick_params(axis="y", length=0)
ax.set_title("All tasks, patient-level nested CV")
fig.text(0.40, 0.97, "b", fontsize=10, fontweight="bold", va="top")

save(fig, "fig2_internal_performance")
