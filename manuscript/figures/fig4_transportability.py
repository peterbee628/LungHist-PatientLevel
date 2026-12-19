"""Figure 4 - transportability: the same models evaluated three ways.

For each external cohort and feature set:
    development  - internal nested CV on Lung-PET-CT-Dx (ADC vs SCC)
    transferred  - model fitted on all internal patients, applied unchanged
    re-trained   - nested CV inside the external cohort itself (not for the deep model)

    python manuscript/figures/fig4_transportability.py
"""

import matplotlib.pyplot as plt

from _style import DATA, GRID, INK, INK2, MODEL_LABEL, RESULTS, SERIES, parse_ci, read_md_table, save, setup

setup()
SETS = ["size", "radiomics_tumour", "radiomics_box", "radiomics_gtv", "deep_mil2d", "clinical", "clinical_size"]
LEVELS = [("development", "Development cohort, nested CV", SERIES[0], "o"),
          ("transfer", "Transferred unchanged to external cohort", SERIES[1], "s"),
          ("within", "Re-trained inside external cohort (nested CV)", SERIES[2], "D")]
COHORTS = [("nsclc_radiomics", "NSCLC-Radiomics (ADC 51, SCC 152)"),
           ("nsclc_radiogenomics", "NSCLC Radiogenomics (ADC 112, SCC 29)")]

internal = read_md_table(RESULTS / "adc_vs_scc" / "comparison.md", "| Run |").set_index("Run")
fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.3), sharey=True, gridspec_kw={"wspace": 0.08})
for a, (folder, title) in enumerate(COHORTS):
    ax = axes[a]
    val = read_md_table(DATA / "external" / folder / "validation" / "metrics.md", "| Features |").set_index("Features")
    wcv = read_md_table(DATA / "external" / folder / "within_cv" / "metrics.md", "| Features |").set_index("Features")
    clin = read_md_table(DATA / "external" / folder / "validation" / "clinical_metrics.md",
                         "| Features |").set_index("Features")
    deep = read_md_table(DATA / "external" / folder / "validation_deep" / "metrics.md", "| Model |").set_index("Model")
    for i, fs in enumerate(SETS):
        if fs == "deep_mil2d":  # deep model: transferred only (not re-trained inside the external cohorts)
            vals = {"transfer": parse_ci(deep.loc[fs, "AUC (95% CI)"]),
                    "development": parse_ci(internal.loc[fs, "AUC (95% CI)"])}
        elif fs.startswith("clinical"):
            vals = {"transfer": parse_ci(clin.loc[fs, "Transferred AUC (95% CI)"]),
                    "within": parse_ci(clin.loc[fs, "Within-cohort nested CV AUC (95% CI)"])}
        else:
            vals = {"transfer": parse_ci(val.loc[fs, "AUC (95% CI)"]), "within": parse_ci(wcv.loc[fs, "AUC (95% CI)"])}
        if f"{fs}__logreg" in internal.index:
            vals["development"] = parse_ci(internal.loc[f"{fs}__logreg", "AUC (95% CI)"])
        for k, (lev, lab, col, mk) in enumerate(LEVELS):
            if lev not in vals:
                continue
            est, lo, hi = vals[lev]
            y = i + (k - 1) * 0.24
            ax.plot([lo, hi], [y, y], color=col, lw=1.2, solid_capstyle="round")
            ax.plot(est, y, mk, ms=4.2, color=col, mec="white", mew=0.6, label=lab if (i == 0 and a == 0) else None)
            ax.text(0.985, y, f"{est:.2f}", va="center", ha="right", fontsize=5.8, color=INK2,
                    transform=ax.get_yaxis_transform())
    ax.axvline(0.5, color=INK2, lw=0.7, ls=(0, (2, 2)))
    ax.set_xlim(0.25, 0.98)
    ax.set_ylim(len(SETS) - 0.5, -0.6)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_xlabel("AUC, ADC vs SCC (95% CI)")
    ax.set_title(title, fontsize=7.8)
    ax.text(-0.04 if a else -0.5, 1.1, "ab"[a], transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", color=INK)
axes[0].set_yticks(range(len(SETS)), [{"clinical": "Clinical\n(age, sex ± smoking)"}.get(s, MODEL_LABEL[s].replace(", ", ",\n"))
                                             for s in SETS], fontsize=6.6)
axes[0].tick_params(axis="y", length=0)
axes[1].tick_params(axis="y", length=0)
fig.legend(loc="lower center", bbox_to_anchor=(0.55, -0.06), ncol=3, fontsize=6.4, handletextpad=0.3)
axes[0].text(0.62, 2.76, "no development-cohort analogue", fontsize=5.6, color=INK2, va="center")
axes[0].text(0.27, 4.24, "not re-trained", fontsize=5.6, color=INK2, va="center")
save(fig, "fig4_transportability")
