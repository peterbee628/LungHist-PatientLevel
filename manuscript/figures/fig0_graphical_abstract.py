"""Graphical abstract (central illustration): the study's message in three panels.

    a  development cohort: CT models look good, but size alone is close
    b  why: SCC tumours are much larger than ADC only in the development cohort
    c  external cohorts: size and radiomics collapse; deep MIL and clinical keep modest AUCs

    python manuscript/figures/fig0_graphical_abstract.py

Every number is read from the pipeline's result files.
"""

import sys

import matplotlib.pyplot as plt
import pandas as pd

from _style import DATA, GRID, INK, INK2, MODEL_COLOR, RESULTS, SERIES, parse_ci, read_md_table, save, setup

sys.path.insert(0, str(DATA.parent / "scripts"))
sys.path.insert(0, str(DATA.parent))
ext_io = __import__("09_external_validate")

setup()
COHORTS = [("nsclc_radiomics", "NSCLC-\nRadiomics"), ("nsclc_radiogenomics", "NSCLC\nRadio-\ngenomics")]

# ---- numbers -------------------------------------------------------------
internal = read_md_table(RESULTS / "adc_vs_scc" / "comparison.md", "| Run |").set_index("Run")
dev = {k: parse_ci(internal.loc[f"{k}__logreg", "AUC (95% CI)"]) for k in ("size", "clinical_size", "radiomics_tumour")}
dev["deep_mil2d"] = parse_ci(internal.loc["deep_mil2d", "AUC (95% CI)"])

coh = pd.read_csv(DATA / "cohort" / "cohort.csv")
coh = coh[(coh.status == "ok") & coh.histology.isin(["A", "G"])]
med = coh.groupby("histology").tumour_volume_ml.median()
ratio = {"Lung-PET-\nCT-Dx":med["G"] / med["A"]}

ext = {}
for folder, label in COHORTS:
    base = DATA / "external" / folder / "validation"
    # SCC/ADC median volume ratio from unrounded per-patient volumes (as Table 1 and Fig 3)
    e = pd.read_csv(DATA / "external" / folder / "cohort.csv")
    e = e[e.status == "ok"].drop_duplicates("patient")
    e["histology"] = e.patient.map(ext_io.read_clinical(DATA / "external" / folder / "clinical.csv"))
    m = e[e.histology.isin(["A", "G"])].groupby("histology").tumour_volume_ml.median()
    ratio[label] = m["G"] / m["A"]
    val = read_md_table(base / "metrics.md", "| Features |").set_index("Features")
    clin = read_md_table(base / "clinical_metrics.md", "| Features |").set_index("Features")
    ext[label] = {"size": parse_ci(val.loc["size", "AUC (95% CI)"]),
                  "radiomics_tumour": parse_ci(val.loc["radiomics_tumour", "AUC (95% CI)"]),
                  "clinical": parse_ci(clin.loc["clinical", "Transferred AUC (95% CI)"]),
                  "deep_mil2d": parse_ci(read_md_table(DATA / "external" / folder / "validation_deep" / "metrics.md",
                                                       "| Model |").set_index("Model").loc["deep_mil2d", "AUC (95% CI)"])}

# ---- figure --------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.05, 1.0, 1.2], "wspace": 0.7})


def ci_row(ax, y, est, lo, hi, color, marker="o"):
    ax.plot([lo, hi], [y, y], color=color, lw=1.6, solid_capstyle="round")
    ax.plot(est, y, marker, ms=5.5, color=color, mec="white", mew=0.8)


# a) development cohort
ax = axes[0]
rows = [("radiomics_tumour", "Radiomics"), ("deep_mil2d", "Deep learning\n(2.5D MIL)"),
        ("clinical_size", "Clinical + size"), ("size", "Size only")]
for i, (k, lab) in enumerate(rows):
    est, lo, hi = dev[k]
    ci_row(ax, i, est, lo, hi, MODEL_COLOR[k])
    ax.text(hi + 0.012, i, f"{est:.2f}", va="center", fontsize=6.8, color=INK)
ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=6.8)
ax.set_ylim(len(rows) - 0.4, -0.6)
ax.set_xlim(0.65, 0.97)
ax.set_xticks([0.7, 0.8, 0.9])
ax.grid(axis="x", color=GRID, lw=0.5)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("AUC, ADC vs SCC (95% CI)")
ax.set_title("Development cohort:\nsize alone is close", fontsize=8)

# b) volume ratio
ax = axes[1]
labels = list(ratio)
cols = [SERIES[1], INK2, INK2]
bars = ax.bar(range(3), [ratio[k] for k in labels], color=cols, width=0.62)
for i, k in enumerate(labels):
    ax.text(i, ratio[k] + 0.08, f"{ratio[k]:.1f}×", ha="center", va="bottom", fontsize=7, color=INK)
ax.axhline(1, color=INK2, lw=0.7, ls=(0, (2, 2)))
ax.set_xticks(range(3), labels, fontsize=5.8)
ax.set_ylim(0, 4.4)
ax.set_ylabel("Median volume, SCC / ADC")
ax.set_title("SCC much larger only\nin development data", fontsize=8)

# c) external
ax = axes[2]
series = [("radiomics_tumour", "Radiomics", "o"), ("size", "Size only", "s"), ("deep_mil2d", "Deep learning (2.5D MIL)", "^"),
          ("clinical", "Clinical (age, sex ± smoking)", "D")]
xs = {"Development": 0, **{lab: j + 1 for j, (_, lab) in enumerate(COHORTS)}}
devc = {"radiomics_tumour": dev["radiomics_tumour"], "size": dev["size"], "deep_mil2d": dev["deep_mil2d"]}
for s_i, (k, lab, mk) in enumerate(series):
    col = MODEL_COLOR[k]
    off = (s_i - 1.5) * 0.13
    pts = ([(0, devc[k][0])] if k in devc else []) + [(xs[c] + off, ext[c][k][0]) for _, c in COHORTS]
    for _, c in COHORTS:
        est, lo, hi = ext[c][k]
        ax.plot([xs[c] + off] * 2, [lo, hi], color=col, lw=1.2, alpha=0.55)
    if k in devc:
        est, lo, hi = devc[k]
        ax.plot([off] * 2, [lo, hi], color=col, lw=1.2, alpha=0.55)
        pts[0] = (off, est)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], mk + "-", color=col, ms=4.8, lw=1.0, mec="white", mew=0.6,
            label=lab)
ax.axhline(0.5, color=INK2, lw=0.7, ls=(0, (2, 2)))
ax.text(-0.35, 0.505, "chance", fontsize=5.8, color=INK2, va="bottom", ha="left")
ax.set_xticks([0, 1, 2], ["Develop-\nment\n(nested CV)"] + [lab for _, lab in COHORTS], fontsize=5.8)
ax.set_xlim(-0.4, 2.5)
ax.set_ylim(0.28, 0.92)
ax.set_ylabel("AUC (95% CI)")
ax.grid(axis="y", color=GRID, lw=0.5)
ax.set_title("External cohorts: size and radiomics\ncollapse; deep MIL, clinical modest", fontsize=8)
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=5.8, handlelength=1.6, borderaxespad=0.1)

for a_i, ax in enumerate(axes):
    ax.text(-0.02 if a_i else -0.62, 1.2, "abc"[a_i], transform=ax.transAxes, fontsize=10, fontweight="bold",
            color=INK, va="bottom")
fig.text(0.5, -0.1, "CT 'histology' prediction in Lung-PET-CT-Dx is largely tumour size, a cohort-specific shortcut; "
         "only deep MIL kept modest external discrimination, no better than clinical variables.", ha="center", fontsize=7, color=INK,
         style="italic")
save(fig, "fig0_graphical_abstract")
