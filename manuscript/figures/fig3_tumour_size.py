"""Figure 3 - tumour size: the dominant, cohort-specific signal.

a  Tumour volume (threshold mask inside the per-slice boxes) by histology in the
   development cohort and both external cohorts (log scale), with the SCC/ADC
   ratio of medians.
b  Development cohort, ADC vs SCC: AUC of the out-of-fold radiomics and size
   predictions inside tertiles of tumour volume (is there signal beyond size?).

Also prints a likelihood-ratio test of adding the radiomics out-of-fold logit
to log tumour volume (development cohort).

    python manuscript/figures/fig3_tumour_size.py
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

from _style import (DATA, GRID, HIST_COLOR, HIST_LABEL, INK, INK2, MODEL_COLOR, MODEL_LABEL, RESULTS,
                    binary_auc, bootstrap_auc_ci, save, setup)

sys.path.insert(0, str(DATA.parent / "scripts"))
sys.path.insert(0, str(DATA.parent))
ext = __import__("09_external_validate")

setup()


def cohort_volumes():
    c = pd.read_csv(DATA / "cohort" / "cohort.csv")
    c = c[c.status == "ok"]
    out = [("Lung-PET-CT-Dx\n(development)", c[c.histology.isin(["A", "G", "B"])][["histology", "tumour_volume_ml"]])]
    for name, folder in (("NSCLC-Radiomics\n(external 1)", "nsclc_radiomics"),
                         ("NSCLC Radiogenomics\n(external 2)", "nsclc_radiogenomics")):
        e = pd.read_csv(DATA / "external" / folder / "cohort.csv")
        e = e[e.status == "ok"].drop_duplicates("patient")
        e["histology"] = e.patient.map(ext.read_clinical(DATA / "external" / folder / "clinical.csv"))
        out.append((name, e[e.histology.isin(["A", "G"])][["histology", "tumour_volume_ml"]]))
    return out


fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.35})

# a) volumes
ax = axes[0]
rng = np.random.default_rng(1)
xt, xl = [], []
for i, (name, df) in enumerate(cohort_volumes()):
    hs = [h for h in ("A", "G", "B") if h in set(df.histology)]
    for j, h in enumerate(hs):
        x = i * 4 + j
        v = df.loc[df.histology == h, "tumour_volume_ml"].astype(float).to_numpy()
        ax.scatter(x + rng.uniform(-0.28, 0.28, len(v)), v, s=3.5, color=HIST_COLOR[h], alpha=0.45, lw=0,
                   rasterized=True)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([x - 0.36, x + 0.36], [med, med], color=INK, lw=1.4, solid_capstyle="butt")
        ax.plot([x, x], [q1, q3], color=INK, lw=0.8)
        ax.text(x, 1500, f"{med:.0f}" if med >= 10 else f"{med:.1f}", ha="center", fontsize=6, color=INK2)
    a = df.loc[df.histology == "A", "tumour_volume_ml"].median()
    g = df.loc[df.histology == "G", "tumour_volume_ml"].median()
    p = stats.mannwhitneyu(df.loc[df.histology == "G", "tumour_volume_ml"],
                           df.loc[df.histology == "A", "tumour_volume_ml"]).pvalue
    ax.text(i * 4 + 0.5, 4200, f"SCC/ADC {g / a:.1f}x\n(p = {p:.1g})" if p >= 1e-3 else f"SCC/ADC {g / a:.1f}x\n(p < 0.001)",
            ha="center", fontsize=6.3, color=INK, fontweight="bold")
    print(f"{name.splitlines()[0]}: median A {a:.1f} mL, G {g:.1f} mL, ratio {g / a:.2f}, Mann-Whitney p = {p:.2g}")
    xt.append(i * 4 + (len(hs) - 1) / 2)
    xl.append(name)
ax.set_yscale("log")
ax.set_ylim(0.08, 9000)
ax.set_xticks(xt, xl, fontsize=6.6)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("Tumour volume (mL, log scale)")
ax.grid(axis="y", color=GRID, lw=0.5)
handles = [plt.Line2D([], [], marker="o", ls="", ms=4, color=HIST_COLOR[h], label=HIST_LABEL[h]) for h in "AGB"]
ax.legend(handles=handles, loc="lower right", ncol=3, fontsize=6.2, handletextpad=0.2, columnspacing=0.8)
ax.set_title("Tumour volume by histology")
ax.text(-0.13, 1.04, "a", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

# b) within-tertile AUC, development cohort
c = pd.read_csv(DATA / "cohort" / "cohort.csv").set_index("patient")
r = pd.read_csv(RESULTS / "adc_vs_scc" / "radiomics_tumour__logreg" / "oof_predictions.csv").set_index("patient")
s = pd.read_csv(RESULTS / "adc_vs_scc" / "size__logreg" / "oof_predictions.csv").set_index("patient")
d = pd.DataFrame({"y": r.label, "rad": r.p_squamous_cell, "size": s.p_squamous_cell.reindex(r.index),
                  "vol": c.tumour_volume_ml.reindex(r.index)})
d["tertile"] = pd.qcut(d.vol, 3, labels=False)

ax = axes[1]
for k, key in enumerate(("size", "radiomics_tumour")):
    col = "size" if key == "size" else "rad"
    for t, g in d.groupby("tertile"):
        est = binary_auc(g.y, g[col])
        lo, hi = bootstrap_auc_ci(g.y.to_numpy(), g[col].to_numpy())
        x = t + (k - 0.5) * 0.28
        ax.plot([x, x], [lo, hi], color=MODEL_COLOR[key], lw=1.2)
        ax.plot(x, est, "o", ms=4.5, color=MODEL_COLOR[key], mec="white", mew=0.6,
                label=MODEL_LABEL[key] if t == 0 else None)
        print(f"tertile {t} ({g.vol.min():.1f}-{g.vol.max():.1f} mL, SCC {int(g.y.sum())}/{len(g)}): "
              f"{key} AUC {est:.3f} ({lo:.3f}-{hi:.3f})")
labels = []
for t, g in d.groupby("tertile"):
    labels.append(f"{g.vol.min():.0f}-{g.vol.max():.0f} mL\nSCC {int(g.y.sum())}/{len(g)}")
ax.axhline(0.5, color=INK2, lw=0.7, ls=(0, (2, 2)))
ax.set_xticks(range(3), labels, fontsize=6.2)
ax.tick_params(axis="x", length=0)
ax.set_ylim(0.2, 1.02)
ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("AUC within volume tertile (95% CI)")
ax.grid(axis="y", color=GRID, lw=0.5)
ax.legend(loc="lower left", fontsize=6.2)
ax.set_title("Development cohort, ADC vs SCC")
ax.text(-0.2, 1.04, "b", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

# likelihood-ratio test: does the radiomics OOF logit add to log volume?
logit = np.log(d.rad / (1 - d.rad)).to_numpy()
lv = np.log(d.vol.to_numpy())
y = d.y.to_numpy()


def loglik(X):
    m = LogisticRegression(C=1e8, max_iter=10000).fit(X, y)
    p = m.predict_proba(X)[:, 1]
    return np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


lr = 2 * (loglik(np.c_[lv, logit]) - loglik(lv[:, None]))
print(f"LR test, radiomics OOF logit added to log volume: chi2 = {lr:.1f}, df = 1, p = {stats.chi2.sf(lr, 1):.2g}")

save(fig, "fig3_tumour_size")
