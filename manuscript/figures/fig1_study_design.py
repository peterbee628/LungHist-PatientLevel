"""Figure 1 - study design: cohorts, preprocessing and the three-level evaluation.

    python manuscript/figures/fig1_study_design.py
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from _style import INK, INK2, SERIES, save, setup

setup()
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 64)
ax.axis("off")

LIGHT = {"blue": "#e8f1fc", "orange": "#fdeee5", "aqua": "#e0f6f1", "grey": "#f3f3f3"}


def box(x, y, w, h, title, body, fill, edge):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=fill, ec=edge, lw=0.9))
    ax.text(x + 1.2, y + h - 1.3, title, fontsize=7.2, fontweight="bold", color=INK, va="top")
    ax.text(x + 1.2, y + h - 4.6, body, fontsize=6.2, color=INK, va="top", linespacing=1.35)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                 lw=0.9, color=INK2, shrinkA=0, shrinkB=0))


# column headings
for x, t in ((1, "a  Cohorts"), (36, "b  Common input pipeline"), (70, "c  Evaluation")):
    ax.text(x, 62.5, t, fontsize=9, fontweight="bold", color=INK, va="top")

# a) cohorts
box(1, 37, 31, 22, "Development: Lung-PET-CT-Dx",
    "357 annotated patients; 354 built\n"
    "Reader bounding boxes on axial CT\n"
    "ADC 250 · SCC 61 · SCLC 38\n"
    "(large cell, n = 5, excluded)\n"
    "Tasks: three-class (n = 349),\n"
    "SCLC vs NSCLC (n = 349),\n"
    "ADC vs SCC (n = 311)",
    LIGHT["blue"], SERIES[0])
box(1, 19.5, 31, 15, "External 1: NSCLC-Radiomics",
    "422 patients, RTSTRUCT GTV-1\n"
    "Stage I-IIIb, radiotherapy, 3 mm CT\n"
    "ADC 51 · SCC 152 used",
    LIGHT["orange"], SERIES[1])
box(1, 2, 31, 15, "External 2: NSCLC Radiogenomics",
    "144 patients with DICOM SEG\n"
    "Resected, mostly T1-T2, ~1.25 mm CT\n"
    "ADC 112 · SCC 29 used",
    LIGHT["orange"], SERIES[1])

# b) pipeline
steps = [
    ("Patient-level CT volume (HU)", "acquisition holding the annotation"),
    ("Per-slice bounding boxes", "expert contours -> one box per slice"),
    ("Crop +10 mm, 1 mm isotropic", "mask: largest component > −500 HU"),
    ("Features / models", "size · radiomics (tumour, box, contour)\nCT-FM embeddings · 2.5D MIL\n3D CT-FM · metadata (shortcut check)"),
]
y = 52
for i, (t, b) in enumerate(steps):
    h = 12 if i == 3 else 8.2
    box(36.5, y - h + 7, 29.5, h, t, b, LIGHT["grey"], "#c2c2c2")
    if i < 3:
        arrow(51.2, y - 1.6, 51.2, y - 3.8)
    y -= 11.2
for yy in (48, 27, 9.5):
    ax.plot([32.6, 34], [yy, yy], color=INK2, lw=0.9)
ax.plot([34, 34], [9.5, 48], color=INK2, lw=0.9)
arrow(34, 30, 35.6, 30)

# c) evaluation
box(70, 37, 29, 22, "1  Internal nested CV",
    "5 folds x 5 repeats, split by patient\n"
    "All preprocessing inside training folds\n"
    "Inner 3-fold grid search\n"
    "Patient-bootstrap 95% CI;\n"
    "paired comparison with size model",
    LIGHT["blue"], SERIES[0])
box(70, 19.5, 29, 15, "2  External validation",
    "Models fitted once on all 311\n"
    "internal ADC/SCC patients;\n"
    "applied unchanged (AUC, calibration)",
    LIGHT["orange"], SERIES[1])
box(70, 2, 29, 15, "3  Within-cohort nested CV",
    "Same pipeline trained inside each\n"
    "external cohort: is there any\n"
    "histology signal in these images?",
    LIGHT["aqua"], SERIES[2])
ax.plot([66.4, 68], [30, 30], color=INK2, lw=0.9)
ax.plot([68, 68], [9.5, 48], color=INK2, lw=0.9)
for yy in (48, 27, 9.5):
    arrow(68, yy, 69.6, yy)

save(fig, "fig1_study_design")
