"""Shared style and paths for the manuscript figures.

Every figure script reads the result files of the pipeline (results/, data/)
and writes <name>.png (600 dpi) and <name>.svg next to itself:

    python manuscript/figures/fig2_internal_performance.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent
ROOT = FIG_DIR.parent.parent              # LungHist-PatientLevel/
RESULTS = ROOT / "results"
DATA = ROOT / "data"

# validated categorical palette, fixed order (blue, orange, aqua, yellow, magenta, green, violet, red)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEUTRAL = "#9c9c9c"

# one colour per feature set / model, used in every figure
MODEL_COLOR = {
    "size": SERIES[1],
    "radiomics_tumour": SERIES[0],
    "radiomics_box": SERIES[2],
    "radiomics_gtv": SERIES[6],
    "ctfm": SERIES[4],
    "deep_mil2d": SERIES[3],
    "deep_ctfm3d": SERIES[5],
    "metadata": NEUTRAL,
    "clinical_size": SERIES[7],
    "clinical": INK2,
}
MODEL_LABEL = {
    "size": "Size (log volume)",
    "radiomics_tumour": "Radiomics, tumour mask",
    "radiomics_box": "Radiomics, box",
    "radiomics_gtv": "Radiomics, expert contour",
    "ctfm": "CT-FM embeddings (linear)",
    "deep_mil2d": "2.5D attention MIL",
    "deep_ctfm3d": "3D CT-FM fine-tuned",
    "metadata": "Acquisition metadata",
    "clinical_size": "Clinical + size",
    "clinical": "Clinical (age, sex, smoking)",
}
HIST_COLOR = {"A": SERIES[0], "G": SERIES[1], "B": SERIES[2]}
HIST_LABEL = {"A": "Adenocarcinoma", "G": "Squamous cell", "B": "Small cell"}


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 7.5,
        "axes.labelcolor": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "svg.fonttype": "none",          # keep text editable in the SVG
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def panel_label(ax, letter, x=-0.14, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left",
            color=INK)


def save(fig, name):
    for ext, kw in (("png", {"dpi": 600}), ("svg", {})):
        fig.savefig(FIG_DIR / f"{name}.{ext}", **kw)
    plt.close(fig)
    print(f"wrote {FIG_DIR / name}.png / .svg")


def read_md_table(path, header_startswith):
    """Parse the first markdown table whose header row starts with the given text."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.startswith(header_startswith):
            cols = [c.strip() for c in line.strip("|").split("|")]
            rows = []
            for row in lines[i + 2:]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip() for c in row.strip("|").split("|")])
            return pd.DataFrame(rows, columns=cols)
    raise KeyError(header_startswith)


def parse_ci(text):
    """'0.838 (0.785-0.888)' -> (0.838, 0.785, 0.888)"""
    est, rest = text.split(" (")
    lo, hi = rest.rstrip(")").split("-")
    return float(est), float(lo), float(hi)


def binary_auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p)


def bootstrap_auc_ci(y, p, n_boot=2000, seed=0):
    """Percentile CI, resampling patients stratified by class (as lunghist.metrics)."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    idx = [np.flatnonzero(y == c) for c in np.unique(y)]
    stats = []
    for _ in range(n_boot):
        s = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idx])
        stats.append(binary_auc(y[s], p[s]))
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))
