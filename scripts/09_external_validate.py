#!/usr/bin/env python3
"""
Step 9 - external validation of the pre-specified ADC vs SCC models.

    python scripts/02_extract_features.py --cohort data/external/nsclc_radiomics/cohort.csv \
        --out_dir data/external/nsclc_radiomics/features --masks tumour box gtv
    python scripts/09_external_validate.py --external data/external/nsclc_radiomics \
        --clinical data/external/nsclc_radiomics/clinical.csv

Each model is fitted ONCE on all internal (Lung-PET-CT-Dx) A/G patients, with
hyper-parameters chosen by the same 3-fold inner CV as step 4, and applied
unchanged to the external cohort (no refitting, no recalibration).

Models (all logistic regression, as pre-specified in stage 1):
    size              log tumour volume + log box volume (the bar to beat)
    radiomics_tumour  primary model
    radiomics_box     sensitivity
and, as a sensitivity analysis, the radiomics_tumour model applied to
features of the expert contour (radiomics_gtv).

The clinical file needs a patient column (PatientID / Case ID / ...) and a
histology column; adenocarcinoma -> A, squamous cell -> G, others excluded.
Writes <external>/validation/: metrics.md, predictions.csv, metrics.json.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lunghist.cv import build_model  # noqa: E402
from lunghist.labels import task_label  # noqa: E402
from lunghist.metrics import paired_bootstrap_difference, summarize  # noqa: E402

TASK = "adc_vs_scc"
NAMES = ["adenocarcinoma", "squamous_cell"]


def histology_to_code(text) -> str:
    t = str(text).strip().lower()
    if re.search(r"adeno", t):
        return "A"
    if re.search(r"squam", t):
        return "G"
    return "other"


def read_clinical(path: Path) -> pd.Series:
    df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
    def pick(patterns):
        for pat in patterns:  # most specific pattern first
            hit = [c for c in df.columns if re.fullmatch(pat, c.strip(), re.I)]
            if hit:
                return hit[0]
        raise KeyError(f"no column matching {patterns}")
    pcol = pick([r"patient\s*id", r"case\s*id", r"patient", r".*(patient|case).*id.*"])
    hcol = pick([r"histology", r"histolog\w*\s*(type)?"])
    df = df[[pcol, hcol]].dropna(subset=[pcol]).drop_duplicates(pcol)
    print(f"clinical: patient column '{pcol}', histology column '{hcol}'")
    print(df[hcol].fillna("NA").value_counts().to_string())
    return pd.Series(df[hcol].map(histology_to_code).to_numpy(), index=df[pcol].astype(str).str.strip())


def size_features(cohort: pd.DataFrame) -> pd.DataFrame:
    c = cohort.set_index("patient")
    return pd.DataFrame({"log_tumour_volume": np.log(c.tumour_volume_ml.astype(float)),
                         "log_box_volume": np.log(c.box_volume_ml.astype(float))})


def load_internal(args):
    cohort = pd.read_csv(args.cohort)
    cohort = cohort[cohort.status == "ok"]
    labels = {p: task_label(TASK, c) for p, c in zip(cohort.patient, cohort.histology)}
    sets = {"size": size_features(cohort)}
    for name in ("radiomics_tumour", "radiomics_box"):
        sets[name] = pd.read_csv(args.feature_dir / f"{name}.csv", index_col="patient")
    out = {}
    for name, X in sets.items():
        keep = [p for p in X.index if labels.get(p) is not None]
        X = X.loc[keep].apply(pd.to_numeric, errors="coerce")
        X = X.loc[:, X.notna().any()]
        out[name] = (X, pd.Series([labels[p] for p in keep], index=keep))
    return out


def fit_final(X, y, seed=0):
    pipe, grid = build_model("logreg", seed=seed)
    search = GridSearchCV(pipe, grid, scoring="roc_auc", n_jobs=-1, refit=True,
                          cv=StratifiedKFold(3, shuffle=True, random_state=seed))
    search.fit(X, y)
    return search


def calibration(y, p):
    """Calibration intercept (in the large) and slope on the logit scale."""
    from sklearn.linear_model import LogisticRegression
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    slope = LogisticRegression(C=1e6, max_iter=1000).fit(lp, y).coef_[0, 0]
    # intercept with slope fixed at 1: mean observed minus mean predicted on the logit scale (approx.)
    from scipy.optimize import brentq
    f = lambda a: np.mean(1 / (1 + np.exp(-(lp[:, 0] + a)))) - np.mean(y)
    return float(brentq(f, -10, 10)), float(slope)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--external", required=True, type=Path)
    ap.add_argument("--clinical", required=True, type=Path)
    ap.add_argument("--cohort", default=Path("data/cohort/cohort.csv"), type=Path)
    ap.add_argument("--feature_dir", default=Path("data/features"), type=Path)
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    internal = load_internal(args)
    ext_cohort = pd.read_csv(args.external / "cohort.csv")
    ext_cohort = ext_cohort[ext_cohort.status == "ok"].drop_duplicates("patient")
    codes = read_clinical(args.clinical)
    ext_cohort["histology"] = ext_cohort.patient.map(codes).fillna("missing")
    print("external histology among built patients:", ext_cohort.histology.value_counts().to_dict())
    ext_cohort = ext_cohort[ext_cohort.histology.isin(["A", "G"])]
    y_ext = pd.Series([task_label(TASK, c) for c in ext_cohort.histology], index=ext_cohort.patient)

    fdir = args.external / "features"
    ext_sets = {"size": size_features(ext_cohort)}
    for name in ("radiomics_tumour", "radiomics_box", "radiomics_gtv"):
        if (fdir / f"{name}.csv").exists():
            ext_sets[name] = pd.read_csv(fdir / f"{name}.csv", index_col="patient")

    runs = [("size", "size"), ("radiomics_tumour", "radiomics_tumour"),
            ("radiomics_box", "radiomics_box"), ("radiomics_gtv", "radiomics_tumour")]
    preds, results = {}, {}
    for ext_name, model_name in runs:
        if ext_name not in ext_sets:
            print(f"{ext_name}: no external features, skipped")
            continue
        X_in, y_in = internal[model_name]
        search = fit_final(X_in, y_in)
        Xe = ext_sets[ext_name].reindex(index=y_ext.index)
        Xe = Xe.apply(pd.to_numeric, errors="coerce").reindex(columns=X_in.columns)
        ok = Xe.notna().any(axis=1)
        p = search.predict_proba(Xe[ok])
        pats = Xe.index[ok].tolist()
        y = y_ext.loc[pats].to_numpy()
        m = summarize(y, p, NAMES, n_boot=args.n_boot)
        m["calibration_intercept"], m["calibration_slope"] = calibration(y, p[:, 1])
        m.update(internal_inner_auc=float(search.best_score_),
                 chosen_params={k: str(v) for k, v in search.best_params_.items()})
        results[ext_name] = m
        preds[ext_name] = pd.Series(p[:, 1], index=pats)
        a = m["auc_ci"]
        print(f"{ext_name:<18} n={len(y)} AUC {a['estimate']:.3f} [{a['ci_low']:.3f}-{a['ci_high']:.3f}] "
              f"bal.acc {m['balanced_accuracy']:.3f} cal. int {m['calibration_intercept']:+.2f} "
              f"slope {m['calibration_slope']:.2f}")

    out = args.external / "validation"
    out.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame(preds)
    pred_df.insert(0, "label", y_ext.reindex(pred_df.index))
    pred_df.index.name = "patient"
    pred_df.to_csv(out / "predictions.csv")

    n_a, n_g = int((y_ext == 0).sum()), int((y_ext == 1).sum())
    vol = ext_cohort.set_index("patient").tumour_volume_ml.astype(float)
    lines = [f"# External validation: {args.external.name} (ADC vs SCC)", "",
             f"Patients: {n_a} adenocarcinoma, {n_g} squamous cell. "
             f"Median tumour volume A {vol[y_ext == 0].median():.1f} mL, G {vol[y_ext == 1].median():.1f} mL.",
             "Models fitted once on all internal Lung-PET-CT-Dx A/G patients; applied unchanged.", "",
             "| Features | Patients | AUC (95% CI) | Balanced acc. | Brier | Cal. intercept | Cal. slope |",
             "|---|---|---|---|---|---|---|"]
    for n, m in results.items():
        a = m["auc_ci"]
        lines.append(f"| {n} | {m['n_patients']} | {a['estimate']:.3f} ({a['ci_low']:.3f}-{a['ci_high']:.3f}) | "
                     f"{m['balanced_accuracy']:.3f} | {m['brier']:.3f} | {m['calibration_intercept']:+.2f} | "
                     f"{m['calibration_slope']:.2f} |")
    if "size" in preds:
        lines += ["", "Paired bootstrap: AUC(run) - AUC(size)", "", "| Run | Difference (95% CI) | p |", "|---|---|---|"]
        for n in preds:
            if n == "size":
                continue
            common = preds[n].index.intersection(preds["size"].index)
            y = y_ext.loc[common].to_numpy()
            two = lambda s: np.c_[1 - s.loc[common].to_numpy(), s.loc[common].to_numpy()]
            d = paired_bootstrap_difference(y, two(preds[n]), two(preds["size"]), n_boot=args.n_boot)
            lines.append(f"| {n} | {d['difference']:+.3f} ({d['ci_low']:+.3f} to {d['ci_high']:+.3f}) | "
                         f"{d['p_value']:.3f} |")
    (out / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=str))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
