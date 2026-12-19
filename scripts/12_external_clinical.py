#!/usr/bin/env python3
"""
Step 12 - external validation of the clinical comparators (ADC vs SCC).

    python scripts/12_external_clinical.py

Uses the variables each external clinical file provides:
    NSCLC-Radiomics      age, sex                 (no smoking history)
    NSCLC Radiogenomics  age, sex, smoking (ever) (current/former -> 1, nonsmoker -> 0)
For each cohort, logistic models on exactly those variables (clinical) and on
those variables + log tumour/box volume (clinical_size) are fitted once on all
internal ADC/SCC patients (same pipeline and inner CV as step 9) and applied
unchanged. Also reports within-cohort nested CV of the same feature sets.
Writes data/external/<cohort>/validation/clinical_metrics.md and
clinical_predictions.csv (transferred P(SCC) per patient).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from lunghist.cv import make_splits, run_nested_cv  # noqa: E402
from lunghist.labels import task_label  # noqa: E402
from lunghist.metrics import paired_bootstrap_difference, summarize  # noqa: E402

ext = __import__("09_external_validate")

COHORTS = {
    "nsclc_radiomics": dict(pid="PatientID", age="age", sex="gender", smoke=None),
    "nsclc_radiogenomics": dict(pid="Case ID", age="Age at Histological Diagnosis", sex="Gender",
                                smoke="Smoking status"),
}


def external_clinical(folder, spec):
    cl = pd.read_csv(ROOT / "data" / "external" / folder / "clinical.csv")
    cl.columns = [c.strip() for c in cl.columns]
    cl = cl.drop_duplicates(spec["pid"]).set_index(cl[spec["pid"]].astype(str).str.strip())
    out = pd.DataFrame({"age": pd.to_numeric(cl[spec["age"]], errors="coerce"),
                        "male": cl[spec["sex"]].astype(str).str.strip().str.lower().map({"male": 1.0, "female": 0.0})})
    if spec["smoke"]:
        s = cl[spec["smoke"]].astype(str).str.strip().str.lower()
        out["smoker"] = s.map(lambda v: 0.0 if v.startswith("non") else (1.0 if v in ("current", "former") else np.nan))
    return out


def main():
    internal_clin = pd.read_csv(ROOT / "data" / "features" / "clinical.csv", index_col="patient")
    cohort = pd.read_csv(ROOT / "data" / "cohort" / "cohort.csv")
    cohort = cohort[cohort.status == "ok"]
    lab = {p: task_label(ext.TASK, c) for p, c in zip(cohort.patient, cohort.histology)}
    keep = [p for p in cohort.patient if lab.get(p) is not None]
    y_in = pd.Series([lab[p] for p in keep], index=keep)
    size_in = ext.size_features(cohort).loc[keep]

    for folder, spec in COHORTS.items():
        base = ROOT / "data" / "external" / folder
        ec = pd.read_csv(base / "cohort.csv")
        ec = ec[ec.status == "ok"].drop_duplicates("patient")
        ec["histology"] = ec.patient.map(ext.read_clinical(base / "clinical.csv"))
        ec = ec[ec.histology.isin(["A", "G"])]
        y_ext = pd.Series([task_label(ext.TASK, c) for c in ec.histology], index=ec.patient.to_numpy())
        clin_ext = external_clinical(folder, spec).reindex(y_ext.index)
        cols = list(clin_ext.columns)
        sets_ext = {"clinical": clin_ext, "clinical_size": clin_ext.join(ext.size_features(ec))}
        sets_in = {"clinical": internal_clin.loc[keep, cols],
                   "clinical_size": internal_clin.loc[keep, cols].join(size_in)}
        size_pred = pd.read_csv(base / "validation" / "predictions.csv", index_col="patient")["size"]

        lines = [f"# Clinical comparators: {folder} (ADC vs SCC)", "",
                 f"Variables available in this cohort: {', '.join(cols)}. Missing values imputed inside the pipeline.",
                 "", "| Features | Transferred AUC (95% CI) | Cal. slope | Δ vs size (95% CI), p | "
                     "Within-cohort nested CV AUC (95% CI) |", "|---|---|---|---|---|"]
        preds = pd.DataFrame({"label": y_ext})
        splits = make_splits(y_ext.index.tolist(), ec.histology.tolist(), n_folds=5, n_repeats=5, seed=42)
        for name in ("clinical", "clinical_size"):
            search = ext.fit_final(sets_in[name], y_in.loc[sets_in[name].index])
            p = search.predict_proba(sets_ext[name])
            m = summarize(y_ext.to_numpy(), p, ext.NAMES)
            preds[name] = p[:, 1]
            _, slope = ext.calibration(y_ext.to_numpy(), p[:, 1])
            common = y_ext.index.intersection(size_pred.index)
            pi = pd.Series(p[:, 1], index=y_ext.index).loc[common].to_numpy()
            ps = size_pred.loc[common].to_numpy()
            d = paired_bootstrap_difference(y_ext.loc[common].to_numpy(), np.c_[1 - pi, pi], np.c_[1 - ps, ps])
            res = run_nested_cv(sets_ext[name], y_ext, splits, "logreg", n_classes=2)
            mw = summarize(y_ext.loc[res["patients"]].to_numpy(), res["probs_mean"], ext.NAMES)
            a, w = m["auc_ci"], mw["auc_ci"]
            lines.append(f"| {name} | {a['estimate']:.3f} ({a['ci_low']:.3f}-{a['ci_high']:.3f}) | {slope:.2f} | "
                         f"{d['difference']:+.3f} ({d['ci_low']:+.3f} to {d['ci_high']:+.3f}), {d['p_value']:.3f} | "
                         f"{w['estimate']:.3f} ({w['ci_low']:.3f}-{w['ci_high']:.3f}) |")
        preds.rename_axis("patient").to_csv(base / "validation" / "clinical_predictions.csv", lineterminator="\n")
        (base / "validation" / "clinical_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines), "\n")


if __name__ == "__main__":
    main()
