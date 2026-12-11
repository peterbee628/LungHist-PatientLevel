#!/usr/bin/env python3
"""
Step 10 - ADC vs SCC cross-validated INSIDE an external cohort.

    python scripts/10_within_cohort_cv.py --external data/external/nsclc_radiomics \
        --clinical data/external/nsclc_radiomics/clinical.csv

Same feature sets, model (logistic regression) and nested CV as step 4, but
trained and tested on the external cohort's own patients (stratified 5 folds x
5 repeats, fixed seed). Compared with step 9 this separates two explanations
of a failed external validation:
    high within-cohort AUC -> the images carry histology signal, but the
                              internal model does not transfer;
    low within-cohort AUC  -> these CT images carry little histology signal.
Writes <external>/within_cv/metrics.md and oof_predictions.csv.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from lunghist.cv import make_splits, run_nested_cv  # noqa: E402
from lunghist.labels import task_label  # noqa: E402
from lunghist.metrics import auc, paired_bootstrap_difference, summarize  # noqa: E402

ext = __import__("09_external_validate")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--external", required=True, type=Path)
    ap.add_argument("--clinical", required=True, type=Path)
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    cohort = pd.read_csv(args.external / "cohort.csv")
    cohort = cohort[cohort.status == "ok"].drop_duplicates("patient")
    cohort["histology"] = cohort.patient.map(ext.read_clinical(args.clinical)).fillna("missing")
    cohort = cohort[cohort.histology.isin(["A", "G"])]
    y = pd.Series([task_label(ext.TASK, c) for c in cohort.histology], index=cohort.patient.to_numpy())
    splits = make_splits(y.index.tolist(), cohort.histology.tolist(), n_folds=5, n_repeats=5, seed=42)

    sets = {"size": ext.size_features(cohort)}
    for name in ("radiomics_tumour", "radiomics_box", "radiomics_gtv"):
        sets[name] = pd.read_csv(args.external / "features" / f"{name}.csv", index_col="patient")

    out = args.external / "within_cv"
    out.mkdir(parents=True, exist_ok=True)
    preds, rows = {}, []
    for name, X in sets.items():
        X = X.reindex(y.index).apply(pd.to_numeric, errors="coerce")
        X = X.loc[:, X.notna().any()]
        res = run_nested_cv(X, y, splits, "logreg", n_classes=2)
        yv = y.loc[res["patients"]].to_numpy()
        m = summarize(yv, res["probs_mean"], ext.NAMES, n_boot=args.n_boot)
        per_rep = [auc(yv, p) for p in res["probs_per_repeat"]]
        preds[name] = pd.Series(res["probs_mean"][:, 1], index=res["patients"])
        a = m["auc_ci"]
        rows.append(f"| {name} | {len(yv)} | {a['estimate']:.3f} ({a['ci_low']:.3f}-{a['ci_high']:.3f}) | "
                    f"{np.mean(per_rep):.3f} ± {np.std(per_rep, ddof=1):.3f} | {m['balanced_accuracy']:.3f} |")
        print(rows[-1], flush=True)

    n_a, n_g = int((y == 0).sum()), int((y == 1).sum())
    lines = [f"# Within-cohort nested CV: {args.external.name} (ADC vs SCC)", "",
             f"{n_a} adenocarcinoma, {n_g} squamous cell; logistic regression, "
             "stratified 5 folds x 5 repeats, inner 3-fold grid search (as step 4).", "",
             "| Features | Patients | AUC (95% CI) | AUC per repeat (mean ± SD) | Balanced acc. |",
             "|---|---|---|---|---|", *rows, "",
             "Paired bootstrap: AUC(run) - AUC(size)", "", "| Run | Difference (95% CI) | p |", "|---|---|---|"]
    yv = y.loc[preds["size"].index].to_numpy()
    two = lambda s: np.c_[1 - s.to_numpy(), s.to_numpy()]
    for name in preds:
        if name == "size":
            continue
        d = paired_bootstrap_difference(yv, two(preds[name].loc[preds["size"].index]), two(preds["size"]),
                                        n_boot=args.n_boot)
        lines.append(f"| {name} | {d['difference']:+.3f} ({d['ci_low']:+.3f} to {d['ci_high']:+.3f}) | "
                     f"{d['p_value']:.3f} |")
    df = pd.DataFrame(preds)
    df.insert(0, "label", y.loc[df.index])
    df.index.name = "patient"
    df.to_csv(out / "oof_predictions.csv")
    (out / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
