#!/usr/bin/env python3
"""
Step 4 - patient-level nested cross-validation of the baseline models.

    python scripts/04_run_baselines.py --task three_class
    python scripts/04_run_baselines.py --task adc_vs_scc --features radiomics_tumour metadata

For each feature set x model it writes to results/<task>/<features>__<model>/:
    metrics.json            AUC / balanced accuracy with 95% bootstrap CIs,
                            per-class sensitivity & specificity, confusion
                            matrix, Brier score, per-repeat AUC spread
    oof_predictions.csv     out-of-fold probabilities per patient (mean over repeats)
    chosen_params.csv       hyper-parameters selected in each outer fold
and results/<task>/summary.md comparing all runs (paired bootstrap vs the
first run listed).

The 'metadata' feature set is the shortcut check: acquisition parameters
should NOT predict histology. If its AUC CI excludes 0.5, the cohort is
confounded and image-based results must be interpreted with care.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lunghist.cv import check_splits, load_splits, run_nested_cv  # noqa: E402
from lunghist.labels import TASKS, class_names, task_label  # noqa: E402
from lunghist.metrics import auc, paired_bootstrap_difference, summarize  # noqa: E402


def load_task_data(feature_dir: Path, feature_set: str, cohort: pd.DataFrame, task: str):
    X = pd.read_csv(feature_dir / f"{feature_set}.csv", index_col="patient")
    labels = {p: task_label(task, c) for p, c in zip(cohort.patient, cohort.histology)}
    keep = [p for p in X.index if labels.get(p) is not None]
    X = X.loc[keep].apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().any()]
    y = pd.Series([labels[p] for p in keep], index=keep, name="label")
    return X, y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--cohort", default=Path("data/cohort/cohort.csv"), type=Path)
    ap.add_argument("--feature_dir", default=Path("data/features"), type=Path)
    ap.add_argument("--splits", default=Path("data/splits.json"), type=Path)
    ap.add_argument("--features", nargs="+", default=["radiomics_tumour", "metadata"])
    ap.add_argument("--models", nargs="+", default=["logreg", "random_forest"],
                    choices=["logreg", "random_forest", "gradient_boosting"])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out_dir", default=Path("results"), type=Path)
    args = ap.parse_args()

    cohort = pd.read_csv(args.cohort)
    cohort = cohort[cohort.status == "ok"]
    splits = load_splits(args.splits)
    check_splits(splits, cohort.patient.tolist())
    names = class_names(args.task)
    task_dir = args.out_dir / args.task
    print(f"Task {args.task}: {TASKS[args.task]['description']}")

    runs = {}
    for feature_set in args.features:
        X, y = load_task_data(args.feature_dir, feature_set, cohort, args.task)
        print(f"\n{feature_set}: {X.shape[1]} features, {len(y)} patients, "
              f"class counts {np.bincount(y).tolist()}")
        for model in args.models:
            res = run_nested_cv(X, y, splits, model, n_classes=len(names))
            yv = y.loc[res["patients"]].to_numpy()
            metrics = summarize(yv, res["probs_mean"], names, n_boot=args.n_boot)
            per_repeat = [auc(yv, p) for p in res["probs_per_repeat"]]
            metrics["auc_per_repeat"] = {"mean": float(np.mean(per_repeat)),
                                         "sd": float(np.std(per_repeat, ddof=1)) if len(per_repeat) > 1 else 0.0,
                                         "values": per_repeat}
            metrics.update(task=args.task, features=feature_set, model=model,
                           n_features_input=int(X.shape[1]))

            run_name = f"{feature_set}__{model}"
            run_dir = task_dir / run_name
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
            oof = pd.DataFrame(res["probs_mean"], index=res["patients"],
                               columns=[f"p_{n}" for n in names])
            oof.insert(0, "label", yv)
            oof.index.name = "patient"
            oof.to_csv(run_dir / "oof_predictions.csv")
            pd.DataFrame(res["chosen_params"]).to_csv(run_dir / "chosen_params.csv", index=False)
            runs[run_name] = (yv, res["probs_mean"], res["patients"], metrics)

            ci = metrics["auc_ci"]
            print(f"  {model:<18} AUC {ci['estimate']:.3f} [{ci['ci_low']:.3f}-{ci['ci_high']:.3f}]  "
                  f"bal.acc {metrics['balanced_accuracy']:.3f}")

    # ---- summary table + paired comparisons on the shared patients
    lines = [f"# {args.task}: {TASKS[args.task]['description']}", "",
             "Patient-level nested CV "
             f"({splits['n_folds']} folds x {splits['n_repeats']} repeats); "
             "95% CIs by stratified patient bootstrap.", "",
             "| Features | Model | Patients | AUC (95% CI) | Balanced acc. (95% CI) | Brier |",
             "|---|---|---|---|---|---|"]
    for name, (_, _, _, m) in runs.items():
        a, b = m["auc_ci"], m["balanced_accuracy_ci"]
        lines.append(f"| {m['features']} | {m['model']} | {m['n_patients']} | "
                     f"{a['estimate']:.3f} ({a['ci_low']:.3f}-{a['ci_high']:.3f}) | "
                     f"{b['estimate']:.3f} ({b['ci_low']:.3f}-{b['ci_high']:.3f}) | {m['brier']:.3f} |")

    names_list = list(runs)
    if len(names_list) > 1:
        ref = names_list[0]
        y_ref, p_ref, pats_ref, _ = runs[ref]
        lines += ["", f"Paired bootstrap AUC difference vs `{ref}` (same patients):", "",
                  f"| Run | AUC({ref}) - AUC(run) (95% CI) | p |", "|---|---|---|"]
        for other in names_list[1:]:
            y_o, p_o, pats_o, _ = runs[other]
            common = sorted(set(pats_ref) & set(pats_o))
            ia = [pats_ref.index(p) for p in common]
            ib = [pats_o.index(p) for p in common]
            d = paired_bootstrap_difference(y_ref[ia], p_ref[ia], p_o[ib], n_boot=args.n_boot)
            lines.append(f"| {other} | {d['difference']:+.3f} ({d['ci_low']:+.3f} to {d['ci_high']:+.3f}) | {d['p_value']:.3f} |")

    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSummary: {task_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
