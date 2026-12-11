#!/usr/bin/env python3
"""
Step 6 - patient-level deep models on the same outer folds as stage 1.

    python scripts/06_train_deep.py --model mil2d  --repeats 0
    python scripts/06_train_deep.py --model ctfm3d --repeats 0 1 2 3 4

One three-class model (A / G / B) is trained per outer fold; the binary tasks
are derived from its probabilities (SCLC: P(B); ADC vs SCC: P(G) / (P(A) + P(G))).
Writes, for each task, results/<task>/deep_<model>/ with the same files as
step 4 (metrics.json, oof_predictions.csv) plus training_log.csv.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lunghist.cv import check_splits, load_splits  # noqa: E402
from lunghist.deep import derive_task_probs, load_cubes, train_fold  # noqa: E402
from lunghist.labels import TASKS, class_names, task_label  # noqa: E402
from lunghist.metrics import auc, summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["mil2d", "ctfm3d"])
    ap.add_argument("--cohort", default=Path("data/cohort/cohort.csv"), type=Path)
    ap.add_argument("--splits", default=Path("data/splits.json"), type=Path)
    ap.add_argument("--repeats", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out_dir", default=Path("results"), type=Path)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cohort = pd.read_csv(args.cohort)
    cohort = cohort[cohort.status == "ok"]
    splits = load_splits(args.splits)
    check_splits(splits, cohort.patient.tolist())
    code = dict(zip(cohort.patient, cohort.histology))
    y3 = {p: task_label("three_class", c) for p, c in code.items()}
    usable = sorted(p for p, v in y3.items() if v is not None)
    cubes = load_cubes({p: path for p, path in zip(cohort.patient, cohort.crop_path) if p in usable})
    overrides = {"epochs": args.epochs} if args.epochs else {}
    run_name = f"deep_{args.model}"
    log_rows = []

    probs_per_repeat = []
    for r in args.repeats:
        oof = {}
        for f, test in enumerate(splits["repeats"][r]):
            test = [p for p in test if p in y3 and y3[p] is not None]
            train = [p for p in usable if p not in set(test)]
            print(f"repeat {r} fold {f}: train {len(train)} test {len(test)}", flush=True)
            res = train_fold(args.model, cubes, train, np.array([y3[p] for p in train]), test,
                             n_classes=3, seed=1000 * r + f, device=args.device,
                             log=lambda s: print(s, flush=True), **overrides)
            for p, pr in zip(test, res["probs"]):
                oof[p] = pr
            for h in res["history"]:
                log_rows.append({"repeat": r, "fold": f, **h, "best_epoch": res["best_epoch"]})
            fold_auc = auc(np.array([y3[p] for p in test]), res["probs"])
            print(f"  -> best epoch {res['best_epoch']} (val AUC {res['best_val_auc']:.3f}), "
                  f"test three-class AUC {fold_auc:.3f}", flush=True)
        probs_per_repeat.append(np.stack([oof[p] for p in usable]))

    p3_mean = np.mean(probs_per_repeat, axis=0)
    codes = [code[p] for p in usable]
    for task in TASKS:
        keep, probs = derive_task_probs(task, p3_mean, codes)
        pats = [p for p, k in zip(usable, keep) if k]
        y = np.array([task_label(task, code[p]) for p in pats])
        names = class_names(task)
        metrics = summarize(y, probs, names, n_boot=args.n_boot)
        per_rep = [auc(y, derive_task_probs(task, pr, codes)[1]) for pr in probs_per_repeat]
        metrics["auc_per_repeat"] = {"mean": float(np.mean(per_rep)),
                                     "sd": float(np.std(per_rep, ddof=1)) if len(per_rep) > 1 else 0.0,
                                     "values": per_rep}
        metrics.update(task=task, features="ct_cube", model=run_name, repeats=args.repeats,
                       derived_from="three_class model")
        out = args.out_dir / task / run_name
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        df = pd.DataFrame(probs, index=pats, columns=[f"p_{n}" for n in names])
        df.insert(0, "label", y)
        df.index.name = "patient"
        df.to_csv(out / "oof_predictions.csv")
        pd.DataFrame(log_rows).to_csv(out / "training_log.csv", index=False)
        ci = metrics["auc_ci"]
        print(f"{task:<14} {run_name}: AUC {ci['estimate']:.3f} [{ci['ci_low']:.3f}-{ci['ci_high']:.3f}] "
              f"bal.acc {metrics['balanced_accuracy']:.3f}")


if __name__ == "__main__":
    main()
