#!/usr/bin/env python3
"""
Step 3 - fixed patient-level cross-validation folds shared by every model.

    python scripts/03_make_splits.py --cohort data/cohort/cohort.csv --out data/splits.json

Folds are stratified by histology code over the whole cohort; each task later
drops the patients it does not use. Keep splits.json under version control
and report it with the paper.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lunghist.cv import check_splits, make_splits, save_splits  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", default=Path("data/cohort/cohort.csv"), type=Path)
    ap.add_argument("--out", default=Path("data/splits.json"), type=Path)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--n_repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cohort = pd.read_csv(args.cohort)
    cohort = cohort[cohort.status == "ok"].sort_values("patient")
    splits = make_splits(cohort.patient.tolist(), cohort.histology.tolist(),
                         args.n_folds, args.n_repeats, args.seed)
    check_splits(splits, cohort.patient.tolist())
    save_splits(splits, args.out)

    codes = dict(zip(cohort.patient, cohort.histology))
    print(f"{len(cohort)} patients, {args.n_folds} folds x {args.n_repeats} repeats -> {args.out}")
    print("Patients per test fold (repeat 0):")
    for f, fold in enumerate(splits["repeats"][0]):
        counts = pd.Series([codes[p] for p in fold]).value_counts().sort_index()
        print(f"  fold {f}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
