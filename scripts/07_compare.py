#!/usr/bin/env python3
"""
Step 7 - compare every finished run of a task against the reference runs.

    python scripts/07_compare.py --task adc_vs_scc
    python scripts/07_compare.py --task adc_vs_scc --refs size__logreg radiomics_tumour__logreg

Reads results/<task>/*/oof_predictions.csv (steps 4 and 6) and writes
results/<task>/comparison.md: AUC with 95% CI per run, and the paired
patient-bootstrap AUC difference of each run against each reference, on the
patients both runs scored. The main question of the study is whether a model
beats `size__logreg` (tumour volume alone).
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lunghist.labels import TASKS  # noqa: E402
from lunghist.metrics import paired_bootstrap_difference  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--results", default=Path("results"), type=Path)
    ap.add_argument("--refs", nargs="+", default=["size__logreg", "radiomics_tumour__logreg"])
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    task_dir = args.results / args.task
    runs = {}
    for d in sorted(task_dir.iterdir()):
        if (d / "oof_predictions.csv").exists():
            runs[d.name] = (pd.read_csv(d / "oof_predictions.csv", index_col="patient"),
                            json.loads((d / "metrics.json").read_text()))

    lines = [f"# {args.task}: {TASKS[args.task]['description']}", "",
             "| Run | Patients | AUC (95% CI) | Balanced acc. | Repeats |", "|---|---|---|---|---|"]
    order = sorted(runs, key=lambda n: -runs[n][1]["auc_ci"]["estimate"])
    for n in order:
        m = runs[n][1]
        a = m["auc_ci"]
        reps = len(m.get("auc_per_repeat", {}).get("values", [])) or "-"
        lines.append(f"| {n} | {m['n_patients']} | {a['estimate']:.3f} ({a['ci_low']:.3f}-{a['ci_high']:.3f}) | "
                     f"{m['balanced_accuracy']:.3f} | {reps} |")

    for ref in args.refs:
        if ref not in runs:
            print(f"reference {ref} not found, skipped")
            continue
        ref_df = runs[ref][0]
        lines += ["", f"Paired bootstrap: AUC(run) - AUC({ref})", "",
                  "| Run | Difference (95% CI) | p |", "|---|---|---|"]
        for n in order:
            if n == ref:
                continue
            df = runs[n][0]
            common = ref_df.index.intersection(df.index)
            y = ref_df.loc[common, "label"].to_numpy()
            pcols = [c for c in df.columns if c.startswith("p_")]
            d = paired_bootstrap_difference(y, df.loc[common, pcols].to_numpy(),
                                            ref_df.loc[common, pcols].to_numpy(), n_boot=args.n_boot)
            lines.append(f"| {n} | {d['difference']:+.3f} ({d['ci_low']:+.3f} to {d['ci_high']:+.3f}) | "
                         f"{d['p_value']:.3f} |")

    (task_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
