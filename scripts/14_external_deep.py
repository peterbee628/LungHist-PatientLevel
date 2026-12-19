#!/usr/bin/env python3
"""
Step 14 - external validation of the 2.5D MIL deep model (ADC vs SCC).

    # context cubes for the external patients (re-downloads their CT; crops are unchanged)
    python scripts/08_external_cohort.py --collection "NSCLC Radiogenomics" \
        --out data/external/nsclc_radiogenomics/context_build \
        --patients_file data/external/nsclc_radiogenomics/deep_patients.txt --context_mm 128
    python scripts/14_external_deep.py --external data/external/nsclc_radiomics data/external/nsclc_radiogenomics

The three-class MIL model is trained exactly as in step 6 (same defaults, 20 %
of the training patients held out for early stopping), but once on ALL
internal Lung-PET-CT-Dx patients, with one model per seed (default 5 seeds,
like the 5 CV repeats). The seed-averaged three-class probabilities are turned
into P(SCC) = P(G) / (P(A) + P(G)) and applied unchanged to each external
cohort (no refitting, no recalibration). Compared, on the same patients, with
the size and radiomics_tumour models of step 9.

Writes <external>/validation_deep/: metrics.md, metrics.json, predictions.csv.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lunghist.deep import derive_task_probs, load_cubes, train_fold  # noqa: E402
from lunghist.labels import task_label  # noqa: E402
from lunghist.metrics import auc, paired_bootstrap_difference, summarize  # noqa: E402

ext_val = __import__("09_external_validate")
NAMES = ["adenocarcinoma", "squamous_cell"]


def external_cohort(ext_dir: Path):
    """A/G patients of an external cohort with their context-cube paths and labels."""
    built = pd.read_csv(ext_dir / "context_build" / "cohort.csv")
    built = built[built.status == "ok"].drop_duplicates("patient").set_index("patient")
    codes = ext_val.read_clinical(ext_dir / "clinical.csv")
    keep = [p for p in built.index if codes.get(p) in ("A", "G")]
    y = pd.Series([task_label("adc_vs_scc", codes[p]) for p in keep], index=keep)
    return {p: built.loc[p, "crop_path"] for p in keep}, y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--external", nargs="+", required=True, type=Path)
    ap.add_argument("--cohort", default=Path("data/cohort/cohort.csv"), type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cohort = pd.read_csv(args.cohort)
    cohort = cohort[cohort.status == "ok"]
    y3 = {p: task_label("three_class", c) for p, c in zip(cohort.patient, cohort.histology)}
    train = sorted(p for p, v in y3.items() if v is not None)
    paths = {p: path for p, path in zip(cohort.patient, cohort.crop_path) if p in train}

    ext = {}
    for d in args.external:
        ext_paths, y = external_cohort(d)
        assert not set(ext_paths) & set(paths), "external IDs collide with internal IDs"
        ext[d] = y
        paths.update(ext_paths)
        print(f"{d.name}: {int((y == 0).sum())} ADC, {int((y == 1).sum())} SCC with a context cube", flush=True)
    cubes = load_cubes(paths)
    test = [p for y in ext.values() for p in y.index]

    per_seed = []
    for s in args.seeds:
        print(f"seed {s}: train {len(train)} internal patients, predict {len(test)} external", flush=True)
        res = train_fold("mil2d", cubes, train, np.array([y3[p] for p in train]), test,
                         n_classes=3, seed=100_000 + s, device=args.device,
                         log=lambda m: print(m, flush=True))
        print(f"  -> best epoch {res['best_epoch']} (val AUC {res['best_val_auc']:.3f})", flush=True)
        per_seed.append(pd.DataFrame(res["probs"], index=test, columns=["p_A", "p_G", "p_B"]))
    p3 = sum(per_seed) / len(per_seed)

    for d, y in ext.items():
        pats = list(y.index)
        _, probs = derive_task_probs("adc_vs_scc", p3.loc[pats].to_numpy(), ["A"] * len(pats))
        p_scc = probs[:, 1]
        yy = y.to_numpy()
        m = summarize(yy, probs, NAMES, n_boot=args.n_boot)
        m["calibration_intercept"], m["calibration_slope"] = ext_val.calibration(yy, p_scc)
        seed_aucs = []
        for df in per_seed:
            _, pr = derive_task_probs("adc_vs_scc", df.loc[pats].to_numpy(), ["A"] * len(pats))
            seed_aucs.append(float(auc(yy, pr)))
        m["auc_per_seed"] = seed_aucs
        m.update(model="deep_mil2d", seeds=args.seeds, trained_on="all internal Lung-PET-CT-Dx patients (A/G/B)")

        pred = pd.DataFrame({"label": yy, "deep_mil2d": p_scc}, index=pats)
        pred.index.name = "patient"
        ref = pd.read_csv(d / "validation" / "predictions.csv", index_col="patient")
        a = m["auc_ci"]
        lines = [f"# External validation of the 2.5D MIL model: {d.name} (ADC vs SCC)", "",
                 f"Patients: {int((yy == 0).sum())} adenocarcinoma, {int((yy == 1).sum())} squamous cell. "
                 f"Model trained on all internal patients ({len(args.seeds)} seeds, probabilities averaged); "
                 "applied unchanged.", "",
                 "| Model | Patients | AUC (95% CI) | Balanced acc. | Brier | Cal. intercept | Cal. slope |",
                 "|---|---|---|---|---|---|---|",
                 f"| deep_mil2d | {m['n_patients']} | {a['estimate']:.3f} ({a['ci_low']:.3f}-{a['ci_high']:.3f}) | "
                 f"{m['balanced_accuracy']:.3f} | {m['brier']:.3f} | {m['calibration_intercept']:+.2f} | "
                 f"{m['calibration_slope']:.2f} |", "",
                 "AUC per seed: " + ", ".join(f"{v:.3f}" for v in seed_aucs), "",
                 "Paired bootstrap: AUC(deep_mil2d) - AUC(reference), same patients", "",
                 "| Reference | Patients | Difference (95% CI) | p |", "|---|---|---|---|"]
        m["paired_vs"] = {}
        for r in ("size", "radiomics_tumour"):
            if r not in ref:
                continue
            common = [p for p in pats if p in ref.index and pd.notna(ref.loc[p, r])]
            yc = y.loc[common].to_numpy()
            two = lambda v: np.c_[1 - v, v]
            dd = paired_bootstrap_difference(yc, two(pred.loc[common, "deep_mil2d"].to_numpy()),
                                             two(ref.loc[common, r].to_numpy()), n_boot=args.n_boot)
            m["paired_vs"][r] = {**dd, "n": len(common)}
            lines.append(f"| {r} | {len(common)} | {dd['difference']:+.3f} ({dd['ci_low']:+.3f} to "
                         f"{dd['ci_high']:+.3f}) | {dd['p_value']:.3f} |")
        out = d / "validation_deep"
        out.mkdir(parents=True, exist_ok=True)
        pred.to_csv(out / "predictions.csv")
        (out / "metrics.json").write_text(json.dumps(m, indent=2, default=str), newline="\n")
        (out / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
