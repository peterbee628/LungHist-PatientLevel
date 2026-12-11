#!/usr/bin/env python3
"""
Step 5 - frozen CT-FM embeddings of the 128 mm context cubes (linear probe input).

    python scripts/05_ctfm_features.py --cohort data/cohort/cohort.csv --out data/features/ctfm.csv
    python scripts/04_run_baselines.py --task adc_vs_scc --features ctfm size --models logreg

768 features per patient (global average of the last two CT-FM encoder
levels). They go through exactly the same nested CV as the radiomics
features, so the comparison isolates the representation.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lunghist.deep import ctfm_embeddings, load_cubes  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", default=Path("data/cohort/cohort.csv"), type=Path)
    ap.add_argument("--out", default=Path("data/features/ctfm.csv"), type=Path)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cohort = pd.read_csv(args.cohort)
    cohort = cohort[cohort.status == "ok"]
    cubes = load_cubes(dict(zip(cohort.patient, cohort.crop_path)))
    emb = ctfm_embeddings(cubes, device=args.device)
    df = pd.DataFrame.from_dict(emb, orient="index")
    df.columns = [f"ctfm_{i}" for i in range(df.shape[1])]
    df.index.name = "patient"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out)
    print(f"CT-FM embeddings: {df.shape[1]} features x {df.shape[0]} patients -> {args.out}")


if __name__ == "__main__":
    main()
