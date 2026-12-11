#!/usr/bin/env python3
"""
Step 2 - radiomics and acquisition-metadata features (one row per patient).

    python scripts/02_extract_features.py --cohort data/cohort/cohort.csv --out_dir data/features

Outputs:
    radiomics_tumour.csv   PyRadiomics features of the box-constrained tumour mask
    radiomics_box.csv      same on the raw annotation box (sensitivity analysis)
    metadata.csv           acquisition parameters (for the shortcut check)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lunghist.features import make_extractor, metadata_features, radiomics_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", default=Path("data/cohort/cohort.csv"), type=Path)
    ap.add_argument("--out_dir", default=Path("data/features"), type=Path)
    ap.add_argument("--masks", nargs="+", default=["tumour", "box"], choices=["tumour", "box", "gtv"])
    ap.add_argument("--log_sigmas", nargs="*", type=float, default=[],
                    help="add Laplacian-of-Gaussian filtered features, e.g. 1 2 3")
    ap.add_argument("--wavelet", action="store_true", help="add wavelet features")
    args = ap.parse_args()

    cohort = pd.read_csv(args.cohort)
    cohort = cohort[cohort.status == "ok"]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    metadata_features(cohort).to_csv(args.out_dir / "metadata.csv")
    print(f"metadata features: {args.out_dir / 'metadata.csv'}")

    extractor = make_extractor(args.log_sigmas or None, args.wavelet)
    for mask_name in args.masks:
        rows = {}
        for i, r in enumerate(cohort.itertuples(), 1):
            d = np.load(r.crop_path)
            try:
                rows[r.patient] = radiomics_features(d["hu"], d[mask_name], d["spacing"], extractor)
            except Exception as exc:
                print(f"  {r.patient}: radiomics failed ({exc}); row left empty")
                rows[r.patient] = {}
            if i % 25 == 0:
                print(f"  [{mask_name}] {i}/{len(cohort)}")
        df = pd.DataFrame.from_dict(rows, orient="index")
        df.index.name = "patient"
        path = args.out_dir / f"radiomics_{mask_name}.csv"
        df.to_csv(path)
        print(f"radiomics ({mask_name} mask): {df.shape[1]} features x {df.shape[0]} patients -> {path}")


if __name__ == "__main__":
    main()
