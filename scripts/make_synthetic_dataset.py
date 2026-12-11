#!/usr/bin/env python3
"""
Write a SYNTHETIC dataset in the Lung-PET-CT-Dx layout to test the pipeline.

    python scripts/make_synthetic_dataset.py --out data/synthetic_raw

Then run steps 01-04 with --dicom_dir data/synthetic_raw/Lung-PET-CT-Dx and
--annotation_dir data/synthetic_raw/Annotation. Results on this data say
nothing about real performance.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lunghist.synthetic import DEFAULT_COUNTS, generate  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=Path("data/synthetic_raw"), type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    truth = generate(args.out, DEFAULT_COUNTS, seed=args.seed)
    print(f"{len(truth)} synthetic patients written to {args.out} ({DEFAULT_COUNTS})")


if __name__ == "__main__":
    main()
