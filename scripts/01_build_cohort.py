#!/usr/bin/env python3
"""
Step 1 - build the patient-level cohort from the raw TCIA download.

    python scripts/01_build_cohort.py \
        --dicom_dir data/raw/Lung-PET-CT-Dx \
        --annotation_dir data/raw/Annotation \
        --out_dir data/cohort

Outputs (in --out_dir):
    cohort.csv          one row per annotated patient (status, labels, volumes,
                        acquisition metadata, path of the tumour crop)
    crops/<pid>.npz     isotropic HU crop + box mask + tumour mask
    dicom_index.json    cached DICOM header index (makes re-runs fast)
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lunghist.annotations import load_annotations  # noqa: E402
from lunghist.cohort import build_patient  # noqa: E402
from lunghist.dicom_io import index_dicoms  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dicom_dir", required=True, type=Path)
    ap.add_argument("--annotation_dir", required=True, type=Path)
    ap.add_argument("--out_dir", default=Path("data/cohort"), type=Path)
    ap.add_argument("--exclude", type=Path, default=None,
                    help="text file with one patient ID per line to exclude")
    ap.add_argument("--margin_mm", type=float, default=10.0)
    ap.add_argument("--iso_spacing", type=float, default=1.0)
    ap.add_argument("--threshold_hu", type=float, default=-500.0)
    ap.add_argument("--context_mm", type=float, default=0.0,
                    help="also save a fixed-size context cube (e.g. 128) for the deep models")
    args = ap.parse_args()

    annotations = load_annotations(args.annotation_dir)
    excluded = set()
    if args.exclude:
        excluded = {l.strip() for l in args.exclude.read_text().splitlines() if l.strip()}
    patients = sorted(p for p in annotations if p not in excluded)
    print(f"{len(annotations)} annotated patients, {len(excluded)} excluded -> {len(patients)}")

    records = index_dicoms(args.dicom_dir, set(patients), cache_file=args.out_dir / "dicom_index.json")
    index_by_sop = {r["SOPInstanceUID"]: r for r in records}
    by_series = defaultdict(list)
    for r in records:
        by_series[r["SeriesInstanceUID"]].append(r)
    print(f"indexed {len(records)} DICOM slices in {len(by_series)} series")

    rows = []
    for i, pid in enumerate(patients, 1):
        try:
            row = build_patient(pid, annotations[pid], index_by_sop, by_series,
                                args.out_dir / "crops", margin_mm=args.margin_mm,
                                iso_spacing=args.iso_spacing, threshold_hu=args.threshold_hu,
                                context_mm=args.context_mm)
        except Exception as exc:
            row = {"patient": pid, "histology": pid[0], "status": f"error: {exc}"}
        rows.append(row)
        print(f"[{i}/{len(patients)}] {pid}: {row['status']}")

    cohort = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(args.out_dir / "cohort.csv", index=False)

    ok = cohort[cohort.status == "ok"]
    print("\nPatients per histology (status ok):")
    print(ok.groupby("histology").size().to_string())
    bad = cohort[cohort.status != "ok"]
    if len(bad):
        print(f"\n{len(bad)} patients not usable:")
        print(bad[["patient", "status"]].to_string(index=False))
    if "label_consistent" in ok:
        inconsistent = ok.loc[ok.label_consistent.astype(str) != "True", "patient"]
        if len(inconsistent):
            print("\nWARNING: box labels disagree with the patient-ID histology for:",
                  ", ".join(inconsistent))
    print(f"\nWrote {args.out_dir / 'cohort.csv'}")


if __name__ == "__main__":
    main()
