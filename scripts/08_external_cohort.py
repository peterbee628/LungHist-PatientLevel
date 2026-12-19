#!/usr/bin/env python3
"""
Step 8 - build an external validation cohort straight from the TCIA API.

    python scripts/08_external_cohort.py --collection NSCLC-Radiomics --out data/external/nsclc_radiomics
    python scripts/08_external_cohort.py --collection "NSCLC Radiogenomics" --out data/external/nsclc_radiogenomics

For each patient that has a tumour segmentation (RTSTRUCT 'GTV-1', or DICOM
SEG), this downloads the segmentation and the CT series it references into a
temporary folder, turns the contour into one box per axial slice (as the
Lung-PET-CT-Dx readers drew them), runs the same crop / threshold-mask step as
step 01 and saves <out>/crops/<patient>.npz (with the expert contour as
'gtv'; with --context_mm 128 also the deep models' context cube). The raw DICOM is then deleted, so only a few GB of disk is needed.

Writes <out>/cohort.csv (one row per patient, appended as it goes; rerunning
skips patients already done). Histology is NOT in the images: join it later
from the collection's clinical file (step 9).
"""

import argparse
import csv
import shutil
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import numpy as np
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lunghist.cohort import crop_and_save  # noqa: E402
from lunghist.dicom_io import index_dicoms, load_series, split_acquisitions  # noqa: E402
from lunghist.external import (pick_roi, rtstruct_mask, rtstruct_referenced_series,  # noqa: E402
                               rtstruct_roi_names, seg_mask, seg_referenced_series,
                               slice_boxes_from_mask)
from lunghist.segmentation import box_mask_from_slices  # noqa: E402

dl = __import__("00_download_tcia")   # reuse API helpers (standard library only)

COLUMNS = ["patient", "status", "seg_modality", "roi_name", "series_uid", "n_acquisitions",
           "n_gtv_slices", "n_contours_outside", "n_slices_series", "slice_spacing_mm",
           "pixel_spacing_mm", "mask_method", "box_volume_ml", "tumour_volume_ml", "gtv_volume_ml",
           "crop_shape", "crop_path", "study_date", "manufacturer", "model_name",
           "slice_thickness", "kvp", "kernel", "error"]


def process_patient(patient, series, work, out, args):
    row = {"patient": patient}
    tmp = work / patient
    try:
        segs = [s for s in series if s["Modality"] == "RTSTRUCT"] or [s for s in series if s["Modality"] == "SEG"]
        if not segs:
            return {**row, "status": "no_segmentation"}
        seg_s = segs[0]
        row["seg_modality"] = seg_s["Modality"]
        res = dl.download_series(tmp, seg_s)
        if res["status"] not in ("ok", "exists"):
            return {**row, "status": f"seg_download_{res['status'][:60]}"}
        seg_file = next(dl.series_dir(tmp, seg_s).glob("*.dcm"))
        seg_ds = pydicom.dcmread(str(seg_file))

        if seg_s["Modality"] == "RTSTRUCT":
            names = rtstruct_roi_names(seg_ds)
            roi = pick_roi(names)
            if roi is None:
                return {**row, "status": "no_gtv_roi", "error": ";".join(names.values())[:200]}
            row["roi_name"] = names[roi]
            ref = rtstruct_referenced_series(seg_ds)
        else:
            ref = seg_referenced_series(seg_ds)
        cts = [s for s in series if s["Modality"] == "CT"]
        ct = next((s for s in cts if s["SeriesInstanceUID"] == ref), None)
        if ct is None and len(cts) == 1:
            ct = cts[0]
        if ct is None:
            return {**row, "status": "referenced_ct_not_found"}
        row["series_uid"] = ct["SeriesInstanceUID"]
        res = dl.download_series(tmp, ct)
        if res["status"] not in ("ok", "exists"):
            return {**row, "status": f"ct_download_{res['status'][:60]}"}

        recs = index_dicoms(dl.series_dir(tmp, ct))
        acqs = split_acquisitions(recs)
        row["n_acquisitions"] = len(acqs)
        best = max(acqs, key=len)
        vol = load_series(best)
        first = min(best, key=lambda r: float(r["ImagePositionPatient"][2]))
        if seg_s["Modality"] == "RTSTRUCT":
            gtv, missed = rtstruct_mask(seg_ds, roi, vol, first)
        else:
            gtv, missed = seg_mask(seg_ds, vol, first)
        row["n_contours_outside"] = missed
        boxes = slice_boxes_from_mask(gtv)
        row["n_gtv_slices"] = len(boxes)
        if not boxes:
            return {**row, "status": "empty_gtv"}
        box = box_mask_from_slices(vol.hu.shape, boxes)
        row.update(crop_and_save(patient, vol, box, out / "crops", args.margin_mm, args.iso_spacing,
                                 args.threshold_hu, context_mm=args.context_mm, extra_masks={"gtv": gtv}))
        return row
    except Exception as exc:  # keep going; the row records the failure
        return {**row, "status": "error", "error": f"{type(exc).__name__}: {exc}"[:300],
                "_tb": traceback.format_exc()}
    finally:
        if not args.keep_dicom:
            shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collection", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--work", type=Path, default=None, help="temporary DICOM folder (default <out>/_tmp)")
    ap.add_argument("--patients", nargs="*", default=None, help="only these patients")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--keep_dicom", action="store_true")
    ap.add_argument("--margin_mm", type=float, default=10.0)
    ap.add_argument("--iso_spacing", type=float, default=1.0)
    ap.add_argument("--threshold_hu", type=float, default=-500.0)
    ap.add_argument("--context_mm", type=float, default=0.0,
                    help="also save the fixed-size context cube used by the deep models (e.g. 128)")
    ap.add_argument("--patients_file", type=Path, default=None, help="text file, one patient ID per line")
    args = ap.parse_args()

    work = args.work or args.out / "_tmp"
    args.out.mkdir(parents=True, exist_ok=True)
    series = dl.get_json(f"{dl.API}/getSeries?Collection={args.collection.replace(' ', '%20')}")
    by_patient = {}
    for s in series:
        by_patient.setdefault(s["PatientID"], []).append(s)
    patients = sorted(p for p, ss in by_patient.items() if any(s["Modality"] in ("RTSTRUCT", "SEG") for s in ss))
    if args.patients_file:
        args.patients = (args.patients or []) + args.patients_file.read_text().split()
    if args.patients:
        patients = [p for p in patients if p in set(args.patients)]

    cohort_path = args.out / "cohort.csv"
    done = set()
    if cohort_path.exists():
        with open(cohort_path, newline="") as fh:
            done = {r["patient"] for r in csv.DictReader(fh) if r["status"] == "ok"}
        # keep only ok rows, failed ones are retried
        with open(cohort_path, newline="") as fh:
            keep = [r for r in csv.DictReader(fh) if r["status"] == "ok"]
        with open(cohort_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, COLUMNS, extrasaction="ignore")
            w.writeheader()
            w.writerows(keep)
    todo = [p for p in patients if p not in done][: args.limit]
    print(f"{args.collection}: {len(patients)} patients with a segmentation, {len(done)} done, "
          f"{len(todo)} to process", flush=True)

    new = not cohort_path.exists()
    lock, start, n_ok = Lock(), time.time(), 0
    with open(cohort_path, "a", newline="") as fh, ThreadPoolExecutor(args.workers) as pool:
        w = csv.DictWriter(fh, COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        futs = {pool.submit(process_patient, p, by_patient[p], work, args.out, args): p for p in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            with lock:
                w.writerow(row)
                fh.flush()
            n_ok += row.get("status") == "ok"
            msg = row.get("status") if row.get("status") != "ok" else \
                f"ok GTV {row.get('gtv_volume_ml')} mL, tumour {row.get('tumour_volume_ml')} mL"
            print(f"[{i}/{len(todo)}] {row['patient']}: {msg} ({(time.time() - start) / 60:.0f} min)", flush=True)
            if row.get("_tb"):
                print(row["_tb"], flush=True)
    print(f"Done: {n_ok}/{len(todo)} ok -> {cohort_path}")


if __name__ == "__main__":
    main()
