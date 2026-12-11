#!/usr/bin/env python3
"""
Step 0b - find which CT series contain the annotated slices.

    python scripts/00b_find_annotated_series.py --annotation_dir data/raw/Annotation \
        --out data/raw/needed_series.txt

Each annotation XML is named <SOPInstanceUID>.xml. For every CT series of a
patient that has annotations, the TCIA API lists the series' SOPInstanceUIDs;
series that hold at least one annotated SOP are written to --out (one
SeriesInstanceUID per line, for 00_download_tcia.py --series_list), and the
full mapping to <out>.csv. Standard library only.
"""

import argparse
import csv
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
COLLECTION = "Lung-PET-CT-Dx"


def get_json(url: str, retries: int = 5):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotation_dir", default=Path("data/raw/Annotation"), type=Path)
    ap.add_argument("--out", default=Path("data/raw/needed_series.txt"), type=Path)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    annotated = {d.name: {f.stem for f in d.glob("*.xml")}
                 for d in sorted(args.annotation_dir.iterdir()) if d.is_dir()}
    print(f"{len(annotated)} annotated patients, {sum(map(len, annotated.values()))} XML files")

    series = [s for s in get_json(f"{API}/getSeries?Collection={COLLECTION}")
              if s.get("Modality") == "CT"
              and s["PatientID"].replace("Lung_Dx-", "") in annotated]
    print(f"{len(series)} CT series to check")

    def sops(s):
        rows = get_json(f"{API}/getSOPInstanceUIDs?SeriesInstanceUID={s['SeriesInstanceUID']}")
        return {r["SOPInstanceUID"] for r in rows}

    with ThreadPoolExecutor(args.workers) as pool:
        series_sops = list(pool.map(sops, series))

    rows, found = [], {}
    for s, uids in zip(series, series_sops):
        pid = s["PatientID"].replace("Lung_Dx-", "")
        hits = len(uids & annotated[pid])
        found[pid] = found.get(pid, 0) + hits
        rows.append([pid, s["SeriesInstanceUID"], s.get("ImageCount"),
                     float(s.get("FileSize") or 0) / 1e6, hits])

    needed = [r for r in rows if r[4] > 0]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(r[1] for r in needed) + "\n")
    with open(args.out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["patient", "series_uid", "images", "size_mb", "annotated_sops"])
        w.writerows(rows)

    missing = [p for p in annotated if found.get(p, 0) == 0]
    unmatched = sum(len(annotated[p]) for p in annotated) - sum(found.values())
    print(f"{len(needed)} series needed, {sum(r[3] for r in needed) / 1e3:.1f} GB, "
          f"{len({r[0] for r in needed})} patients")
    print(f"annotated SOPs not found in any CT series: {unmatched}")
    if missing:
        print(f"patients with no matching CT series ({len(missing)}): {' '.join(missing)}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
