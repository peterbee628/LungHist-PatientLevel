#!/usr/bin/env python3
"""
Step 0 - download Lung-PET-CT-Dx series from the public TCIA NBIA API.

    python scripts/00_download_tcia.py --out data/raw/Lung-PET-CT-Dx --modality CT
    python scripts/00_download_tcia.py --out data/raw/Lung-PET-CT-Dx --series_list needed.txt

Standard library only. Resumable: a series is skipped when its folder holds
as many .dcm files as TCIA reports. Writes
    <out>/../download_log.csv   one line per series (status, files, bytes)

Layout written (matches the NBIA Data Retriever closely enough for step 01):
    <out>/<PatientID>/<StudyInstanceUID>/<SeriesInstanceUID>/<n>.dcm

The annotation XML files are NOT available through this API; download them
from the collection page (https://doi.org/10.7937/TCIA.2020.NNC2-0461).
Data licence: CC BY 4.0 (cite the collection and TCIA).
"""

import argparse
import csv
import io
import json
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
COLLECTION = "Lung-PET-CT-Dx"


def get_json(url: str, retries: int = 5):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as exc:
            if attempt == retries - 1:
                raise
            print(f"  retry {attempt + 1} for metadata: {exc}")
            time.sleep(5 * (attempt + 1))


def series_dir(out: Path, s: dict) -> Path:
    return out / s["PatientID"] / s["StudyInstanceUID"] / s["SeriesInstanceUID"]


def n_dicoms(path: Path) -> int:
    return sum(1 for _ in path.glob("*.dcm")) if path.exists() else 0


def download_series(out: Path, s: dict, retries: int = 5) -> dict:
    target = series_dir(out, s)
    expected = int(s.get("ImageCount") or 0)
    if expected and n_dicoms(target) >= expected:
        return {"status": "exists", "files": n_dicoms(target), "bytes": 0}

    url = f"{API}/getImage?SeriesInstanceUID={s['SeriesInstanceUID']}"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=600) as r:
                payload = r.read()
            target.mkdir(parents=True, exist_ok=True)
            written = 0
            with zipfile.ZipFile(io.BytesIO(payload)) as z:
                for info in z.infolist():
                    name = Path(info.filename).name      # never trust paths inside the zip
                    if info.is_dir() or not name.lower().endswith(".dcm"):
                        continue
                    (target / name).write_bytes(z.read(info))
                    written += 1
            if expected and written < expected:
                raise IOError(f"got {written} of {expected} images")
            return {"status": "ok", "files": written, "bytes": len(payload)}
        except Exception as exc:
            if attempt == retries - 1:
                return {"status": f"failed: {exc}", "files": n_dicoms(target), "bytes": 0}
            time.sleep(10 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=Path("data/raw/Lung-PET-CT-Dx"), type=Path)
    ap.add_argument("--modality", default="CT", help="CT, PT or ALL")
    ap.add_argument("--series_list", type=Path, default=None,
                    help="optional text file of SeriesInstanceUIDs to download (one per line)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    series = get_json(f"{API}/getSeries?Collection={COLLECTION}")
    if args.modality.upper() != "ALL":
        series = [s for s in series if s.get("Modality") == args.modality.upper()]
    if args.series_list:
        wanted = {l.strip() for l in args.series_list.read_text().splitlines() if l.strip()}
        series = [s for s in series if s["SeriesInstanceUID"] in wanted]
    series.sort(key=lambda s: (s["PatientID"], s["SeriesInstanceUID"]))
    total_gb = sum(float(s.get("FileSize") or 0) for s in series) / 1e9
    print(f"{len(series)} series, {total_gb:.1f} GB, "
          f"{len({s['PatientID'] for s in series})} patients -> {args.out}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out.parent / "download_log.csv"
    new_log = not log_path.exists()
    lock = threading.Lock()
    done_bytes, start = 0.0, time.time()
    failures = 0

    with open(log_path, "a", newline="") as fh, ThreadPoolExecutor(args.workers) as pool:
        writer = csv.writer(fh)
        if new_log:
            writer.writerow(["time", "patient", "series_uid", "modality", "expected", "files", "bytes", "status"])
        futures = {pool.submit(download_series, args.out, s): s for s in series}
        for i, fut in enumerate(as_completed(futures), 1):
            s, res = futures[fut], fut.result()
            with lock:
                writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), s["PatientID"], s["SeriesInstanceUID"],
                                 s["Modality"], s.get("ImageCount"), res["files"], res["bytes"], res["status"]])
                fh.flush()
            done_bytes += float(s.get("FileSize") or 0)
            if not res["status"] in ("ok", "exists"):
                failures += 1
                print(f"  FAILED {s['PatientID']} {s['SeriesInstanceUID']}: {res['status']}", flush=True)
            if i % 10 == 0 or i == len(series):
                el = time.time() - start
                rate = done_bytes / 1e6 / max(el, 1)
                print(f"[{i}/{len(series)}] {done_bytes / 1e9:.1f}/{total_gb:.1f} GB, "
                      f"{rate:.1f} MB/s, elapsed {el / 60:.0f} min, failures {failures}", flush=True)

    print(f"Done. Failures: {failures}. Log: {log_path}")
    if failures:
        print("Re-run the same command to retry failed series.")
        sys.exit(1)


if __name__ == "__main__":
    main()
