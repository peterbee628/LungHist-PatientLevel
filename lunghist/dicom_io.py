"""DICOM indexing and CT volume loading (Hounsfield units preserved)."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pydicom

# Header fields kept for every slice. The acquisition fields are later used
# for shortcut checks (can scanner settings alone predict histology?).
HEADER_FIELDS = [
    "SOPInstanceUID", "SeriesInstanceUID", "StudyInstanceUID", "PatientID",
    "Modality", "StudyDate", "Manufacturer", "ManufacturerModelName",
    "SliceThickness", "KVP", "ConvolutionKernel", "Rows", "Columns",
    "AcquisitionNumber", "InstanceNumber",
]


def _normalize_patient_folder(name: str) -> str:
    """'Lung_Dx-A0001' -> 'A0001'."""
    return name.split("-")[-1] if name.startswith("Lung_Dx") else name


def _to_jsonable(value):
    if value is None:
        return None
    if isinstance(value, (pydicom.multival.MultiValue, list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, (int, float, str)):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def index_dicoms(
    dicom_root: Path,
    patient_ids: Optional[set] = None,
    cache_file: Optional[Path] = None,
) -> List[Dict]:
    """
    Read the header (no pixels) of every .dcm under `dicom_root`.

    Only patient folders whose normalized name is in `patient_ids` are read.
    The result is cached as JSON because the full collection has ~250k files.
    """
    if cache_file is not None and cache_file.exists():
        return json.loads(cache_file.read_text())

    records = []
    files = sorted(dicom_root.rglob("*.dcm"))
    for i, path in enumerate(files):
        rel_parts = path.relative_to(dicom_root).parts
        patient = next(
            (_normalize_patient_folder(p) for p in rel_parts if p.startswith("Lung_Dx")),
            _normalize_patient_folder(rel_parts[0]),
        )
        if patient_ids is not None and patient not in patient_ids:
            continue
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True)
        except Exception as exc:  # unreadable file: report and skip
            print(f"  skip unreadable {path}: {exc}")
            continue
        rec = {f: _to_jsonable(ds.get(f)) for f in HEADER_FIELDS}
        rec["ImageType"] = _to_jsonable(ds.get("ImageType"))
        rec["ImagePositionPatient"] = _to_jsonable(ds.get("ImagePositionPatient"))
        rec["ImageOrientationPatient"] = _to_jsonable(ds.get("ImageOrientationPatient"))
        rec["PixelSpacing"] = _to_jsonable(ds.get("PixelSpacing"))
        rec["path"] = str(path)
        rec["patient"] = patient
        records.append(rec)
        if (i + 1) % 10000 == 0:
            print(f"  indexed {i + 1}/{len(files)} files")

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(records))
    return records


@dataclass
class CTVolume:
    """A CT series as a (z, y, x) HU array plus geometry."""

    hu: np.ndarray                      # int16, shape (z, y, x)
    spacing: tuple                      # (z, y, x) in mm
    sop_uids: List[str]                 # SOPInstanceUID per z index
    z_positions: List[float]
    meta: Dict = field(default_factory=dict)

    def z_index(self, sop_uid: str) -> Optional[int]:
        try:
            return self.sop_uids.index(sop_uid)
        except ValueError:
            return None


def is_axial_image(rec: Dict) -> bool:
    image_type = rec.get("ImageType") or []
    if isinstance(image_type, str):
        image_type = [image_type]
    if any("LOCALIZER" in str(t).upper() for t in image_type):
        return False
    return rec.get("ImagePositionPatient") is not None


def split_acquisitions(records: Sequence[Dict]) -> List[List[Dict]]:
    """
    Split a series into stackable volumes, one per acquisition.

    Some Lung-PET-CT-Dx series hold several acquisitions (contrast phases) at
    the same table positions. Grouping is by AcquisitionNumber; if that does
    not separate them, slices at a repeated z are assigned in InstanceNumber
    order (k-th occurrence -> k-th volume).
    """
    recs = [r for r in records if is_axial_image(r)]
    z = lambda r: round(float(r["ImagePositionPatient"][2]), 3)
    if len({z(r) for r in recs}) == len(recs):
        return [list(recs)]
    groups = defaultdict(list)
    for r in recs:
        groups[str(r.get("AcquisitionNumber"))].append(r)
    if len(groups) > 1 and all(len({z(r) for r in g}) == len(g) for g in groups.values()):
        return [groups[k] for k in sorted(groups)]
    by_order = defaultdict(list)
    seen = Counter()
    for r in sorted(recs, key=lambda r: int(r.get("InstanceNumber") or 0)):
        k = seen[z(r)]
        seen[z(r)] += 1
        by_order[k].append(r)
    return [by_order[k] for k in sorted(by_order)]


def load_series(records: Sequence[Dict]) -> CTVolume:
    """
    Stack the slices of one series into a HU volume.

    Localizers and slices whose size differs from the majority are dropped.
    Slices are ordered by ImagePositionPatient z (superior/inferior axis).
    """
    recs = [r for r in records if is_axial_image(r)]
    if not recs:
        raise ValueError("series has no axial image slices")
    shape = Counter((r["Rows"], r["Columns"]) for r in recs).most_common(1)[0][0]
    recs = [r for r in recs if (r["Rows"], r["Columns"]) == shape]
    recs.sort(key=lambda r: float(r["ImagePositionPatient"][2]))
    z_all = [round(float(r["ImagePositionPatient"][2]), 3) for r in recs]
    if len(set(z_all)) != len(z_all):
        # several acquisitions (e.g. contrast phases) in one series: stacking
        # them would interleave volumes. Callers must split with split_acquisitions.
        raise ValueError("series has repeated slice positions (multiple acquisitions)")

    slices = []
    for r in recs:
        ds = pydicom.dcmread(r["path"])
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        slices.append(arr * slope + intercept)
    hu = np.clip(np.stack(slices), -1024, 3071).astype(np.int16)

    z = [float(r["ImagePositionPatient"][2]) for r in recs]
    dz = float(np.median(np.abs(np.diff(z)))) if len(z) > 1 else float(recs[0].get("SliceThickness") or 1.0)
    if dz == 0:
        dz = float(recs[0].get("SliceThickness") or 1.0)
    row_sp, col_sp = (float(v) for v in (recs[0].get("PixelSpacing") or [1.0, 1.0]))

    first = recs[0]
    meta = {k: first.get(k) for k in (
        "SeriesInstanceUID", "StudyInstanceUID", "StudyDate", "Manufacturer",
        "ManufacturerModelName", "SliceThickness", "KVP", "ConvolutionKernel",
    )}
    return CTVolume(
        hu=hu,
        spacing=(dz, row_sp, col_sp),
        sop_uids=[r["SOPInstanceUID"] for r in recs],
        z_positions=z,
        meta=meta,
    )
