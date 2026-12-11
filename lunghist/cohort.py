"""Build the patient-level cohort: one tumour crop + metadata per patient."""

from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy import ndimage

from .annotations import SliceAnnotation
from .dicom_io import CTVolume, is_axial_image, load_series, split_acquisitions
from .labels import histology_code
from .segmentation import box_mask_from_slices, tumour_mask_in_box


def choose_series(annotations: List[SliceAnnotation], index_by_sop: Dict[str, Dict]):
    """
    Pick the CT series that contains the most annotated slices.

    Returns (series_uid, n_matched, n_candidate_series, n_unmatched).
    """
    per_series = Counter()
    unmatched = 0
    for ann in annotations:
        rec = index_by_sop.get(ann.sop_uid)
        # derived/fused MPR series carry no slice geometry and cannot be stacked
        if rec is None or rec.get("Modality") != "CT" or not is_axial_image(rec):
            unmatched += 1
            continue
        per_series[rec["SeriesInstanceUID"]] += 1
    if not per_series:
        return None, 0, 0, unmatched
    uid, n = per_series.most_common(1)[0]
    return uid, n, len(per_series), unmatched


def resample(volume: np.ndarray, spacing, new_spacing: float, order: int) -> np.ndarray:
    zoom = [s / new_spacing for s in spacing]
    return ndimage.zoom(volume, zoom, order=order, mode="nearest", grid_mode=False)


def context_cube(vol: CTVolume, box: np.ndarray, context_mm: float, iso_spacing: float):
    """
    Fixed-size cube (context_mm per side, isotropic) centred on the box centre.

    Unlike the tight crop, the physical field of view is the same for every
    patient, so tumour size and surrounding anatomy are preserved. Voxels
    outside the scan are filled with -1024 HU.
    """
    n = int(round(context_mm / iso_spacing))
    centre = [(c.min() + c.max()) / 2.0 for c in np.nonzero(box)]
    half = context_mm / 2.0
    coords = []
    for axis in range(3):
        mm = (np.arange(n) + 0.5) * iso_spacing - half          # mm offsets from centre
        coords.append(centre[axis] + mm / vol.spacing[axis])     # in voxel units
    grid = np.meshgrid(*coords, indexing="ij")
    hu = ndimage.map_coordinates(vol.hu.astype(np.float32), grid, order=1, mode="constant", cval=-1024.0)
    bx = ndimage.map_coordinates(box.astype(np.float32), grid, order=0, mode="constant", cval=0.0)
    return np.round(hu).astype(np.int16), (bx > 0.5).astype(np.uint8)


def build_patient(
    patient: str,
    annotations: List[SliceAnnotation],
    index_by_sop: Dict[str, Dict],
    records_by_series: Dict[str, List[Dict]],
    out_dir: Path,
    margin_mm: float = 10.0,
    iso_spacing: float = 1.0,
    threshold_hu: float = -500.0,
    context_mm: float = 0.0,
) -> Dict:
    """Load the annotated CT series, build masks, crop, resample, save .npz."""
    code = histology_code(patient)
    object_codes = sorted({lab for a in annotations for lab in a.labels})
    row = {
        "patient": patient,
        "histology": code,
        "object_labels": "".join(object_codes),
        "label_consistent": object_codes == [code],
        "n_annotated_slices": len(annotations),
    }

    series_uid, n_matched, n_series, n_unmatched = choose_series(annotations, index_by_sop)
    row.update(n_candidate_series=n_series, n_unmatched_annotations=n_unmatched)
    if series_uid is None:
        row["status"] = "no_matching_ct_series"
        return row

    # one acquisition only: the one holding most of the annotated slices
    annotated_sops = {a.sop_uid for a in annotations}
    acquisitions = split_acquisitions(records_by_series[series_uid])
    best = max(acquisitions, key=lambda g: sum(r["SOPInstanceUID"] in annotated_sops for r in g))
    row["n_acquisitions"] = len(acquisitions)
    row["n_annotations_other_acquisitions"] = n_matched - sum(r["SOPInstanceUID"] in annotated_sops for r in best)
    vol: CTVolume = load_series(best)
    slice_boxes = defaultdict(list)
    for ann in annotations:
        z = vol.z_index(ann.sop_uid)
        if z is None:
            continue
        # boxes are in the annotation's pixel grid; rescale if it differs
        sy = vol.hu.shape[1] / ann.height if ann.height else 1.0
        sx = vol.hu.shape[2] / ann.width if ann.width else 1.0
        for xmin, ymin, xmax, ymax in ann.boxes:
            slice_boxes[z].append([int(xmin * sx), int(ymin * sy), int(xmax * sx), int(ymax * sy)])
    row["n_used_slices"] = len(slice_boxes)
    if not slice_boxes:
        row["status"] = "annotations_not_in_series"
        return row

    box = box_mask_from_slices(vol.hu.shape, slice_boxes)
    row.update(series_uid=series_uid)
    row.update(crop_and_save(patient, vol, box, out_dir, margin_mm, iso_spacing, threshold_hu, context_mm))
    return row


def crop_and_save(
    patient: str,
    vol: CTVolume,
    box: np.ndarray,
    out_dir: Path,
    margin_mm: float = 10.0,
    iso_spacing: float = 1.0,
    threshold_hu: float = -500.0,
    context_mm: float = 0.0,
    extra_masks: Optional[Dict[str, np.ndarray]] = None,
) -> Dict:
    """
    Crop the box (plus margin) from the volume, resample to isotropic voxels,
    derive the box-constrained tumour mask and save <out_dir>/<patient>.npz.

    extra_masks: optional full-volume masks (e.g. an expert GTV) cropped and
    resampled like the box and saved under their own key.
    Returns the cohort-row fields (status, volumes, acquisition metadata).
    """
    zz, yy, xx = np.nonzero(box)
    lo, hi = [], []
    for axis, coords in enumerate((zz, yy, xx)):
        m = int(np.ceil(margin_mm / vol.spacing[axis]))
        lo.append(max(0, coords.min() - m))
        hi.append(min(vol.hu.shape[axis], coords.max() + m + 1))
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    hu_crop = resample(vol.hu[sl].astype(np.float32), vol.spacing, iso_spacing, order=1)
    box_crop = (resample(box[sl].astype(np.float32), vol.spacing, iso_spacing, order=0) > 0.5).astype(np.uint8)
    hu_crop = np.round(hu_crop).astype(np.int16)

    tumour, method = tumour_mask_in_box(hu_crop, box_crop, threshold_hu=threshold_hu)

    out_dir.mkdir(parents=True, exist_ok=True)
    crop_path = out_dir / f"{patient}.npz"
    extra = {}
    if context_mm > 0:
        extra["context_hu"], extra["context_box"] = context_cube(vol, box, context_mm, iso_spacing)
    voxel_ml = iso_spacing ** 3 / 1000.0
    fields = {}
    for name, m in (extra_masks or {}).items():
        extra[name] = (resample(m[sl].astype(np.float32), vol.spacing, iso_spacing, order=0) > 0.5).astype(np.uint8)
        fields[f"{name}_volume_ml"] = round(float(extra[name].sum()) * voxel_ml, 3)
    np.savez_compressed(
        crop_path, hu=hu_crop, box=box_crop, tumour=tumour,
        spacing=np.array([iso_spacing] * 3, dtype=np.float32), **extra,
    )
    return dict(
        status="ok",
        n_slices_series=int(vol.hu.shape[0]),
        slice_spacing_mm=round(vol.spacing[0], 3),
        pixel_spacing_mm=round(vol.spacing[1], 3),
        mask_method=method,
        box_volume_ml=round(float(box_crop.sum()) * voxel_ml, 3),
        tumour_volume_ml=round(float(tumour.sum()) * voxel_ml, 3),
        **fields,
        crop_shape="x".join(map(str, hu_crop.shape)),
        crop_path=str(crop_path),
        study_date=vol.meta.get("StudyDate"),
        manufacturer=vol.meta.get("Manufacturer"),
        model_name=vol.meta.get("ManufacturerModelName"),
        slice_thickness=vol.meta.get("SliceThickness"),
        kvp=vol.meta.get("KVP"),
        kernel=str(vol.meta.get("ConvolutionKernel")),
    )
