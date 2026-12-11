"""External validation cohorts (expert tumour contours instead of boxes).

NSCLC-Radiomics (Lung1) ships the primary tumour as an RTSTRUCT contour
("GTV-1"); NSCLC-Radiogenomics ships it as a DICOM SEG. To keep the input of
the models identical to Lung-PET-CT-Dx, the contour is turned into one
bounding box per axial slice (what the Lung-PET-CT-Dx readers drew), and the
same box -> threshold tumour mask pipeline is applied. The expert contour
itself is kept as the 'gtv' mask for a sensitivity analysis.
"""

import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pydicom
from scipy import ndimage

from .dicom_io import CTVolume


# ----------------------------------------------------------------- geometry
def _axial_frame(first: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Origin and in-plane direction cosines from a slice header record."""
    origin = np.array([float(v) for v in first["ImagePositionPatient"]])
    iop = [float(v) for v in (first.get("ImageOrientationPatient") or [1, 0, 0, 0, 1, 0])]
    return origin, np.array(iop[:3]), np.array(iop[3:])


def _slice_index(vol: CTVolume, z_mm: float) -> Optional[int]:
    z = np.asarray(vol.z_positions)
    i = int(np.argmin(np.abs(z - z_mm)))
    return i if abs(z[i] - z_mm) <= 0.5 * vol.spacing[0] + 1e-3 else None


def fill_polygon(rows: np.ndarray, cols: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Even-odd rasterisation of one closed polygon given in pixel coordinates."""
    mask = np.zeros(shape, dtype=bool)
    r0, r1 = max(0, int(np.floor(rows.min()))), min(shape[0] - 1, int(np.ceil(rows.max())))
    c0, c1 = max(0, int(np.floor(cols.min()))), min(shape[1] - 1, int(np.ceil(cols.max())))
    if r1 < r0 or c1 < c0:
        return mask
    rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
    inside = np.zeros(rr.shape, dtype=bool)
    yj, xj = rows[-1], cols[-1]
    for yi, xi in zip(rows, cols):
        crosses = (yi > rr) != (yj > rr)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_at = (xj - xi) * (rr - yi) / (yj - yi) + xi
        inside ^= crosses & (cc < x_at)
        yj, xj = yi, xi
    mask[r0:r1 + 1, c0:c1 + 1] = inside
    # include the contour pixels themselves (thin structures)
    rc = np.clip(np.round(rows).astype(int), 0, shape[0] - 1)
    ccl = np.clip(np.round(cols).astype(int), 0, shape[1] - 1)
    mask[rc, ccl] = True
    return mask


# ----------------------------------------------------------------- RTSTRUCT
def rtstruct_roi_names(ds) -> Dict[int, str]:
    return {int(r.ROINumber): str(r.ROIName) for r in ds.StructureSetROISequence}


def pick_roi(names: Dict[int, str], pattern: str = r"^gtv[-_ ]?1$") -> Optional[int]:
    """ROI number of the primary GTV: exact 'GTV-1', else the first GTV-like name."""
    for num, name in names.items():
        if re.match(pattern, name.strip(), re.I):
            return num
    gtv = [n for n, name in names.items() if "gtv" in name.lower()]
    return min(gtv) if gtv else None


def rtstruct_referenced_series(ds) -> Optional[str]:
    try:
        return str(ds.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
                   .RTReferencedSeriesSequence[0].SeriesInstanceUID)
    except (AttributeError, IndexError):
        return None


def rtstruct_mask(ds, roi_number: int, vol: CTVolume, first_slice) -> Tuple[np.ndarray, int]:
    """Rasterise one ROI onto the CT grid. Returns (mask, contours outside the volume)."""
    origin, row_dir, col_dir = _axial_frame(first_slice)
    dz, row_sp, col_sp = vol.spacing
    mask = np.zeros(vol.hu.shape, dtype=bool)
    missed = 0
    roi = next(c for c in ds.ROIContourSequence if int(c.ReferencedROINumber) == roi_number)
    for contour in getattr(roi, "ContourSequence", []):
        pts = np.asarray(contour.ContourData, dtype=float).reshape(-1, 3)
        z = _slice_index(vol, float(pts[:, 2].mean()))
        if z is None:
            missed += 1
            continue
        rel = pts - origin
        cols = rel @ row_dir / col_sp      # row direction cosine -> column index
        rows = rel @ col_dir / row_sp
        mask[z] ^= fill_polygon(rows, cols, mask.shape[1:])   # XOR keeps holes
    return mask, missed


# ----------------------------------------------------------------- DICOM SEG
def seg_referenced_series(ds) -> Optional[str]:
    try:
        return str(ds.ReferencedSeriesSequence[0].SeriesInstanceUID)
    except (AttributeError, IndexError):
        return None


def seg_mask(ds, vol: CTVolume, first_slice, segment: Optional[int] = None) -> Tuple[np.ndarray, int]:
    """Union of the chosen segment's frames on the CT grid (default: segment 1)."""
    origin, row_dir, col_dir = _axial_frame(first_slice)
    frames = ds.pixel_array
    if frames.ndim == 2:
        frames = frames[None]
    segment = segment or 1
    mask = np.zeros(vol.hu.shape, dtype=bool)
    missed = 0
    shared = ds.SharedFunctionalGroupsSequence[0] if "SharedFunctionalGroupsSequence" in ds else None

    def group(fg, name):  # a functional group lives per frame or in the shared groups
        if name in fg:
            return getattr(fg, name)[0]
        return getattr(shared, name)[0]

    for i, fg in enumerate(ds.PerFrameFunctionalGroupsSequence):
        seg_no = int(group(fg, "SegmentIdentificationSequence").ReferencedSegmentNumber)
        if seg_no != segment:
            continue
        pos = np.array([float(v) for v in group(fg, "PlanePositionSequence").ImagePositionPatient])
        z = _slice_index(vol, pos[2])
        if z is None:
            missed += 1
            continue
        # frame may be offset in-plane relative to the CT (same orientation assumed)
        off = pos - origin
        dr = int(round(off @ col_dir / vol.spacing[1]))
        dc = int(round(off @ row_dir / vol.spacing[2]))
        f = frames[i].astype(bool)
        r0, c0 = max(0, dr), max(0, dc)
        r1 = min(mask.shape[1], dr + f.shape[0])
        c1 = min(mask.shape[2], dc + f.shape[1])
        if r1 > r0 and c1 > c0:
            mask[z, r0:r1, c0:c1] |= f[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
    return mask, missed


# ----------------------------------------------------------------- boxes
def slice_boxes_from_mask(mask: np.ndarray, largest_component_only: bool = True) -> Dict[int, List[List[int]]]:
    """
    One [xmin, ymin, xmax, ymax] box per axial slice, like a reader drawing a
    rectangle around the tumour. With largest_component_only the 3D mask is
    first reduced to its largest connected component (the primary tumour).
    """
    if largest_component_only and mask.any():
        lab, n = ndimage.label(mask)
        if n > 1:
            sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
            mask = lab == (int(np.argmax(sizes)) + 1)
    boxes = {}
    for z in np.nonzero(mask.any(axis=(1, 2)))[0]:
        ys, xs = np.nonzero(mask[z])
        boxes[int(z)] = [[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]]
    return boxes
