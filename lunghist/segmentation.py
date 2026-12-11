"""Tumour masks constrained by the annotation boxes.

Lung-PET-CT-Dx only provides bounding boxes. Radiomics on a raw box would mix
tumour with surrounding lung, so by default the tumour is taken as the largest
connected soft-tissue component (HU above a threshold) inside the 3D box.
The plain box mask is kept as well, for sensitivity analyses.
"""

from typing import Dict, List, Tuple

import numpy as np
from scipy import ndimage


def box_mask_from_slices(
    shape: Tuple[int, int, int],
    slice_boxes: Dict[int, List[List[int]]],
    fill_gaps: bool = True,
) -> np.ndarray:
    """
    Build a (z, y, x) uint8 mask from per-slice boxes.

    slice_boxes: z index -> list of [xmin, ymin, xmax, ymax] (inclusive pixels).
    fill_gaps: slices between the first and last annotated slice that have no
        annotation get the boxes of the nearest annotated slice, so the mask is
        one contiguous block in z.
    """
    mask = np.zeros(shape, dtype=np.uint8)
    if not slice_boxes:
        return mask
    zs = sorted(slice_boxes)
    targets = range(zs[0], zs[-1] + 1) if fill_gaps else zs
    for z in targets:
        src = z if z in slice_boxes else min(zs, key=lambda a: (abs(a - z), a))
        for xmin, ymin, xmax, ymax in slice_boxes[src]:
            y0, y1 = max(0, ymin), min(shape[1], ymax + 1)
            x0, x1 = max(0, xmin), min(shape[2], xmax + 1)
            mask[z, y0:y1, x0:x1] = 1
    return mask


def tumour_mask_in_box(
    hu: np.ndarray,
    box_mask: np.ndarray,
    threshold_hu: float = -500.0,
    min_voxels: int = 10,
) -> Tuple[np.ndarray, str]:
    """
    Largest 3D connected component with HU > threshold inside the box.

    Returns (mask, method). method is 'threshold' normally, or 'box' when the
    thresholded region is too small (e.g. pure ground-glass lesions), in
    which case the box itself is used.
    """
    candidate = (hu > threshold_hu) & (box_mask > 0)
    labeled, n = ndimage.label(candidate)
    if n == 0:
        return box_mask.astype(np.uint8), "box"
    sizes = ndimage.sum(candidate, labeled, index=np.arange(1, n + 1))
    largest = int(np.argmax(sizes)) + 1
    if sizes[largest - 1] < min_voxels:
        return box_mask.astype(np.uint8), "box"
    mask = labeled == largest
    # fill holes slice by slice (necrosis / air bronchograms inside the tumour)
    for z in range(mask.shape[0]):
        if mask[z].any():
            mask[z] = ndimage.binary_fill_holes(mask[z])
    return mask.astype(np.uint8), "threshold"
