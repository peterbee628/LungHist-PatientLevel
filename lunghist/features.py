"""Feature sets for the baseline models.

- radiomics: PyRadiomics features of the tumour mask (IBSI-aligned settings)
- metadata : acquisition parameters only (scanner, kernel, slice thickness,
             kVp, pixel spacing, study year). A model that predicts histology
             from these alone indicates a shortcut / confounding in the data.
"""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

RADIOMICS_SETTINGS = {
    "binWidth": 25,                # HU bin width for texture features
    "resampledPixelSpacing": None, # crops are already isotropic 1 mm
    "interpolator": "sitkBSpline",
    "label": 1,
    "correctMask": True,
    "geometryTolerance": 1e-3,
    "minimumROIDimensions": 2,
    "minimumROISize": 10,
}
FEATURE_CLASSES = ["firstorder", "shape", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]


def make_extractor(log_sigmas: Optional[list] = None, wavelet: bool = False):
    try:
        from radiomics import featureextractor
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pyradiomics is required: pip install pyradiomics") from exc
    logging.getLogger("radiomics").setLevel(logging.ERROR)

    extractor = featureextractor.RadiomicsFeatureExtractor(**RADIOMICS_SETTINGS)
    extractor.disableAllFeatures()
    for cls in FEATURE_CLASSES:
        extractor.enableFeatureClassByName(cls)
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    if log_sigmas:
        extractor.enableImageTypeByName("LoG", customArgs={"sigma": list(log_sigmas)})
    if wavelet:
        extractor.enableImageTypeByName("Wavelet")
    return extractor


def radiomics_features(hu: np.ndarray, mask: np.ndarray, spacing, extractor) -> Dict[str, float]:
    """Extract features from a (z, y, x) HU array and binary mask."""
    import SimpleITK as sitk

    image = sitk.GetImageFromArray(hu.astype(np.float32))
    roi = sitk.GetImageFromArray(mask.astype(np.uint8))
    # SimpleITK spacing order is (x, y, z)
    sp = tuple(float(s) for s in spacing[::-1])
    image.SetSpacing(sp)
    roi.SetSpacing(sp)
    result = extractor.execute(image, roi)
    return {
        k: float(v) for k, v in result.items()
        if not k.startswith("diagnostics_")
    }


def metadata_features(cohort: pd.DataFrame) -> pd.DataFrame:
    """Acquisition-parameter features, indexed by patient."""
    df = cohort.set_index("patient")
    out = pd.DataFrame(index=df.index)
    for col in ["slice_thickness", "kvp", "slice_spacing_mm", "pixel_spacing_mm"]:
        if col in df:
            out[col] = pd.to_numeric(df[col], errors="coerce")
    if "study_date" in df:
        out["study_year"] = pd.to_numeric(df["study_date"].astype(str).str[:4], errors="coerce")
    for col in ["manufacturer", "model_name", "kernel"]:
        if col in df:
            dummies = pd.get_dummies(df[col].fillna("unknown").astype(str), prefix=col, dtype=float)
            out = out.join(dummies)
    return out
