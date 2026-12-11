"""SYNTHETIC data in the Lung-PET-CT-Dx layout, for testing the pipeline only.

Nothing here is real patient data. Volumes are small phantoms: lung
background, chest wall, and one tumour whose appearance depends weakly on the
histology code, so a working pipeline should score clearly above chance but
far from perfect. Acquisition metadata is random and unrelated to histology,
so the metadata (shortcut) model should score near AUC 0.5.

Layout written:
    <out>/Lung-PET-CT-Dx/Lung_Dx-<PID>/<study>/<series>/1-NNN.dcm
    <out>/Annotation/<PID>/<SOPInstanceUID>.xml
"""

from pathlib import Path
from typing import Dict

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

DEFAULT_COUNTS = {"A": 30, "G": 20, "B": 15, "E": 4}
MANUFACTURERS = ["SIEMENS", "GE MEDICAL SYSTEMS", "TOSHIBA"]
KERNELS = ["B30f", "STANDARD", "FC13"]


def _tumour(code: str, rng, zz, yy, xx, centre, radii):
    """Return (mask, hu_values) for one tumour phantom."""
    cz, cy, cx = centre
    rz, ry, rx = radii
    r = np.sqrt(((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)
    mask = r <= 1.0
    hu = np.zeros(r.shape, dtype=np.float32)
    if code == "A":      # part-solid: solid core, ground-glass rim
        hu[:] = np.where(r < 0.55, 10, -400) + rng.normal(0, 60, r.shape)
    elif code == "G":    # solid with central necrosis
        hu[:] = np.where(r < 0.35, -60, 45) + rng.normal(0, 40, r.shape)
    elif code == "B":    # solid, homogeneous, lobulated
        lob = 0.15 * np.sin(6 * np.arctan2(yy - cy, xx - cx))
        mask = r <= 1.0 + lob
        hu[:] = 50 + rng.normal(0, 25, r.shape)
    else:                # E: mixed
        hu[:] = rng.choice([-300, 30]) + rng.normal(0, 70, r.shape)
    return mask, hu


def _write_slice(path: Path, pixels: np.ndarray, pid: str, study_uid: str,
                 series_uid: str, z: float, k: int, meta: Dict, localizer=False) -> str:
    sop = generate_uid()
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = CTImageStorage
    fm.MediaStorageSOPInstanceUID = sop
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=fm, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, sop
    ds.StudyInstanceUID, ds.SeriesInstanceUID = study_uid, series_uid
    ds.PatientID, ds.Modality = f"Lung_Dx-{pid}", "CT"
    ds.StudyDate = meta["date"]
    ds.Manufacturer, ds.ManufacturerModelName = meta["manufacturer"], "PHANTOM"
    ds.ConvolutionKernel, ds.KVP = meta["kernel"], meta["kvp"]
    ds.SliceThickness = meta["dz"]
    ds.ImageType = ["ORIGINAL", "PRIMARY", "LOCALIZER" if localizer else "AXIAL"]
    ds.ImagePositionPatient = [0.0, 0.0, float(z)]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.PixelSpacing = [meta["px"], meta["px"]]
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.RescaleIntercept, ds.RescaleSlope = -1024, 1
    ds.InstanceNumber = k + 1
    ds.PixelData = (pixels + 1024).clip(0, 4095).astype(np.uint16).tobytes()
    if int(pydicom.__version__.split(".")[0]) >= 3:
        ds.save_as(path, enforce_file_format=True)
    else:  # pydicom 2.x (needed with the Python 3.9 / pyradiomics wheel)
        ds.is_little_endian, ds.is_implicit_VR = True, False
        ds.save_as(path, write_like_original=False)
    return sop


def generate(out: Path, counts: Dict[str, int] = None, size: int = 128,
             n_slices: int = 28, seed: int = 0) -> Dict[str, str]:
    """Write the synthetic collection. Returns patient -> histology code."""
    counts = counts or DEFAULT_COUNTS
    rng = np.random.default_rng(seed)
    truth = {}
    for code, n in counts.items():
        for i in range(1, n + 1):
            pid = f"{code}{i:04d}"
            truth[pid] = code
            meta = {
                "manufacturer": str(rng.choice(MANUFACTURERS)),
                "kernel": str(rng.choice(KERNELS)),
                "kvp": int(rng.choice([100, 120])),
                "dz": float(rng.choice([1.25, 2.5])),
                "px": float(rng.choice([0.7, 0.8])),
                "date": f"{rng.integers(2009, 2019)}0{rng.integers(1, 10)}15",
            }
            zz, yy, xx = np.meshgrid(np.arange(n_slices) * meta["dz"],
                                     np.arange(size) * meta["px"],
                                     np.arange(size) * meta["px"], indexing="ij")
            # body: lung inside an ellipse, chest wall ring, air outside
            ry, rx = size * meta["px"] * 0.45, size * meta["px"] * 0.45
            cy, cx = size * meta["px"] / 2, size * meta["px"] / 2
            ell = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
            vol = np.where(ell < 0.8, -850.0, np.where(ell < 1.0, 40.0, -1000.0))
            vol += rng.normal(0, 25, vol.shape)

            # Imaging is an imperfect predictor of histology: ~35% of patients
            # get the appearance of a random subtype, so a good model should
            # score clearly above chance but well below AUC 1.
            look = code if rng.random() > 0.35 else str(rng.choice(list("AGBE")))
            radius = rng.uniform(5, 11) * (1.3 if look == "B" else 1.0)
            centre = (n_slices * meta["dz"] / 2 + rng.uniform(-3, 3),
                      cy + rng.uniform(-12, 12), cx + rng.uniform(-12, 12))
            radii = (radius * rng.uniform(0.8, 1.2), radius, radius * rng.uniform(0.8, 1.2))
            tmask, thu = _tumour(look, rng, zz, yy, xx, centre, radii)
            vol[tmask] = thu[tmask]

            study_uid, series_uid = generate_uid(), generate_uid()
            sdir = out / "Lung-PET-CT-Dx" / f"Lung_Dx-{pid}" / "01-01-2010-NA-CT" / "2.000000-CT"
            adir = out / "Annotation" / pid
            sdir.mkdir(parents=True, exist_ok=True)
            adir.mkdir(parents=True, exist_ok=True)
            # one localizer per series, which the loader must ignore
            _write_slice(sdir / "1-000.dcm", np.full((size, size), -1000.0), pid,
                         study_uid, series_uid, -50.0, 0, meta, localizer=True)
            annotated = 0
            for k in range(n_slices):
                sop = _write_slice(sdir / f"1-{k + 1:03d}.dcm", vol[k], pid, study_uid,
                                   series_uid, k * meta["dz"], k, meta)
                ys, xs = np.nonzero(tmask[k])
                # annotate tumour slices, but leave every 4th one out (gaps occur in TCIA too)
                if len(ys) and k % 4 != 3:
                    annotated += 1
                    (adir / f"{sop}.xml").write_text(
                        f"<annotation><filename>{sop}</filename>"
                        f"<size><width>{size}</width><height>{size}</height><depth>3</depth></size>"
                        f"<object><name>{code}</name><bndbox><xmin>{xs.min()}</xmin>"
                        f"<ymin>{ys.min()}</ymin><xmax>{xs.max()}</xmax><ymax>{ys.max()}</ymax>"
                        f"</bndbox></object></annotation>")
    return truth
