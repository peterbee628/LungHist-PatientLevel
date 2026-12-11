"""PASCAL VOC annotations of Lung-PET-CT-Dx.

TCIA ships them as Annotation/<patient>/<SOPInstanceUID>.xml, one file per
annotated slice, with boxes in pixel coordinates of that slice.
"""

import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class SliceAnnotation:
    patient: str
    sop_uid: str
    labels: List[str]          # VOC object names (histology codes)
    boxes: List[List[int]]     # [xmin, ymin, xmax, ymax] in pixels (x = column)
    width: int
    height: int


def parse_voc(xml_path: Path, patient: str) -> SliceAnnotation:
    root = ET.parse(str(xml_path)).getroot()
    size = root.find("size")
    width = int(float(size.findtext("width", "0"))) if size is not None else 0
    height = int(float(size.findtext("height", "0"))) if size is not None else 0
    labels, boxes = [], []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        labels.append((obj.findtext("name") or "").strip().upper())
        boxes.append([int(round(float(bb.findtext(k)))) for k in ("xmin", "ymin", "xmax", "ymax")])
    return SliceAnnotation(patient, xml_path.stem, labels, boxes, width, height)


def load_annotations(annotation_dir: Path) -> Dict[str, List[SliceAnnotation]]:
    """patient -> list of slice annotations (only slices with >= 1 box)."""
    out: Dict[str, List[SliceAnnotation]] = {}
    for xml_path in sorted(annotation_dir.rglob("*.xml")):
        if xml_path.name.startswith("._") or "__MACOSX" in xml_path.parts:
            continue
        patient = xml_path.parent.name.split("-")[-1]
        try:
            ann = parse_voc(xml_path, patient)
        except ET.ParseError as exc:
            # e.g. macOS AppleDouble metadata extracted over an annotation
            warnings.warn(f"skipping unreadable annotation {xml_path}: {exc}")
            continue
        if ann.boxes:
            out.setdefault(patient, []).append(ann)
    return out
