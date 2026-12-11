"""Histology labels and classification tasks.

Lung-PET-CT-Dx encodes histology in the patient ID prefix and in the VOC
object name: A = adenocarcinoma, B = small cell, E = large cell,
G = squamous cell. Histology is a property of the PATIENT (biopsy-confirmed),
so every model in this project predicts one label per patient.
"""

from typing import Dict, List, Optional

HISTOLOGY = {
    "A": "adenocarcinoma",
    "B": "small_cell",
    "E": "large_cell",
    "G": "squamous_cell",
}

# Each task maps a histology code to a class index; codes not listed are
# excluded from that task. Large cell carcinoma (E) has very few patients, so it
# is left out of the primary analyses and only reported descriptively.
TASKS: Dict[str, Dict] = {
    "three_class": {
        "description": "Adenocarcinoma vs squamous cell vs small cell",
        "mapping": {"A": 0, "G": 1, "B": 2},
        "class_names": ["adenocarcinoma", "squamous_cell", "small_cell"],
    },
    "sclc_vs_nsclc": {
        "description": "Small cell (1) vs non-small cell (0: A, G)",
        "mapping": {"A": 0, "G": 0, "B": 1},
        "class_names": ["nsclc", "sclc"],
    },
    "adc_vs_scc": {
        "description": "Adenocarcinoma (0) vs squamous cell (1)",
        "mapping": {"A": 0, "G": 1},
        "class_names": ["adenocarcinoma", "squamous_cell"],
    },
}


def histology_code(patient_id: str) -> str:
    """'A0001' -> 'A'."""
    return patient_id[0].upper()


def task_label(task: str, code: str) -> Optional[int]:
    """Class index of a histology code for a task, or None if excluded."""
    return TASKS[task]["mapping"].get(code)


def class_names(task: str) -> List[str]:
    return TASKS[task]["class_names"]
