"""Patient-level lung cancer histology classification from CT (Lung-PET-CT-Dx).

Stage 1: cohort building from raw DICOM + VOC annotations, box-constrained
tumour masks, radiomics features, and a patient-level nested cross-validation
framework with bootstrap confidence intervals.
"""

__version__ = "0.1.0"
