"""Unit tests for the stage-1 pipeline (run: python -m pytest -q)."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lunghist.annotations import load_annotations  # noqa: E402
from lunghist.cohort import build_patient  # noqa: E402
from lunghist.cv import check_splits, make_splits, run_nested_cv  # noqa: E402
from lunghist.dicom_io import index_dicoms  # noqa: E402
from lunghist.labels import task_label  # noqa: E402
from lunghist.metrics import auc, bootstrap_ci, paired_bootstrap_difference  # noqa: E402
from lunghist.segmentation import box_mask_from_slices, tumour_mask_in_box  # noqa: E402
from lunghist.synthetic import generate  # noqa: E402


# ------------------------------------------------------------ labels
def test_task_labels_exclude_large_cell():
    assert task_label("three_class", "E") is None
    assert task_label("adc_vs_scc", "B") is None
    assert task_label("sclc_vs_nsclc", "B") == 1
    assert task_label("sclc_vs_nsclc", "G") == 0


# ------------------------------------------------------------ masks
def test_box_mask_fills_gaps_between_annotated_slices():
    m = box_mask_from_slices((10, 20, 20), {2: [[5, 5, 9, 9]], 5: [[6, 6, 10, 10]]})
    assert m[3].sum() > 0 and m[4].sum() > 0          # gaps filled
    assert m[1].sum() == 0 and m[6].sum() == 0        # nothing outside the z range
    assert m[2, 5, 5] == 1 and m[2, 9, 9] == 1        # inclusive pixel coordinates
    assert m[2, 10, 10] == 0


def test_tumour_mask_keeps_solid_component_inside_box():
    hu = np.full((8, 30, 30), -850, dtype=np.int16)
    hu[2:6, 10:16, 10:16] = 40                         # tumour
    hu[2:6, 25:28, 25:28] = 40                         # vessel outside the box
    box = np.zeros_like(hu, dtype=np.uint8)
    box[1:7, 8:18, 8:18] = 1
    mask, method = tumour_mask_in_box(hu, box)
    assert method == "threshold"
    assert mask.sum() == 4 * 6 * 6
    assert mask[3, 26, 26] == 0


# ------------------------------------------------------------ splits / CV
def test_splits_partition_every_repeat():
    pats = [f"A{i:04d}" for i in range(30)] + [f"G{i:04d}" for i in range(20)]
    splits = make_splits(pats, [p[0] for p in pats], n_folds=5, n_repeats=3)
    check_splits(splits, pats)
    for folds in splits["repeats"]:
        for fold in folds:                             # stratified: both classes per fold
            assert {p[0] for p in fold} == {"A", "G"}


def test_nested_cv_has_no_feature_selection_leakage():
    """With pure-noise features a leaky pipeline scores far above 0.5."""
    rng = np.random.default_rng(0)
    pats = [f"P{i:04d}" for i in range(80)]
    y = pd.Series(np.r_[np.zeros(40, int), np.ones(40, int)], index=pats)
    X = pd.DataFrame(rng.normal(size=(80, 400)), index=pats)
    splits = make_splits(pats, y.astype(str).tolist(), n_folds=5, n_repeats=2)
    res = run_nested_cv(X, y, splits, "logreg", n_classes=2)
    score = auc(y.to_numpy(), res["probs_mean"])
    assert 0.3 < score < 0.7, score


# ------------------------------------------------------------ metrics
def test_bootstrap_ci_perfect_and_random():
    y = np.r_[np.zeros(30, int), np.ones(30, int)]
    perfect = np.c_[1 - y, y].astype(float)
    ci = bootstrap_ci(y, perfect, auc, n_boot=200)
    assert ci["estimate"] == ci["ci_low"] == ci["ci_high"] == 1.0
    rng = np.random.default_rng(1)
    p = rng.random(60)
    ci = bootstrap_ci(y, np.c_[1 - p, p], auc, n_boot=500)
    assert ci["ci_low"] < 0.5 < ci["ci_high"]


def test_paired_difference_of_identical_models_is_zero():
    rng = np.random.default_rng(2)
    y = np.r_[np.zeros(30, int), np.ones(30, int)]
    p = rng.random(60)
    prob = np.c_[1 - p, p]
    d = paired_bootstrap_difference(y, prob, prob, n_boot=200)
    assert d["difference"] == 0.0 and d["p_value"] == 1.0


# ------------------------------------------------------------ cohort end to end
@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    out = tmp_path_factory.mktemp("raw")
    truth = generate(out, {"A": 2, "B": 1}, size=64, n_slices=16, seed=3)
    return out, truth


def test_build_patient_on_synthetic_tcia_layout(synthetic, tmp_path):
    raw, truth = synthetic
    anns = load_annotations(raw / "Annotation")
    assert set(anns) == set(truth)
    records = index_dicoms(raw / "Lung-PET-CT-Dx", set(truth))
    by_sop = {r["SOPInstanceUID"]: r for r in records}
    by_series = defaultdict(list)
    for r in records:
        by_series[r["SeriesInstanceUID"]].append(r)

    for pid in truth:
        row = build_patient(pid, anns[pid], by_sop, by_series, tmp_path)
        assert row["status"] == "ok", row
        assert row["label_consistent"]
        assert row["n_used_slices"] == len(anns[pid])
        d = np.load(row["crop_path"])
        assert list(d["spacing"]) == [1.0, 1.0, 1.0]
        assert d["tumour"].sum() > 0
        assert (d["tumour"] <= d["box"]).all()          # tumour lies inside the box
        # the tumour is soft tissue / part-solid, clearly denser than lung
        assert d["hu"][d["tumour"] > 0].mean() > -500


def test_split_acquisitions_separates_phases():
    from lunghist.dicom_io import split_acquisitions
    recs = []
    for acq in (1, 2):
        for k in range(5):
            recs.append({"SOPInstanceUID": f"{acq}.{k}", "ImageType": ["ORIGINAL", "PRIMARY", "AXIAL"],
                         "ImagePositionPatient": [0, 0, k * 5.0], "AcquisitionNumber": acq,
                         "InstanceNumber": acq * 10 + k})
    groups = split_acquisitions(recs)
    assert len(groups) == 2 and all(len(g) == 5 for g in groups)
    for g in groups:
        assert len({r["ImagePositionPatient"][2] for r in g}) == 5
    # same AcquisitionNumber: fall back to instance order
    for r in recs:
        r["AcquisitionNumber"] = 1
    groups = split_acquisitions(recs)
    assert [sorted(r["SOPInstanceUID"][0] for r in g) for g in groups] == [["1"] * 5, ["2"] * 5]
