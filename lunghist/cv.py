"""Patient-level repeated, stratified, nested cross-validation.

Folds are defined once over ALL patients (stratified by histology code) and
saved to splits.json, so every model in every stage (radiomics now, deep
learning later) is evaluated on exactly the same patient partitions. Each
task simply drops the patients it excludes.

All preprocessing (imputation, feature filtering, scaling, feature selection)
lives inside the sklearn Pipeline and is therefore fitted on the training
folds only.
"""

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ----------------------------------------------------------------- splits
def make_splits(patients: List[str], strata: List[str], n_folds: int = 5,
                n_repeats: int = 5, seed: int = 42) -> Dict:
    patients = np.asarray(patients)
    strata = np.asarray(strata)
    # A stratum smaller than n_folds cannot be spread over all folds; sklearn
    # warns and still assigns its patients, which is what we want here.
    repeats = []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed + r)
        folds = [sorted(patients[test].tolist()) for _, test in skf.split(patients, strata)]
        repeats.append(folds)
    return {"n_folds": n_folds, "n_repeats": n_repeats, "seed": seed,
            "stratified_by": "histology_code", "repeats": repeats}


def save_splits(splits: Dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=1))


def load_splits(path: Path) -> Dict:
    return json.loads(path.read_text())


def check_splits(splits: Dict, patients: List[str]):
    """Every patient appears in exactly one test fold per repeat."""
    want = sorted(patients)
    for r, folds in enumerate(splits["repeats"]):
        flat = sorted(p for fold in folds for p in fold)
        if flat != want:
            raise ValueError(f"repeat {r}: folds do not partition the cohort")


# ----------------------------------------------------------------- models
class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop features whose |Pearson r| with an earlier kept feature > threshold."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        corr = np.abs(np.corrcoef(X, rowvar=False)) if X.shape[1] > 1 else np.ones((1, 1))
        corr = np.nan_to_num(corr)
        keep = []
        for j in range(X.shape[1]):
            if all(corr[j, k] <= self.threshold for k in keep):
                keep.append(j)
        self.keep_ = np.asarray(keep, dtype=int)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]


class SafeSelectKBest(SelectKBest):
    """SelectKBest that caps k at the number of available features."""

    def fit(self, X, y):
        self.k = min(self.k, X.shape[1]) if self.k != "all" else "all"
        return super().fit(X, y)


def build_model(name: str, seed: int = 0):
    """Return (pipeline, param_grid)."""
    pre = [
        ("impute", SimpleImputer(strategy="median")),
        ("variance", VarianceThreshold(1e-8)),
        ("decorrelate", CorrelationFilter(0.95)),
        ("scale", StandardScaler()),
        ("select", SafeSelectKBest(f_classif, k=20)),
    ]
    if name == "logreg":
        clf = LogisticRegression(class_weight="balanced", max_iter=5000)
        grid = {"select__k": [10, 20, 50], "clf__C": [0.01, 0.1, 1.0, 10.0]}
    elif name == "random_forest":
        clf = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                     random_state=seed, n_jobs=-1)
        grid = {"select__k": [20, 50], "clf__min_samples_leaf": [1, 5],
                "clf__max_features": ["sqrt", 0.3]}
    elif name == "gradient_boosting":
        clf = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)
        grid = {"select__k": [20, 50], "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [2, 3]}
    else:
        raise ValueError(f"unknown model {name}")
    return Pipeline(pre + [("clf", clf)]), grid


# ----------------------------------------------------------------- nested CV
def run_nested_cv(X: pd.DataFrame, y: pd.Series, splits: Dict, model_name: str,
                  n_classes: int, inner_folds: int = 3, seed: int = 0) -> Dict:
    """
    X, y are indexed by patient (only the patients of this task).

    Returns out-of-fold probabilities for every repeat, their average over
    repeats, and the hyper-parameters chosen in each outer fold.
    """
    patients = X.index.to_numpy()
    pos = {p: i for i, p in enumerate(patients)}
    scoring = "roc_auc" if n_classes == 2 else "roc_auc_ovr"
    probs = np.full((splits["n_repeats"], len(patients), n_classes), np.nan)
    chosen = []

    for r, folds in enumerate(splits["repeats"]):
        for f, test_patients in enumerate(folds):
            test_idx = np.array([pos[p] for p in test_patients if p in pos], dtype=int)
            if len(test_idx) == 0:
                continue
            train_mask = np.ones(len(patients), dtype=bool)
            train_mask[test_idx] = False
            X_tr, y_tr = X.iloc[train_mask], y.iloc[train_mask]

            pipe, grid = build_model(model_name, seed=seed)
            n_inner = min(inner_folds, int(np.bincount(y_tr).min()))
            search = GridSearchCV(
                pipe, grid, scoring=scoring, n_jobs=-1, refit=True,
                cv=StratifiedKFold(n_splits=max(2, n_inner), shuffle=True,
                                   random_state=seed + 1000 * r + f),
            )
            search.fit(X_tr, y_tr)
            probs[r, test_idx] = search.predict_proba(X.iloc[test_idx])
            chosen.append({"repeat": r, "fold": f, "inner_auc": float(search.best_score_),
                           **{k: (v if isinstance(v, (int, float, str)) else str(v))
                              for k, v in search.best_params_.items()}})

    if np.isnan(probs).any():
        raise RuntimeError("some patients received no out-of-fold prediction")
    return {"patients": patients.tolist(), "probs_per_repeat": probs,
            "probs_mean": probs.mean(axis=0), "chosen_params": chosen}
