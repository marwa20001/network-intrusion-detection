"""Feature pipeline, models and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import CATEGORICAL, CLASSES, NUMERIC

HEAVY_TAILED = ["duration", "src_bytes", "dst_bytes", "count", "srv_count",
                "dst_host_count", "dst_host_srv_count", "hot", "num_compromised", "num_root"]


def preprocessor() -> ColumnTransformer:
    light = [c for c in NUMERIC if c not in HEAVY_TAILED]
    log_scale = Pipeline([("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler())])
    return ColumnTransformer(
        [
            ("log", log_scale, HEAVY_TAILED),
            ("num", StandardScaler(), light),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )


def make_models(seed: int = 0) -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, class_weight="balanced_subsample",
            random_state=seed,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, class_weight="balanced", random_state=seed
        ),
    }


def pipeline(estimator) -> Pipeline:
    return Pipeline([("prep", preprocessor()), ("clf", estimator)])


def binary_report(y_true, y_pred, score) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float((tp + tn) / len(y_true)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_detection_rate": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "roc_auc": float(roc_auc_score(y_true, score)),
    }


def multiclass_report(y_true, y_pred) -> dict:
    rep = classification_report(y_true, y_pred, labels=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return {
        "per_class_recall": {c: float(rep[c]["recall"]) for c in CLASSES},
        "per_class_precision": {c: float(rep[c]["precision"]) for c in CLASSES},
        "macro_f1": float(rep["macro avg"]["f1-score"]),
        "confusion_matrix": {"labels": CLASSES, "matrix": cm.tolist()},
    }


def novel_attack_recall(test: pd.DataFrame, train_labels: set, y_pred) -> dict:
    """Detection rate on attack types present in test but absent from training."""
    novel = test["is_attack"].eq(1) & ~test["label"].isin(train_labels)
    known = test["is_attack"].eq(1) & test["label"].isin(train_labels)
    y_pred = np.asarray(y_pred)
    return {
        "novel_attack_records": int(novel.sum()),
        "novel_attack_types": sorted(test.loc[novel, "label"].unique().tolist()),
        "detection_rate_novel": float(y_pred[novel.to_numpy()].mean()) if novel.any() else float("nan"),
        "detection_rate_known": float(y_pred[known.to_numpy()].mean()) if known.any() else float("nan"),
    }
