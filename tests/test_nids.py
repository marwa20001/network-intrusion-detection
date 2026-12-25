import numpy as np
import pandas as pd
import pytest

from nids.data import CATEGORY, CLASSES, COLUMNS, FEATURES, load
from nids.detect import score
from nids.model import binary_report, make_models, multiclass_report, novel_attack_recall, pipeline


def fake_records(n=600, seed=0):
    """Connections in NSL-KDD format: SYN-flood-like attacks vs normal web traffic."""
    rng = np.random.default_rng(seed)
    attack = rng.random(n) < 0.4
    df = pd.DataFrame(0.0, index=range(n), columns=COLUMNS[:-2])
    df["protocol_type"] = "tcp"
    df["service"] = np.where(attack, rng.choice(["private", "http"], n), "http")
    df["flag"] = np.where(attack, "S0", "SF")
    df["src_bytes"] = np.where(attack, 0, rng.integers(200, 5000, n))
    df["count"] = np.where(attack, rng.integers(100, 500, n), rng.integers(1, 20, n))
    df["serror_rate"] = np.where(attack, 1.0, 0.0)
    df["logged_in"] = np.where(attack, 0, 1)
    df["label"] = np.where(attack, "neptune", "normal")
    df["difficulty"] = 21
    return df


def test_taxonomy_covers_five_classes():
    assert set(CATEGORY.values()) == set(CLASSES)
    assert len(FEATURES) == 41


def test_load_maps_categories(tmp_path):
    p = tmp_path / "k.txt"
    fake_records(20).to_csv(p, header=False, index=False)
    df = load(p)
    assert set(df["category"]) <= {"normal", "DoS"}
    assert df["is_attack"].sum() == (df["label"] == "neptune").sum()


def test_load_rejects_unknown_labels(tmp_path):
    df = fake_records(5)
    df.loc[0, "label"] = "alien_attack"
    p = tmp_path / "k.txt"
    df.to_csv(p, header=False, index=False)
    with pytest.raises(ValueError):
        load(p)


@pytest.mark.parametrize("name", ["logistic_regression", "random_forest", "gradient_boosting"])
def test_models_separate_flood_from_normal(name):
    df = fake_records()
    y = (df["label"] != "normal").astype(int)
    m = pipeline(make_models()[name]).fit(df[FEATURES], y)
    rep = binary_report(y, m.predict(df[FEATURES]), m.predict_proba(df[FEATURES])[:, 1])
    assert rep["f1"] > 0.95 and rep["false_positive_rate"] < 0.05


def test_unseen_service_category_is_handled():
    df = fake_records()
    y = (df["label"] != "normal").astype(int)
    m = pipeline(make_models()["random_forest"]).fit(df[FEATURES], y)
    new = df.head(3).copy()
    new["service"] = "gopher"  # never seen in training
    assert m.predict(new[FEATURES]).shape == (3,)


def test_novel_attack_recall():
    test = pd.DataFrame({"label": ["normal", "neptune", "mscan", "mscan"], "is_attack": [0, 1, 1, 1]})
    res = novel_attack_recall(test, {"normal", "neptune"}, [0, 1, 1, 0])
    assert res["novel_attack_types"] == ["mscan"]
    assert res["detection_rate_novel"] == 0.5 and res["detection_rate_known"] == 1.0


def test_multiclass_report_shape():
    rep = multiclass_report(["normal", "DoS", "DoS"], ["normal", "DoS", "normal"])
    assert rep["per_class_recall"]["DoS"] == 0.5
    assert len(rep["confusion_matrix"]["matrix"]) == 5


def test_detect_score():
    df = fake_records()
    y = (df["label"] != "normal").astype(int)
    m = pipeline(make_models()["logistic_regression"]).fit(df[FEATURES], y)
    out = score(m, df[FEATURES])
    assert out["alert"].sum() == pytest.approx(y.sum(), abs=5)
    with pytest.raises(ValueError):
        score(m, df[FEATURES].drop(columns=["flag"]))
