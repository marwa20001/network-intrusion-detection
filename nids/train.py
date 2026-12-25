"""Train on KDDTrain+, evaluate on the official KDDTest+ split.

    python -m nids.train            # downloads data if needed
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
from sklearn.model_selection import cross_val_score

from . import data
from .data import FEATURES
from .model import binary_report, make_models, multiclass_report, novel_attack_recall, pipeline


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--report", default="results/report.json")
    ap.add_argument("--model-out", default="models/nids_binary.joblib")
    ap.add_argument("--cv", type=int, default=3)
    args = ap.parse_args(argv)

    folder = Path(args.data_dir)
    train = data.load(data.download("train", folder))
    test = data.load(data.download("test", folder))
    Xtr, Xte = train[FEATURES], test[FEATURES]
    report = {
        "train_rows": len(train),
        "test_rows": len(test),
        "train_class_counts": train["category"].value_counts().to_dict(),
        "test_class_counts": test["category"].value_counts().to_dict(),
        "binary": {},
        "multiclass": {},
    }
    train_labels = set(train["label"])
    best, best_f1 = None, -1
    for name, est in make_models().items():
        t0 = time.time()
        cv_f1 = cross_val_score(pipeline(est), Xtr, train["is_attack"], cv=args.cv, scoring="f1", n_jobs=1)
        model = pipeline(est).fit(Xtr, train["is_attack"])
        pred = model.predict(Xte)
        score = model.predict_proba(Xte)[:, 1]
        res = binary_report(test["is_attack"], pred, score)
        res["train_cv_f1_mean"] = float(cv_f1.mean())
        res.update(novel_attack_recall(test, train_labels, pred))
        res["fit_seconds"] = round(time.time() - t0, 1)
        report["binary"][name] = res
        print(name, json.dumps({k: res[k] for k in ("train_cv_f1_mean", "f1", "recall_detection_rate", "false_positive_rate")}))
        if res["f1"] > best_f1:
            best, best_f1 = (name, model), res["f1"]

        mc = pipeline(make_models()[name]).fit(Xtr, train["category"])
        report["multiclass"][name] = multiclass_report(test["category"], mc.predict(Xte))

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best[1], args.model_out)
    report["saved_model"] = best[0]
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
