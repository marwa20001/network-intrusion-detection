"""Score connection records with a trained model.

    python -m nids.detect connections.csv --model models/nids_binary.joblib

The input CSV needs the 41 NSL-KDD feature columns (header row required).
Prints one line per alert and a summary.
"""

from __future__ import annotations

import argparse

import joblib
import pandas as pd

from .data import FEATURES


def score(model, df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    missing = set(FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)[:5]}...")
    out = df.copy()
    out["attack_probability"] = model.predict_proba(df[FEATURES])[:, 1]
    out["alert"] = out["attack_probability"] >= threshold
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--model", default="models/nids_binary.joblib")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args(argv)
    scored = score(joblib.load(args.model), pd.read_csv(args.csv), args.threshold)
    alerts = scored[scored["alert"]]
    for i, r in alerts.iterrows():
        print(f"ALERT row={i} p={r.attack_probability:.3f} proto={r.protocol_type} service={r.service} flag={r.flag}")
    print(f"{len(alerts)} alerts out of {len(scored)} connections")


if __name__ == "__main__":
    main()
