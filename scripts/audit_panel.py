"""Cleanlab label-quality audit on the synthetic patient panel.

Finds rows in data/synthetic_panel.csv where the recorded outcome is likely
mislabeled given the patient features, using cross-validated predicted
probabilities from a RandomForestClassifier.

Run from UC19/ directory:
    python scripts/audit_panel.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict

try:
    from cleanlab.filter import find_label_issues
    _HAS_CLEANLAB = True
except ImportError:
    _HAS_CLEANLAB = False

from care.uplift import FEATURE_COLS

_PANEL = Path(__file__).parent.parent / "data" / "synthetic_panel.csv"
_OUT = Path(__file__).parent.parent / "data" / "panel_label_issues.csv"


def audit() -> None:
    if not _HAS_CLEANLAB:
        print("cleanlab not installed. Run: uv sync --extra label-noise")
        return

    df = pd.read_csv(_PANEL)
    X = df[FEATURE_COLS].values.astype(float)
    y = df["outcome"].values

    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    pred_probs = cross_val_predict(clf, X, y, cv=5, method="predict_proba")

    issue_idx = find_label_issues(labels=y, pred_probs=pred_probs, return_indices_ranked_by="self_confidence")

    print(f"Panel size: {len(df)} rows")
    print(f"Suspected label issues: {len(issue_idx)} ({len(issue_idx)/len(df):.1%})")

    flagged = df.iloc[issue_idx].copy()
    flagged["issue_rank"] = range(len(issue_idx))
    flagged.to_csv(_OUT, index=False)
    print(f"Flagged rows -> {_OUT}")

    if len(issue_idx):
        print("\nTop 5 suspect rows (by self-confidence):")
        print(flagged[["patient_id", "intervention", "outcome", *FEATURE_COLS]].head(5).to_string(index=False))


if __name__ == "__main__":
    audit()
