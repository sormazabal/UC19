"""Causal uplift engine: next-best intervention per patient.

Implementation: sklearn T-learner (per-arm CATE estimation).
  - For each arm, fit mu0 (control outcome model) and mu1_arm (treated outcome model).
  - CATE(x, arm) = mu1_arm(x) - mu0(x)
  - Recommend argmax-CATE arm, or 'none' if all CATEs <= threshold.

Confidence intervals: forest-spread method. Per-tree predictions give a
distribution; CI = mean +/- 1.96 * sqrt(Var(mu1_trees) + Var(mu0_trees)).
# ponytail: forest-spread CI is conservative (trees are correlated); calibrated
# CIs need econml.metalearners.XLearner with BootstrapInference (requires
# Python <3.10 -- blocked on 3.11 today) or causalml's UpliftRandomForest.

Known bias: sklearn T-learner can exhibit arm-mean bleed on observational data
when arm assignment is correlated with baseline covariates. The null-panel test
confirms the model predicts CATE ~0 under a DGP with no true treatment effect.
# ponytail: production fix is EconML XLearner or propensity-weighted T-learner
# (inverse probability weighting on arm assignment). Requires real RWD + DoWhy
# refutation; unnecessary on the synthetic panel where assignment is random.

Production swap-ins (documented, not installed by default):
  - CausalML: UpliftRandomForestClassifier (pip install causalml)
  - EconML:   TLearner / SLearner / XLearner (pip install econml; requires Python <3.10)
  - DoWhy:    Causal refutation / falsification (pip install dowhy)

Cleanlab (Phase 2): noisy-label detection on the synthetic panel
  before retraining to improve CATE precision.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from care.interventions import ARMS

FEATURE_COLS = [
    "age",
    "regimen_complexity",   # 1–4
    "prior_adherence_30d",  # 0.0–1.0
    "side_effect_score",    # 0.0–1.0
    "engagement_score",     # 0.0–1.0
]

_PANEL_PATH = Path(__file__).parent.parent / "data" / "synthetic_panel.csv"
_MIN_ARM_SAMPLES = 5


class TLearnerUplift:
    """Per-arm T-learner: one (mu0, mu1) pair per intervention arm.

    mu0 is trained on control patients (intervention='none').
    mu1_arm is trained on patients assigned to that arm.
    CATE = P(outcome=1 | arm, x) - P(outcome=1 | control, x)
    """

    def __init__(self) -> None:
        self._mu0: RandomForestClassifier | None = None
        self._mu1: dict[str, RandomForestClassifier] = {}
        self._scaler = StandardScaler()
        self._trained = False

    def train(self, df: pd.DataFrame) -> None:
        """Train on synthetic panel DataFrame with columns in FEATURE_COLS + ['intervention', 'outcome']."""
        X = df[FEATURE_COLS].values.astype(float)
        Xs = self._scaler.fit_transform(X)

        control_mask = df["intervention"] == "none"
        if control_mask.sum() < _MIN_ARM_SAMPLES:
            raise ValueError(f"Need >={_MIN_ARM_SAMPLES} control samples; got {control_mask.sum()}")

        self._mu0 = RandomForestClassifier(n_estimators=100, random_state=42)
        self._mu0.fit(Xs[control_mask], df.loc[control_mask, "outcome"])

        for arm in ARMS:
            mask = df["intervention"] == arm
            if mask.sum() < _MIN_ARM_SAMPLES:
                warnings.warn(f"Arm '{arm}' has only {mask.sum()} samples; skipping.")
                continue
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
            clf.fit(Xs[mask], df.loc[mask, "outcome"])
            self._mu1[arm] = clf

        self._trained = True

    def score(self, features: dict[str, float]) -> dict[str, float]:
        """Return CATE per arm for a single patient feature vector."""
        if not self._trained:
            raise RuntimeError("Model not trained. Call train() first.")
        x = np.array([[features[c] for c in FEATURE_COLS]], dtype=float)
        xs = self._scaler.transform(x)
        p0 = self._mu0.predict_proba(xs)[0, 1]
        return {arm: clf.predict_proba(xs)[0, 1] - p0 for arm, clf in self._mu1.items()}

    def score_ci(
        self, features: dict[str, float], z: float = 1.96
    ) -> dict[str, dict[str, float]]:
        """Return CATE with 95% CI per arm using forest-spread uncertainty.

        Returns {arm: {"cate": float, "lo": float, "hi": float, "se": float}}.
        CI = cate +/- z * sqrt(Var(mu1_trees) + Var(mu0_trees)).
        Straddling-zero CIs indicate the estimate is noise.
        """
        if not self._trained:
            raise RuntimeError("Model not trained. Call train() first.")
        x = np.array([[features[c] for c in FEATURE_COLS]], dtype=float)
        xs = self._scaler.transform(x)
        mu0_trees = np.array([t.predict_proba(xs)[0, 1] for t in self._mu0.estimators_])
        result = {}
        for arm, clf in self._mu1.items():
            mu1_trees = np.array([t.predict_proba(xs)[0, 1] for t in clf.estimators_])
            cate = float(mu1_trees.mean() - mu0_trees.mean())
            se = float(np.sqrt(mu1_trees.var() + mu0_trees.var()))
            result[arm] = {"cate": cate, "lo": cate - z * se, "hi": cate + z * se, "se": se}
        return result

    def next_best_action(
        self, features: dict[str, float], threshold: float = 0.0
    ) -> tuple[str, dict[str, float]]:
        """Return (best_arm, scores_dict). Returns 'none' if all CATEs <= threshold."""
        scores = self.score(features)
        if not scores:
            return "none", {}
        best_arm = max(scores, key=scores.__getitem__)
        if scores[best_arm] <= threshold:
            return "none", scores
        return best_arm, scores


# ── singleton model (lazy-init) ───────────────────────────────────────────────

_model: TLearnerUplift | None = None


def _load_panel() -> pd.DataFrame:
    if not _PANEL_PATH.exists():
        raise FileNotFoundError(
            f"Synthetic panel not found at {_PANEL_PATH}. "
            "Run: python scripts/generate_patients.py"
        )
    return pd.read_csv(_PANEL_PATH)


def get_model() -> TLearnerUplift:
    """Return the singleton trained uplift model (lazy-loads and trains on first call)."""
    global _model
    if _model is None:
        df = _load_panel()
        _model = TLearnerUplift()
        _model.train(df)
    return _model


def score_patient(features: dict[str, float]) -> dict[str, float]:
    return get_model().score(features)


def score_patient_ci(features: dict[str, float]) -> dict[str, dict[str, float]]:
    return get_model().score_ci(features)


def next_best_action(
    features: dict[str, float], threshold: float = 0.0
) -> tuple[str, dict[str, float]]:
    return get_model().next_best_action(features, threshold)


def reset_model() -> None:
    """Force re-training on next call (useful for tests)."""
    global _model
    _model = None
