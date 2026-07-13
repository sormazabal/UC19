"""Qini curve backtest: does causal targeting beat random contact?

Trains uplift model on a large synthetic panel (1000/arm), evaluates on a
fresh holdout (500/arm). Focuses on hcp_check_in vs none (strongest HTE --
side_effect_score drives 0.22 average uplift, learnable signal).

Qini metric (Radcliffe 2007):
  - Score ALL holdout patients (treated + control) by predicted CATE.
  - Sort descending. Walk down: accumulate treated responders minus scaled
    control responders. Curve above the random diagonal = targeting adds value.
  - Random diagonal = linear from 0 to Qini(all) in expectation.
  - AUUC = area between model curve and random diagonal. Positive = model wins.

Baselines:
  - S-learner: single RF trained on FEATURE_COLS + binary treated flag.
    CATE proxy = predict(treated=1) - predict(treated=0). Canonical weak
    baseline -- ignores heterogeneity signal, conflates selection and effect.

Run from UC19/ directory:
    python scripts/evaluate_uplift.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from care.uplift import TLearnerUplift, FEATURE_COLS


class SLearnerBaseline:
    """S-learner: one RF on all data with treatment as a feature."""

    def __init__(self) -> None:
        self._clf: RandomForestClassifier | None = None

    def train(self, df: pd.DataFrame, treated_arm: str) -> None:
        X = df[FEATURE_COLS].copy()
        X["treated"] = (df["intervention"] == treated_arm).astype(int)
        self._clf = RandomForestClassifier(n_estimators=100, random_state=42)
        self._clf.fit(X.values, df["outcome"].values)

    def cate(self, df: pd.DataFrame) -> np.ndarray:
        X0 = df[FEATURE_COLS].copy()
        X0["treated"] = 0
        X1 = df[FEATURE_COLS].copy()
        X1["treated"] = 1
        p0 = self._clf.predict_proba(X0.values)[:, 1]
        p1 = self._clf.predict_proba(X1.values)[:, 1]
        return p1 - p0

_OUT_PNG = Path(__file__).parent.parent / "data" / "qini_curve.png"
_OUT_CSV = Path(__file__).parent.parent / "data" / "qini_curve.csv"

_ARM = "hcp_check_in"
_CONTROL = "none"
_N_TRAIN = 1000
_N_HOLDOUT = 500
_K_FRACS = [0.1, 0.2, 0.3, 0.5]
_ARMS_ALL = ["none", "reminder_call", "education_message", "hcp_check_in", "peer_support"]


def _generate_panel(n_per_arm: int, seed: int) -> pd.DataFrame:
    """Synthetic panel using the same DGP as generate_patients.py."""
    from scripts.generate_patients import _outcome_prob

    rng = np.random.default_rng(seed)
    rows = []
    for arm in _ARMS_ALL:
        for _ in range(n_per_arm):
            age = float(np.clip(rng.normal(45, 14), 18, 80))
            complexity = int(rng.choice([1, 2, 3, 4], p=[0.3, 0.4, 0.2, 0.1]))
            adh = float(np.clip(rng.beta(7, 3), 0.0, 1.0))
            sfx = float(np.clip(rng.beta(2, 6), 0.0, 1.0))
            eng = float(np.clip(rng.beta(4, 4), 0.0, 1.0))
            features = dict(
                age=age, regimen_complexity=complexity,
                prior_adherence_30d=adh, side_effect_score=sfx, engagement_score=eng,
            )
            p = _outcome_prob(features, arm)
            rows.append({"intervention": arm, "outcome": int(rng.random() < p), **features})
    return pd.DataFrame(rows)


def _qini_curve(
    df: pd.DataFrame, cate_col: str
) -> tuple[np.ndarray, np.ndarray, float]:
    """Proper Qini curve (Radcliffe 2007) on mixed treated+control population.

    Sort all patients by predicted CATE descending.
    Qini(k) = cumulative treated responders - cumulative control responders * (n_t / n_c).
    Random diagonal = linear from 0 to Qini(n).
    AUUC = area between Qini curve and random diagonal.
    """
    df = df.sort_values(cate_col, ascending=False).reset_index(drop=True)
    n = len(df)
    n_t = int((df["intervention"] == _ARM).sum())
    n_c = int((df["intervention"] == _CONTROL).sum())
    scale = n_t / max(n_c, 1)

    fracs = [0.0]
    qini = [0.0]
    r_t, r_c = 0, 0
    for _, row in df.iterrows():
        if row["intervention"] == _ARM:
            r_t += int(row["outcome"])
        else:
            r_c += int(row["outcome"])
        fracs.append(len(fracs) / n)
        qini.append(r_t - r_c * scale)

    fracs_arr = np.array(fracs)
    qini_arr = np.array(qini)

    # Random diagonal: expected Qini under random ordering
    # E[Qini(k)] = (k/n) * (n_t * treated_rate - n_c * control_rate * scale)
    #            = (k/n) * n_t * (treated_rate - control_rate)
    rand_diag = np.linspace(0.0, float(qini_arr[-1]), len(fracs_arr))

    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    auuc = float(_trapz(qini_arr - rand_diag, fracs_arr))
    return fracs_arr, qini_arr, rand_diag, auuc


def run_backtest() -> None:
    train_df = _generate_panel(_N_TRAIN, seed=10)

    model = TLearnerUplift()
    model.train(train_df)

    # S-learner trained on same data (hcp_check_in + control rows only)
    slearner_train = train_df[train_df["intervention"].isin([_ARM, _CONTROL])].copy()
    slearner = SLearnerBaseline()
    slearner.train(slearner_train, _ARM)

    print(f"Trained on {len(train_df)} rows ({_N_TRAIN}/arm).")

    holdout_all = _generate_panel(_N_HOLDOUT, seed=20)
    holdout = holdout_all[holdout_all["intervention"].isin([_ARM, _CONTROL])].copy()

    holdout["cate_hat"] = holdout[FEATURE_COLS].apply(
        lambda row: model.score(row.to_dict()).get(_ARM, 0.0), axis=1
    )
    holdout["cate_slearner"] = slearner.cate(holdout)
    holdout["cate_random"] = np.random.default_rng(0).uniform(-0.01, 0.01, len(holdout))

    treated = holdout[holdout["intervention"] == _ARM]
    control = holdout[holdout["intervention"] == _CONTROL]
    cate_sfx_corr = float(treated[["cate_hat", "side_effect_score"]].corr().iloc[0, 1])
    cate_sfx_corr_s = float(
        holdout[holdout["intervention"] == _ARM][["cate_slearner", "side_effect_score"]]
        .corr().iloc[0, 1]
    )

    fracs_m, qini_m, diag_m, auuc_m = _qini_curve(holdout, "cate_hat")
    fracs_s, qini_s, diag_s, auuc_s = _qini_curve(holdout, "cate_slearner")
    fracs_r, qini_r, diag_r, auuc_r = _qini_curve(holdout, "cate_random")

    print(f"\nQini backtest: {_ARM} vs {_CONTROL}")
    print(f"  Holdout: {len(treated)} treated, {len(control)} control")
    print(f"  Control rate: {control['outcome'].mean():.3f}  "
          f"Treated rate: {treated['outcome'].mean():.3f}")
    print(f"  CATE corr(sfx): T-learner={cate_sfx_corr:.3f}  S-learner={cate_sfx_corr_s:.3f}")
    print(f"\n  AUUC T-learner = {auuc_m:.3f}")
    print(f"  AUUC S-learner = {auuc_s:.3f}")
    print(f"  AUUC random    = {auuc_r:.3f}")
    print(f"\n  Qini lift at k% over random diagonal (T-learner | S-learner):")
    for k in _K_FRACS:
        idx_m = min(int(k * len(fracs_m)), len(qini_m) - 1)
        idx_s = min(int(k * len(fracs_s)), len(qini_s) - 1)
        lift_m = qini_m[idx_m] - diag_m[idx_m]
        lift_s = qini_s[idx_s] - diag_s[idx_s]
        print(f"    @{int(k*100):2d}%  T-learner={lift_m:+.2f}  S-learner={lift_s:+.2f}")

    _OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "frac": fracs_m,
        "qini_tlearner": qini_m,
        "qini_slearner": np.interp(fracs_m, fracs_s, qini_s),
        "qini_diagonal": diag_m,
        "qini_random": np.interp(fracs_m, fracs_r, qini_r),
    }).to_csv(_OUT_CSV, index=False)
    print(f"\n  Curve data -> {_OUT_CSV}")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fracs_m, qini_m, label=f"T-learner (model)  AUUC={auuc_m:.2f}",
            linewidth=2, color="steelblue")
    ax.plot(fracs_s, qini_s, label=f"S-learner (baseline)  AUUC={auuc_s:.2f}",
            linewidth=1.8, color="darkorange", linestyle="-.")
    ax.plot(fracs_m, diag_m, "--", color="gray",
            label="Random targeting", linewidth=1.5)
    above = qini_m >= diag_m
    ax.fill_between(fracs_m, diag_m, qini_m, where=above,
                    alpha=0.15, color="green", label="T-learner gain over random")
    ax.set_xlabel("Fraction of population ranked")
    ax.set_ylabel("Qini value (incremental uplift)")
    ax.set_title(f"Qini Curve: {_ARM} vs {_CONTROL}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(_OUT_PNG, dpi=150)
    print(f"  Plot         -> {_OUT_PNG}")

    assert auuc_m >= auuc_s, (
        f"T-learner AUUC ({auuc_m:.3f}) < S-learner AUUC ({auuc_s:.3f})"
    )
    assert auuc_m >= auuc_r, (
        f"T-learner AUUC ({auuc_m:.3f}) < random AUUC ({auuc_r:.3f})"
    )
    print("\n  PASS: T-learner beats both S-learner and random contact.")


if __name__ == "__main__":
    run_backtest()
