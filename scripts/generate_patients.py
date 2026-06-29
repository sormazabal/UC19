"""Generate synthetic patient panel with known ground-truth uplift function.

The panel encodes five patient segments, each with a dominant treatment response.
The T-learner in care/uplift.py should recover this structure.

Run from UC19/ directory:
    python scripts/generate_patients.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

N_PER_ARM = 100  # patients per intervention arm
ARMS = ["none", "reminder_call", "education_message", "hcp_check_in", "peer_support"]

_OUT = Path(__file__).parent.parent / "data" / "synthetic_panel.csv"


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(np.clip(x, lo, hi))


def _outcome_prob(features: dict, arm: str) -> float:
    """Ground-truth P(improved adherence | features, arm).

    Encodes four heterogeneous treatment effects:
      reminder_call     -> forgetful patients (low adherence, low engagement, young)
      education_message -> confused patients (complex regimen, low engagement)
      hcp_check_in      -> patients with high side-effect burden
      peer_support      -> isolated patients (low engagement)
      none              -> no uplift (control)
    """
    adh = features["prior_adherence_30d"]
    age = features["age"]
    cmplx = features["regimen_complexity"]
    sfx = features["side_effect_score"]
    eng = features["engagement_score"]

    # Base outcome probability: high-adherence / high-engagement patients do well anyway
    base = adh * 0.55 + eng * 0.25 + 0.10

    uplift = 0.0
    if arm == "reminder_call":
        # Works for forgetful: young, low adherence, low engagement
        uplift = (1.0 - adh) * 0.45 * (1.0 - eng) * 0.40 * max(0.0, 1.0 - age / 75.0)
    elif arm == "education_message":
        # Works for complex regimens + low engagement
        uplift = (cmplx / 4.0) * 0.30 * (1.0 - eng) * 0.35
    elif arm == "hcp_check_in":
        # Works when side-effect burden is high
        uplift = sfx * 0.50
    elif arm == "peer_support":
        # Works for isolated patients (low engagement, moderate adherence)
        uplift = (1.0 - eng) * 0.30 * adh * 0.25

    return _clip(base + uplift)


def generate_panel() -> pd.DataFrame:
    rows: list[dict] = []
    pid = 0

    for arm in ARMS:
        for _ in range(N_PER_ARM):
            pid += 1

            # Realistic epilepsy patient covariate distribution
            age = float(np.clip(RNG.normal(45, 14), 18, 80))
            complexity = int(RNG.choice([1, 2, 3, 4], p=[0.3, 0.4, 0.2, 0.1]))
            adh = _clip(float(RNG.beta(7, 3)))       # skewed high (most are somewhat adherent)
            sfx = _clip(float(RNG.beta(2, 6)))       # skewed low (most tolerate AEDs)
            eng = _clip(float(RNG.beta(4, 4)))       # roughly symmetric

            features = dict(
                age=age,
                regimen_complexity=complexity,
                prior_adherence_30d=adh,
                side_effect_score=sfx,
                engagement_score=eng,
            )
            p = _outcome_prob(features, arm)
            outcome = int(RNG.random() < p)

            rows.append({
                "patient_id": f"P{pid:04d}",
                **{k: round(v, 3) if isinstance(v, float) else v for k, v in features.items()},
                "intervention": arm,
                "outcome": outcome,
            })

    df = pd.DataFrame(rows)
    _OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(_OUT, index=False)
    print(f"Generated {len(df)} patients ({N_PER_ARM} per arm) -> {_OUT}")

    # Quick sanity: average outcome per arm
    print("\nMean outcome by arm (ground truth should show uplift per arm):")
    for arm in ARMS:
        mean = df.loc[df["intervention"] == arm, "outcome"].mean()
        print(f"  {arm:25s}  {mean:.3f}")
    return df


if __name__ == "__main__":
    generate_panel()
