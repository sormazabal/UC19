"""Differentially-private cohort statistics using OpenDP.

Used to include a DP-released cohort adherence figure in HCP escalation briefs
without revealing exact population data.

Graceful degrade: returns None when opendp is not installed so the brief
omits the section rather than crashing.
"""
from __future__ import annotations

try:
    import opendp.prelude as dp
    _HAS_OPENDP = True
except ImportError:
    _HAS_OPENDP = False


def dp_cohort_adherence_mean(values: list[float], epsilon: float = 1.0) -> float | None:
    """Return a differentially-private mean of adherence values clamped to [0, 1].

    Uses Laplace mechanism via the OpenDP Context API.
    Returns None if opendp is not installed.
    """
    if not _HAS_OPENDP or not values:
        return None

    dp.enable_features("contrib")

    context = dp.Context.compositor(
        data=values,
        privacy_unit=dp.unit_of(contributions=1),
        privacy_loss=dp.loss_of(epsilon=epsilon),
        split_evenly_over=1,
    )

    query = (
        context.query()
        .clamp((0.0, 1.0))
        .resize(len(values))
        .mean()
        .laplace()
    )

    result = float(query.release())
    return max(0.0, min(1.0, result))
