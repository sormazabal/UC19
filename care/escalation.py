"""Generate HCP escalation brief as Markdown.

Used by both the CLI (--brief) and the Streamlit download button.
"""
from __future__ import annotations

from datetime import datetime


_LEVEL_LABEL = {
    "EMERGENCY": "EMERGENCY",
    "URGENT": "URGENT",
    "FLAG": "FLAG",
    "OK": "OK",
}


def to_markdown(
    patient_id: str,
    triage,
    conversation_turn,
    adherence_metrics: dict,
    next_best_action: str,
    uplift_scores: dict,
    care_plan=None,
    cohort_dp_adherence: float | None = None,
) -> str:
    """Assemble full HCP escalation brief as a Markdown string."""
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    level = triage.level
    label = _LEVEL_LABEL.get(level, level)

    L: list[str] = []
    L.append(f"# UC19 HCP Escalation Brief — Patient `{patient_id}`")
    L.append(f"_Generated {now}_")
    L.append("")

    L.append(f"## Triage: {label}")
    if triage.reasons:
        for r in triage.reasons:
            L.append(f"- {r}")
    else:
        L.append("- No safety flags detected.")
    L.append("")

    if triage.hcp_alert:
        L.append("> **Action required:** Review patient contact and confirm follow-up.")
        L.append("")
        if triage.patient_actions:
            L.append("**Prescribed patient actions:**")
            for a in triage.patient_actions:
                L.append(f"- {a}")
            L.append("")

    L.append("## Adherence Metrics")
    adh30 = adherence_metrics.get("adherence_rate_30d")
    adh7 = adherence_metrics.get("adherence_rate_7d")
    streak = adherence_metrics.get("missed_dose_streak", 0)
    L.append(f"- 30-day adherence: **{adh30:.0%}**" if adh30 is not None else "- 30-day adherence: N/A")
    L.append(f"- 7-day adherence: **{adh7:.0%}**" if adh7 is not None else "- 7-day adherence: N/A")
    L.append(f"- Current missed-dose streak: **{streak}**")
    L.append("")

    if cohort_dp_adherence is not None:
        L.append("## Cohort Context (differential privacy, ε=1.0)")
        L.append(f"- DP-released cohort 30-day adherence mean: **{cohort_dp_adherence:.0%}**")
        L.append("- _Released with OpenDP Laplace mechanism; individual values are not disclosed._")
        L.append("")

    from care.interventions import describe as _desc_arm

    def _arm_label(arm: str) -> str:
        try:
            return _desc_arm(arm)["name"]
        except Exception:
            return arm

    recommended_label = (
        _arm_label(next_best_action) if next_best_action != "none" else "No intervention (patient appears adherent)"
    )
    L.append("## Next-Best Intervention (Causal Uplift)")
    L.append(f"- Recommended: **{recommended_label}**")
    if uplift_scores:
        L.append("- Estimated benefit per intervention (CATE = added probability of adherence vs. no contact):")
        for arm, score in sorted(uplift_scores.items(), key=lambda x: -x[1]):
            direction = "benefit" if score > 0 else "no benefit / potential harm"
            L.append(f"  - {_arm_label(arm)}: {score:+.3f} ({direction})")
    else:
        L.append("- _(Uplift model unavailable — run scripts/generate_patients.py first)_")
    L.append("")

    if conversation_turn.detected_concerns:
        L.append("## Detected Concerns (from patient message)")
        for c in conversation_turn.detected_concerns:
            L.append(f"- {c}")
        L.append("")

    if care_plan:
        L.append("## Care Plan Summary")
        L.append(f"- Indication: {care_plan.indication}")
        for m in care_plan.medications:
            L.append(f"- {m.name} {m.dose} {m.frequency}")
        L.append(f"- HCP: {care_plan.hcp_name} | {care_plan.hcp_phone}")
        L.append(f"- Next visit: {care_plan.next_visit}")
        L.append("")

    L.append("---")

    return "\n".join(L)
