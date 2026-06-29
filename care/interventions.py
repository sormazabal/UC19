"""Intervention catalog for UC19 care agent."""
from __future__ import annotations

INTERVENTION_CATALOG: dict[str, dict] = {
    "reminder_call": {
        "name": "Personalized Dose Reminder",
        "description": "Automated or nurse-led call/SMS 30 minutes before scheduled dose.",
        "channel": "phone / SMS",
        "cost_tier": "low",
        "best_for": "Forgetful patients with low engagement and inconsistent schedules",
    },
    "education_message": {
        "name": "Educational Content",
        "description": "Seizure diary tips, AED adherence importance, and FAQ via app or email.",
        "channel": "in-app / email",
        "cost_tier": "very_low",
        "best_for": "Patients with complex regimens who need to understand their treatment",
    },
    "hcp_check_in": {
        "name": "HCP Check-in Request",
        "description": "Brief scheduled call with prescribing neurologist to discuss concerns.",
        "channel": "patient portal",
        "cost_tier": "high",
        "best_for": "Patients experiencing side effects that drive non-adherence",
    },
    "peer_support": {
        "name": "Peer Support Connection",
        "description": "Connect with an Epilepsy Foundation peer mentor for lived-experience support.",
        "channel": "app / phone",
        "cost_tier": "medium",
        "best_for": "Isolated patients who benefit from social reinforcement",
    },
    "none": {
        "name": "No Contact",
        "description": "Patient is adherent and engaged; proactive contact not indicated.",
        "channel": "—",
        "cost_tier": "zero",
        "best_for": "Already-adherent patients — avoid notification fatigue",
    },
}

ARMS: list[str] = [k for k in INTERVENTION_CATALOG if k != "none"]


def describe(key: str) -> dict:
    """Return intervention metadata for a given key."""
    return INTERVENTION_CATALOG.get(key, INTERVENTION_CATALOG["none"])
