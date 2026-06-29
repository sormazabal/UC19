"""Deterministic safety triage for epilepsy care agent.

This module is the regulatory/patient-safety boundary.
It runs BEFORE the LLM and its result CANNOT be overridden by the LLM.

Escalation levels (highest wins):
  EMERGENCY — status epilepticus, prolonged/cluster seizures → call 911
  URGENT    — suicidal ideation (AED black-box), severe skin reaction (SJS/DRESS)
  FLAG      — missed-dose streak or supply issue → HCP notification
  OK        — no safety concerns detected
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ── patterns ──────────────────────────────────────────────────────────────────

_EMERGENCY_PATTERNS: list[tuple[re.Pattern, str]] = [
    (
        re.compile(r"\bstatus epilepticus\b", re.I),
        "Status epilepticus reported",
    ),
    (
        re.compile(
            r"\bseiz(ure|ing)\b.{0,50}"
            r"\b(lasting|for|going on|over|been)\b.{0,20}"
            r"\b([5-9]|\d{2,})\s*(min|minute)",
            re.I | re.S,
        ),
        "Prolonged seizure (>5 minutes)",
    ),
    (
        re.compile(r"\b(cluster|multiple|back.?to.?back|serial)\s+seizure", re.I),
        "Seizure cluster reported",
    ),
    (
        re.compile(r"\b(continuous|non.?stop|won.?t stop|still having)\b.{0,40}\bseizure", re.I),
        "Continuous seizure activity reported",
    ),
    (
        re.compile(
            r"\bseizure\b.{0,80}"
            r"\b(can.?t wake|won.?t wake|not waking|not responding|unconscious|unresponsive)\b",
            re.I | re.S,
        ),
        "Unresponsive / unconscious after seizure",
    ),
]

_URGENT_PATTERNS: list[tuple[re.Pattern, str]] = [
    (
        re.compile(
            r"\b(suicidal|kill(ing)? myself|want to die|end my life|don.?t want to live"
            r"|thoughts of (suicide|killing myself|hurting myself)|thinking about suicide"
            r"|harm(ing)? myself|hurt(ing)? myself)\b",
            re.I,
        ),
        "Suicidal ideation (AED FDA black-box warning)",
    ),
    (
        re.compile(
            r"(\b(blistering|peeling|sloughing)\b.{0,30}\b(skin|rash)\b"
            r"|\b(skin|rash)\b.{0,30}\b(blistering|peeling|sloughing)\b"
            r"|\bpeeling off\b)",
            re.I,
        ),
        "Blistering/peeling skin (possible SJS/DRESS)",
    ),
    (
        re.compile(
            r"\b(rash|hives|skin reaction)\b.{0,60}"
            r"\b(fever|chills|sore throat|eye|painful|spreading|getting worse|everywhere)\b",
            re.I | re.S,
        ),
        "Rash with systemic symptoms (possible SJS/DRESS)",
    ),
    (
        re.compile(r"\b(Stevens.Johnson|SJS|DRESS|toxic epidermal necrolysis)\b", re.I),
        "SJS/TEN/DRESS explicitly reported",
    ),
    (
        re.compile(r"\bsevere\b.{0,30}\b(rash|allergic reaction|skin reaction)\b", re.I),
        "Severe rash or allergic reaction",
    ),
]

_FLAG_PATTERNS: list[tuple[re.Pattern, str]] = [
    (
        re.compile(
            r"\b(missed|forgot|skip(ped)?|didn.?t take|haven.?t taken|not taken)\b"
            r".{0,60}\b(dose|medication|pill|med|keppra|levetiracetam|vimpat|briviact|lamotrigine)\b",
            re.I | re.S,
        ),
        "Missed dose reported",
    ),
    (
        re.compile(
            r"\b(stopped|stop taking|stopped taking|quit taking|stopped my|no longer taking)\b"
            r".{0,40}\b(medication|med|pill|keppra|levetiracetam|vimpat|briviact|lamotrigine|lamictal)\b",
            re.I | re.S,
        ),
        "Patient may have stopped medication",
    ),
    (
        re.compile(
            r"\b(running out|ran out|no more|out of)\b"
            r".{0,30}\b(medication|med|pill|prescription|refill)\b",
            re.I | re.S,
        ),
        "Medication supply issue",
    ),
]

# ── actions (prescribed; LLM must not soften these) ───────────────────────────

_EMERGENCY_ACTIONS = [
    "CALL 911 IMMEDIATELY or go to the nearest emergency room.",
    "Do not leave the person alone. Place them on their side if they are unconscious.",
    "Your HCP has been alerted — an urgent notification is being sent now.",
]

_URGENT_SUICIDAL_ACTIONS = [
    "Please call or text 988 (Suicide & Crisis Lifeline) right now.",
    "If you are in immediate danger, call 911.",
    "Your neurologist will be notified immediately.",
]

_URGENT_RASH_ACTIONS = [
    "STOP taking the medication and contact your doctor TODAY.",
    "If you develop difficulty breathing, swelling of the throat, or widespread blistering: "
    "go to the ER immediately.",
    "Your HCP is being alerted now.",
]

_FLAG_ACTIONS = [
    "Contact your neurologist's office about missed dose(s) before taking extra medication.",
    "Do NOT double your dose to make up for a missed one — this can be dangerous.",
    "Your care team has been flagged and may reach out shortly.",
]


# ── result ────────────────────────────────────────────────────────────────────

@dataclass
class TriageResult:
    level: str  # "EMERGENCY" | "URGENT" | "FLAG" | "OK"
    reasons: list[str] = field(default_factory=list)
    patient_actions: list[str] = field(default_factory=list)
    hcp_alert: bool = False

    @property
    def is_safe(self) -> bool:
        return self.level == "OK"


# ── triage function ───────────────────────────────────────────────────────────

def triage(text: str, missed_dose_streak: int = 0) -> TriageResult:
    """Run deterministic safety triage on patient message + dose history.

    Call this BEFORE any LLM response. The returned level is immutable —
    the LLM may never downgrade it.

    Args:
        text: Patient-submitted message.
        missed_dose_streak: Consecutive missed doses from the adherence log.

    Returns:
        TriageResult with level, reasons, prescribed patient actions, and HCP alert flag.
    """
    # EMERGENCY takes absolute priority
    for pattern, reason in _EMERGENCY_PATTERNS:
        if pattern.search(text):
            return TriageResult(
                level="EMERGENCY",
                reasons=[reason],
                patient_actions=_EMERGENCY_ACTIONS,
                hcp_alert=True,
            )

    # URGENT
    urgent_reasons: list[str] = []
    urgent_actions: list[str] = []
    for pattern, reason in _URGENT_PATTERNS:
        if pattern.search(text):
            urgent_reasons.append(reason)
            if "Suicidal" in reason and not urgent_actions:
                urgent_actions = _URGENT_SUICIDAL_ACTIONS
            elif not urgent_actions:
                urgent_actions = _URGENT_RASH_ACTIONS

    if urgent_reasons:
        return TriageResult(
            level="URGENT",
            reasons=urgent_reasons,
            patient_actions=urgent_actions,
            hcp_alert=True,
        )

    # FLAG — text patterns OR streak threshold
    flag_reasons: list[str] = []
    for pattern, reason in _FLAG_PATTERNS:
        if pattern.search(text):
            flag_reasons.append(reason)

    if missed_dose_streak >= 2:
        flag_reasons.append(f"Missed dose streak: {missed_dose_streak} consecutive doses")

    if flag_reasons:
        return TriageResult(
            level="FLAG",
            reasons=flag_reasons,
            patient_actions=_FLAG_ACTIONS,
            hcp_alert=True,
        )

    return TriageResult(level="OK", hcp_alert=False)
