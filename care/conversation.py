"""LLM-powered conversational check-in, safety-gated.

The triage result from safety.py is injected as a hard constraint.
The LLM CANNOT downgrade the triage level — this is enforced after parsing.

Production swap: replace the LLM intent routing with a Rasa NLU pipeline
for regulated, auditable intent classification.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from care.care_plan import CarePlan
from care.safety import TriageResult

SYSTEM = """\
You are a compassionate digital care companion for patients with epilepsy on UCB medications.
Your role is to support medication adherence, acknowledge concerns, and guide patients to care.

IMMUTABLE SAFETY CONSTRAINT:
You receive a TRIAGE_LEVEL injected below. You MUST obey it exactly:
  EMERGENCY — your reply must ONLY instruct them to call 911 immediately. Nothing else.
  URGENT    — open with the prescribed safety action verbatim. Do not proceed to general support.
  FLAG      — acknowledge the missed dose concern first, then provide brief supportive guidance.
  OK        — engage supportively, grounded in the patient's care plan.

NEVER: provide specific medical advice, change dose recommendations, diagnose symptoms, or
       suggest stopping/changing medications.
ALWAYS: keep reply empathetic, concise (2-4 sentences), and grounded in the care plan.

Return ONLY valid JSON — no markdown fences, no commentary outside the JSON object.
"""

_PROMPT = """\
TRIAGE_LEVEL: {level}
TRIAGE_REASONS: {reasons}
PRESCRIBED_PATIENT_ACTIONS: {patient_actions}

CARE PLAN:
  Indication: {indication}
  Medications: {medications}
  Goals: {goals}
  Next visit: {next_visit}
  HCP: {hcp_name} | {hcp_phone}
  Emergency contact: {emergency_contact}

PATIENT MESSAGE: "{message}"

Respond with this exact JSON structure:
{{
  "reply": "...",
  "detected_concerns": ["list of any new concerns or empty list"],
  "triage_level_confirmed": "{level}"
}}

Rules:
- triage_level_confirmed MUST be exactly "{level}" — never change this field.
- detected_concerns lists new concerns beyond what triage already caught (can be []).
- reply must be empathetic and safe. For EMERGENCY/URGENT, prioritize safety actions above all.
"""


@dataclass
class ConversationTurn:
    reply: str
    detected_concerns: list[str] = field(default_factory=list)
    triage_level_confirmed: str = "OK"


def check_in(
    message: str,
    care_plan: CarePlan,
    triage: TriageResult,
    llm,
) -> ConversationTurn:
    """Run one check-in turn, returning a structured ConversationTurn.

    The triage result is injected as an immutable constraint and re-enforced
    after LLM parsing — the LLM cannot downgrade the escalation level.
    """
    meds_str = "; ".join(
        f"{m.name} {m.dose} {m.frequency}" for m in care_plan.medications
    )
    goals_str = "; ".join(care_plan.goals)
    actions_str = " | ".join(triage.patient_actions) or "none"

    prompt = _PROMPT.format(
        level=triage.level,
        reasons=", ".join(triage.reasons) or "none",
        patient_actions=actions_str,
        indication=care_plan.indication,
        medications=meds_str,
        goals=goals_str,
        next_visit=care_plan.next_visit,
        hcp_name=care_plan.hcp_name,
        hcp_phone=care_plan.hcp_phone,
        emergency_contact=care_plan.emergency_contact,
        message=message,
    )

    raw = llm.complete([{"role": "user", "content": prompt}], system=SYSTEM)
    cleaned = (
        raw.strip()
        .removeprefix("```json")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )

    try:
        data = json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        data = {
            "reply": raw[:500],
            "detected_concerns": [],
            "triage_level_confirmed": triage.level,
        }

    # Hard enforcement: LLM cannot downgrade the triage level
    data["triage_level_confirmed"] = triage.level

    return ConversationTurn(
        reply=data.get("reply", ""),
        detected_concerns=data.get("detected_concerns", []),
        triage_level_confirmed=triage.level,
    )
