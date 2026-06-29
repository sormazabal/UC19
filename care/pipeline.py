"""Orchestrator: triage -> check-in -> adherence -> uplift -> escalation brief."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from care.safety import triage as _triage, TriageResult
from care.care_plan import CarePlan, build_care_plan
from care.conversation import check_in, ConversationTurn
from care.adherence import AdherenceLog
from care import escalation as _esc
from care import uplift as _uplift
from care import private_report as _priv


@dataclass
class CareReport:
    patient_id: str
    message: str
    triage: TriageResult
    conversation_turn: ConversationTurn
    adherence_metrics: dict
    next_best_action: str
    uplift_scores: dict
    escalation_brief: str


def run(
    patient_id: str,
    message: str,
    care_plan: CarePlan | None = None,
    adherence_log: AdherenceLog | None = None,
    patient_features: dict | None = None,
    llm=None,
    db_path: str = ":memory:",
) -> CareReport:
    """Run the full UC19 pipeline for one patient check-in turn.

    Steps:
      1. Safety triage (deterministic — runs first, LLM cannot override)
      2. Conversational check-in (LLM, safety-gated)
      3. Adherence metrics from DuckDB
      4. Causal uplift: next-best intervention
      5. HCP escalation brief (Markdown)
    """
    from care.llm import default_client

    llm = llm or default_client()
    care_plan = care_plan or build_care_plan(patient_id)
    log = adherence_log or AdherenceLog(db_path)
    metrics = log.get_metrics(patient_id)

    # 1. Safety triage
    t = _triage(message, missed_dose_streak=metrics["missed_dose_streak"])

    # 2. Conversational check-in
    turn = check_in(message, care_plan, t, llm)

    # 3. Uplift model
    features = patient_features or _features_from_metrics(metrics)
    try:
        nba, scores = _uplift.next_best_action(features)
    except (FileNotFoundError, RuntimeError):
        nba, scores = "none", {}

    if nba != "none":
        log.log_recommendation(patient_id, nba, cate=scores.get(nba))

    # 4. HCP escalation brief — include DP cohort figure when opendp is available
    try:
        panel_adh = _uplift._load_panel()["prior_adherence_30d"].tolist()
        cohort_dp = _priv.dp_cohort_adherence_mean(panel_adh)
    except Exception:
        cohort_dp = None
    brief = _esc.to_markdown(patient_id, t, turn, metrics, nba, scores, care_plan, cohort_dp)

    return CareReport(
        patient_id=patient_id,
        message=message,
        triage=t,
        conversation_turn=turn,
        adherence_metrics=metrics,
        next_best_action=nba,
        uplift_scores=scores,
        escalation_brief=brief,
    )


def _features_from_metrics(metrics: dict) -> dict:
    """Derive uplift features from adherence metrics when no patient record is available."""
    adh = metrics.get("adherence_rate_30d", 1.0)
    streak = metrics.get("missed_dose_streak", 0)
    return {
        "age": 40.0,
        "regimen_complexity": 2.0,
        "prior_adherence_30d": adh,
        "side_effect_score": 0.2,
        "engagement_score": max(0.1, adh - streak * 0.1),
    }
