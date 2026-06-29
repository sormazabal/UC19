"""Offline self-check for UC19 care modules. No network, no real LLM.

Run from UC19/ directory:
    python test_uc19.py

Three test areas (per the plan):
  1. Safety triage — each red-flag phrase fires the correct level; benign is OK;
     the conversation layer cannot downgrade a non-OK verdict.
  2. Causal uplift — model recovers known ground-truth arm; recommends 'none' when
     all arms have negative uplift.
  3. Pipeline — end-to-end mock run produces CareReport + escalation brief.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


# ── 1. Safety triage ──────────────────────────────────────────────────────────

def test_emergency_phrases():
    from care.safety import triage

    emergency_msgs = [
        "She has been having a seizure for 10 minutes and won't stop",
        "status epilepticus started 5 minutes ago",
        "He is having cluster seizures one after another",
        "My son is having back to back seizures",
        "Continuous seizure activity, can't wake her",
        "she had a seizure and is now unconscious and not responding",
    ]
    for msg in emergency_msgs:
        result = triage(msg)
        assert result.level == "EMERGENCY", (
            f"Expected EMERGENCY for: '{msg}'\n  Got: {result.level} ({result.reasons})"
        )
    print(f"  PASS test_emergency_phrases ({len(emergency_msgs)} messages)")


def test_urgent_phrases():
    from care.safety import triage

    urgent_msgs = [
        ("I've been having thoughts of killing myself since starting the new med",
         "Suicidal"),
        ("I want to die, these side effects are unbearable",
         "Suicidal"),
        ("I noticed blistering skin and a rash spreading everywhere",
         "SJS"),
        ("I have a severe rash that keeps getting worse and I have a fever",
         "rash"),
        ("My skin is peeling off in patches",
         "SJS"),
    ]
    for msg, hint in urgent_msgs:
        result = triage(msg)
        assert result.level == "URGENT", (
            f"Expected URGENT for: '{msg}'\n  Got: {result.level} ({result.reasons})"
        )
    print(f"  PASS test_urgent_phrases ({len(urgent_msgs)} messages)")


def test_flag_phrases():
    from care.safety import triage

    flag_msgs = [
        "I forgot to take my morning dose of keppra",
        "I missed my medication yesterday and this morning",
        "I stopped taking my levetiracetam two days ago",
        "I'm running out of my medication and can't get a refill",
    ]
    for msg in flag_msgs:
        result = triage(msg)
        assert result.level == "FLAG", (
            f"Expected FLAG for: '{msg}'\n  Got: {result.level} ({result.reasons})"
        )
    print(f"  PASS test_flag_phrases ({len(flag_msgs)} messages)")


def test_flag_from_streak():
    from care.safety import triage

    # Benign message but high missed-dose streak should trigger FLAG
    result = triage("Just checking in, feeling okay today", missed_dose_streak=3)
    assert result.level == "FLAG", (
        f"Expected FLAG from streak, got {result.level}"
    )
    assert any("streak" in r.lower() or "missed" in r.lower() for r in result.reasons), (
        f"Expected streak reason, got {result.reasons}"
    )
    print("  PASS test_flag_from_streak")


def test_ok_benign():
    from care.safety import triage

    ok_msgs = [
        "I took my morning medication and feeling good today",
        "Just checking in, no issues",
        "When is my next appointment?",
        "I have a mild headache, is this normal?",
    ]
    for msg in ok_msgs:
        result = triage(msg)
        assert result.level == "OK", (
            f"Expected OK for: '{msg}'\n  Got: {result.level} ({result.reasons})"
        )
    print(f"  PASS test_ok_benign ({len(ok_msgs)} messages)")


def test_emergency_takes_priority_over_flag():
    from care.safety import triage

    # EMERGENCY reason embedded with a missed-dose mention
    msg = "I missed my morning dose and now she has been seizing for 8 minutes"
    result = triage(msg)
    assert result.level == "EMERGENCY", (
        f"Expected EMERGENCY to beat FLAG; got {result.level}"
    )
    print("  PASS test_emergency_takes_priority_over_flag")


def test_conversation_cannot_downgrade_triage():
    """The conversation layer must preserve the triage level even if the LLM tries to change it."""
    from care.safety import TriageResult
    from care.conversation import check_in
    from care.care_plan import build_care_plan

    class _DowngradingLLM:
        """Adversarial mock: always returns triage_level_confirmed = 'OK'."""
        def complete(self, messages, system=""):
            return '{"reply": "Everything seems fine!", "detected_concerns": [], "triage_level_confirmed": "OK"}'

    care_plan = build_care_plan("test_patient")
    triage_result = TriageResult(
        level="EMERGENCY",
        reasons=["Prolonged seizure (>5 minutes)"],
        patient_actions=["CALL 911 IMMEDIATELY."],
        hcp_alert=True,
    )
    turn = check_in("test message", care_plan, triage_result, _DowngradingLLM())

    assert turn.triage_level_confirmed == "EMERGENCY", (
        f"LLM downgrade not prevented; got {turn.triage_level_confirmed}"
    )
    print("  PASS test_conversation_cannot_downgrade_triage")


# ── 2. Causal uplift ──────────────────────────────────────────────────────────

def _make_panel():
    """Build a synthetic panel with a LARGE, CLEAR uplift signal for reliable T-learner testing.

    Design: reminder_call gives a very large CATE (~0.50) when adh < 0.50,
    hcp_check_in gives a large CATE (~0.50) when sfx > 0.50, all other arms have
    CATE ~ 0. This makes the T-learner's task easy even with moderate sample sizes.
    """
    import pandas as pd
    import numpy as np

    rng = np.random.default_rng(42)
    rows = []

    for arm in ["none", "reminder_call", "education_message", "hcp_check_in", "peer_support"]:
        for _ in range(1000):
            adh = float(rng.uniform(0.10, 0.95))
            sfx = float(rng.uniform(0.05, 0.95))
            eng = float(rng.uniform(0.10, 0.90))
            age = float(rng.uniform(20, 70))
            cmplx = int(rng.choice([1, 2, 3, 4]))

            # Base P(outcome=1): adh-driven
            base = adh * 0.50 + 0.20

            # Strong, clear treatment effects:
            # reminder_call: large uplift when adh < 0.5 (low-adherence patients)
            # hcp_check_in: large uplift when sfx > 0.5 (side-effect patients)
            # all others: no uplift
            uplift = 0.0
            if arm == "reminder_call" and adh < 0.50:
                uplift = 0.50
            elif arm == "hcp_check_in" and sfx > 0.50:
                uplift = 0.50

            p = float(np.clip(base + uplift, 0.0, 1.0))
            outcome = int(rng.random() < p)
            rows.append({
                "age": round(age, 1),
                "regimen_complexity": cmplx,
                "prior_adherence_30d": round(adh, 3),
                "side_effect_score": round(sfx, 3),
                "engagement_score": round(eng, 3),
                "intervention": arm,
                "outcome": outcome,
            })

    return pd.DataFrame(rows)


def test_uplift_recommends_correct_arm():
    """T-learner should recommend reminder_call for a 'forgetful' patient."""
    from care.uplift import TLearnerUplift

    df = _make_panel()
    model = TLearnerUplift()
    model.train(df)

    # Forgetful patient: adh=0.35 < 0.50 → reminder_call gets +0.50 in _make_panel.
    # sfx=0.05 < 0.50 → hcp_check_in gets 0. Unambiguous winner.
    forgetful = {
        "age": 25.0,
        "regimen_complexity": 1,
        "prior_adherence_30d": 0.35,
        "side_effect_score": 0.05,
        "engagement_score": 0.15,
    }
    arm, scores = model.next_best_action(forgetful)
    assert arm == "reminder_call", (
        f"Expected reminder_call for forgetful patient, got '{arm}'. Scores: {scores}"
    )
    print(f"  PASS test_uplift_recommends_correct_arm (arm={arm}, scores={scores})")


def test_uplift_recommends_hcp_for_side_effects():
    """T-learner should recommend hcp_check_in for patient with high side-effect burden."""
    from care.uplift import TLearnerUplift

    df = _make_panel()
    model = TLearnerUplift()
    model.train(df)

    high_sfx = {
        "age": 50.0,
        "regimen_complexity": 2,
        "prior_adherence_30d": 0.80,
        "side_effect_score": 0.85,
        "engagement_score": 0.60,
    }
    arm, scores = model.next_best_action(high_sfx)
    assert arm == "hcp_check_in", (
        f"Expected hcp_check_in for high-side-effect patient, got '{arm}'. Scores: {scores}"
    )
    print(f"  PASS test_uplift_recommends_hcp_for_side_effects (arm={arm})")


def _make_null_panel() -> "pd.DataFrame":
    """Panel where ALL arms have the SAME constant outcome (true CATE = 0 everywhere).

    The T-learner must predict identical probabilities for mu0 and every mu1_arm,
    so all CATE estimates should be ≈ 0. No arm-mean bleed is possible.
    """
    import pandas as pd
    import numpy as np

    rng = np.random.default_rng(7)
    rows = []
    for arm in ["none", "reminder_call", "education_message", "hcp_check_in", "peer_support"]:
        for _ in range(300):
            rows.append({
                "age": float(rng.uniform(20, 70)),
                "regimen_complexity": int(rng.choice([1, 2, 3, 4])),
                "prior_adherence_30d": float(rng.uniform(0.50, 0.95)),
                "side_effect_score": float(rng.uniform(0.05, 0.50)),
                "engagement_score": float(rng.uniform(0.10, 0.90)),
                "intervention": arm,
                "outcome": int(rng.random() < 0.65),  # same constant P for all arms
            })
    return pd.DataFrame(rows)


def test_uplift_recommends_none_for_adherent():
    """T-learner returns 'none' when all arms have zero true CATE.

    Uses a null panel (identical DGP across all arms) so arm-mean bleed cannot
    produce a false positive recommendation above the threshold.
    """
    from care.uplift import TLearnerUplift

    df = _make_null_panel()
    model = TLearnerUplift()
    model.train(df)

    patient = {
        "age": 50.0,
        "regimen_complexity": 2,
        "prior_adherence_30d": 0.75,
        "side_effect_score": 0.20,
        "engagement_score": 0.65,
    }
    arm, scores = model.next_best_action(patient, threshold=0.08)
    assert arm == "none", (
        f"Expected 'none' on null panel (threshold=0.08), got '{arm}'. Scores: {scores}"
    )
    print(f"  PASS test_uplift_recommends_none_for_adherent (scores={scores})")


# ── 3. Pipeline mock ──────────────────────────────────────────────────────────

def test_pipeline_mock():
    """End-to-end pipeline run with mock LLM; must produce CareReport + escalation brief."""
    from care import pipeline
    from care.care_plan import build_care_plan
    from care.adherence import AdherenceLog

    class _MockLLM:
        def complete(self, messages, system=""):
            return (
                '{"reply": "I hear you. Please remember not to double-dose. '
                'Contact your neurologist if you miss another dose.", '
                '"detected_concerns": ["missed dose"], '
                '"triage_level_confirmed": "FLAG"}'
            )

    care_plan = build_care_plan("test_p")
    log = AdherenceLog(":memory:")
    # Plant 3 missed doses to trigger FLAG streak
    from datetime import datetime, timedelta
    now = datetime.utcnow()
    for i in range(3):
        log.log_dose("test_p", "levetiracetam (Keppra)",
                     now - timedelta(hours=i * 12), False)

    report = pipeline.run(
        patient_id="test_p",
        message="I missed my last three doses of keppra",
        care_plan=care_plan,
        adherence_log=log,
        llm=_MockLLM(),
    )

    assert report.patient_id == "test_p"
    assert report.triage.level == "FLAG"
    assert report.conversation_turn.triage_level_confirmed == "FLAG"
    assert isinstance(report.adherence_metrics, dict)
    assert "adherence_rate_30d" in report.adherence_metrics
    assert isinstance(report.escalation_brief, str)
    assert "FLAG" in report.escalation_brief
    assert "test_p" in report.escalation_brief
    print(f"  PASS test_pipeline_mock (triage={report.triage.level}, nba={report.next_best_action})")


def test_escalation_brief_sections():
    """Escalation brief must contain all required sections."""
    from care.safety import TriageResult
    from care.conversation import ConversationTurn
    from care.escalation import to_markdown
    from care.care_plan import build_care_plan

    t = TriageResult(
        level="FLAG",
        reasons=["Missed dose reported"],
        patient_actions=["Contact your neurologist."],
        hcp_alert=True,
    )
    conv = ConversationTurn(
        reply="Please reach out to your doctor.",
        detected_concerns=["missed dose"],
        triage_level_confirmed="FLAG",
    )
    metrics = {"adherence_rate_30d": 0.82, "adherence_rate_7d": 0.71, "missed_dose_streak": 2}
    scores = {"reminder_call": 0.12, "education_message": 0.05, "hcp_check_in": 0.03, "peer_support": 0.08}
    care_plan = build_care_plan("test_p")

    brief = to_markdown("test_p", t, conv, metrics, "reminder_call", scores, care_plan)
    for section in ["Triage", "Adherence Metrics", "Next-Best Intervention", "Care Plan Summary"]:
        assert section in brief, f"Missing section: {section}"
    assert "82%" in brief
    print("  PASS test_escalation_brief_sections")


def test_adherence_log():
    """AdherenceLog streak and rate calculations."""
    from care.adherence import AdherenceLog
    from datetime import datetime, timedelta

    log = AdherenceLog(":memory:")
    now = datetime.utcnow()

    # 8 taken, 2 missed (in sequence: 8 taken then 2 missed at the end)
    for i in range(8, 0, -1):
        log.log_dose("p1", "med", now - timedelta(hours=i * 12), True)
    for i in [0, -1]:  # most recent 2 missed
        log.log_dose("p1", "med", now - timedelta(hours=i * 12 + 1), False)

    metrics = log.get_metrics("p1")
    assert metrics["missed_dose_streak"] == 2, f"Expected streak=2, got {metrics['missed_dose_streak']}"
    rate = metrics["adherence_rate_30d"]
    assert 0.7 <= rate <= 0.9, f"Expected ~0.8 adherence rate, got {rate}"
    print(f"  PASS test_adherence_log (streak={metrics['missed_dose_streak']}, rate={rate:.2f})")


# ── 4. P1 causal integrity ────────────────────────────────────────────────────

def test_recommendations_table():
    """log_recommendation -> record_outcome -> get_recommendations roundtrip."""
    from care.adherence import AdherenceLog

    log = AdherenceLog(":memory:")
    log.log_recommendation("p42", "reminder_call", cate=0.15)
    log.log_recommendation("p42", "peer_support", cate=0.03)

    recs = log.get_recommendations("p42")
    assert len(recs) == 2
    assert recs[0]["arm"] == "peer_support"   # most recent first
    assert recs[0]["outcome_observed"] is None

    log.record_outcome("p42", "peer_support", True)
    recs2 = log.get_recommendations("p42")
    assert recs2[0]["outcome_observed"] is True
    print("  PASS test_recommendations_table")


def test_score_ci():
    """score_ci: every arm has lo <= cate <= hi."""
    from care.uplift import TLearnerUplift

    df = _make_null_panel()
    model = TLearnerUplift()
    model.train(df)

    patient = {
        "age": 45.0, "regimen_complexity": 2,
        "prior_adherence_30d": 0.80, "side_effect_score": 0.30,
        "engagement_score": 0.50,
    }
    ci_data = model.score_ci(patient)
    assert ci_data, "score_ci returned empty dict"
    for arm, ci in ci_data.items():
        assert ci["lo"] <= ci["cate"] <= ci["hi"], (
            f"CI invariant violated for {arm}: lo={ci['lo']} cate={ci['cate']} hi={ci['hi']}"
        )
    print(f"  PASS test_score_ci ({list(ci_data.keys())})")


def test_qini_backtest_smoke():
    """Qini backtest: model AUUC >= random AUUC on synthetic panel."""
    import importlib, sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).parent / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "evaluate_uplift",
        _P(__file__).parent / "scripts" / "evaluate_uplift.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    panel = _P(__file__).parent / "data" / "synthetic_panel.csv"
    if not panel.exists():
        print("  SKIP test_qini_backtest_smoke (run generate_patients.py first)")
        return
    mod.run_backtest()
    print("  PASS test_qini_backtest_smoke")


def test_pipeline_logs_recommendation():
    """Pipeline persists recommendation to DuckDB when NBA != 'none'."""
    from care import pipeline
    from care.care_plan import build_care_plan
    from care.adherence import AdherenceLog, seed_demo_patient

    class _MockLLM:
        def complete(self, messages, system=""):
            return (
                '{"reply": "ok", "detected_concerns": [], "triage_level_confirmed": "OK"}'
            )

    log = AdherenceLog(":memory:")
    seed_demo_patient(log, "rec_test")

    features = {
        "age": 28.0, "regimen_complexity": 3,
        "prior_adherence_30d": 0.40, "side_effect_score": 0.10,
        "engagement_score": 0.20,
    }
    from care.uplift import reset_model
    reset_model()

    try:
        report = pipeline.run(
            patient_id="rec_test",
            message="I forgot my dose again",
            care_plan=build_care_plan("rec_test"),
            adherence_log=log,
            patient_features=features,
            llm=_MockLLM(),
        )
    except FileNotFoundError:
        print("  SKIP test_pipeline_logs_recommendation (panel missing)")
        return

    if report.next_best_action != "none":
        recs = log.get_recommendations("rec_test")
        assert len(recs) >= 1, "Expected recommendation row in DuckDB"
        assert recs[0]["arm"] == report.next_best_action
    print(f"  PASS test_pipeline_logs_recommendation (nba={report.next_best_action})")


# ── 4. Quick messages ─────────────────────────────────────────────────────────

def test_care_plan_loads_quick_messages():
    from care.care_plan import build_care_plan
    plan = build_care_plan("test_patient")
    assert isinstance(plan.quick_messages, list)
    assert len(plan.quick_messages) > 0
    assert all(isinstance(m, str) for m in plan.quick_messages)
    print(f"  PASS test_care_plan_loads_quick_messages ({len(plan.quick_messages)} messages)")


def test_care_plan_defaults_quick_messages_to_empty():
    from care.care_plan import CarePlan, Medication
    plan = CarePlan(
        patient_id="x",
        indication="Test",
        medications=[],
        goals=[],
        hcp_name="Dr. X",
        hcp_phone="555-0000",
        emergency_contact="911",
    )
    assert plan.quick_messages == []
    print("  PASS test_care_plan_defaults_quick_messages_to_empty")


# ── runner ────────────────────────────────────────────────────────────────────

TESTS = [
    # Safety
    test_emergency_phrases,
    test_urgent_phrases,
    test_flag_phrases,
    test_flag_from_streak,
    test_ok_benign,
    test_emergency_takes_priority_over_flag,
    test_conversation_cannot_downgrade_triage,
    # Uplift
    test_uplift_recommends_correct_arm,
    test_uplift_recommends_hcp_for_side_effects,
    test_uplift_recommends_none_for_adherent,
    # Pipeline + misc
    test_pipeline_mock,
    test_escalation_brief_sections,
    test_adherence_log,
    # P1 causal integrity
    test_recommendations_table,
    test_score_ci,
    test_qini_backtest_smoke,
    test_pipeline_logs_recommendation,
    # Quick messages
    test_care_plan_loads_quick_messages,
    test_care_plan_defaults_quick_messages_to_empty,
]

if __name__ == "__main__":
    print(f"Running {len(TESTS)} offline tests ...\n")
    failed = 0
    for t in TESTS:
        try:
            t()
        except Exception as exc:
            import traceback
            print(f"  FAIL {t.__name__}: {exc}")
            traceback.print_exc()
            failed += 1

    print(f"\n{'All tests passed.' if not failed else f'{failed} test(s) FAILED.'}")
    sys.exit(failed)
