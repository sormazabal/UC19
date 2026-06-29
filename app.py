"""Streamlit app for UC19 — Patient Digital Care & Adherence Agent.

Two tabs:
  Patient Chat    — simulates a patient check-in conversation
  HCP Dashboard   — adherence metrics, triage status, next-best intervention
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="UC19 — Epilepsy Care Agent",
    page_icon="",
    layout="wide",
)

# ── helpers ───────────────────────────────────────────────────────────────────

_LEVEL_COLOR = {
    "EMERGENCY": "#d32f2f",
    "URGENT": "#f57c00",
    "FLAG": "#fbc02d",
    "OK": "#388e3c",
}
_LEVEL_ICON = {"EMERGENCY": "🚨", "URGENT": "⚠️", "FLAG": "🚩", "OK": "✅"}


@st.cache_data(show_spinner=False)
def _get_care_plan(patient_id: str):
    from care.care_plan import build_care_plan
    return build_care_plan(patient_id)


@st.cache_resource(show_spinner="Training uplift model...")
def _get_uplift_model():
    """Load + train the uplift model once per session."""
    from care.uplift import get_model
    try:
        return get_model()
    except FileNotFoundError:
        return None


def _seed_demo_log():
    """Seed demo adherence data if not already done this session."""
    if "adherence_log" not in st.session_state:
        from care.adherence import AdherenceLog, seed_demo_patient
        log = AdherenceLog(":memory:")
        seed_demo_patient(log, "demo")
        st.session_state["adherence_log"] = log
    return st.session_state["adherence_log"]


# ── sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("UC19 Care Agent")
    st.caption("UCB AI Use Case 19 — Digital Care Transformation")
    st.divider()

    patient_id = st.selectbox("Patient", ["demo"], help="Demo patient with synthetic dose history")
    care_plan = _get_care_plan(patient_id)

    st.subheader("Care Plan")
    st.write(f"**Indication:** {care_plan.indication}")
    for m in care_plan.medications:
        st.write(f"**{m.name}** {m.dose} {m.frequency}")
        if m.special_instructions:
            st.caption(m.special_instructions)
    st.write(f"**Next visit:** {care_plan.next_visit}")
    st.write(f"**HCP:** {care_plan.hcp_name}")
    st.divider()
    with st.expander("Triage levels"):
        for level, desc in [
            ("EMERGENCY", "Status epilepticus or prolonged/cluster seizures — call 911"),
            ("URGENT", "Suicidal ideation (AED black-box) or severe skin reaction (SJS/DRESS)"),
            ("FLAG", "Missed-dose streak or medication supply issue — HCP notified"),
            ("OK", "No safety concerns detected"),
        ]:
            color = _LEVEL_COLOR[level]
            icon = _LEVEL_ICON[level]
            st.markdown(
                f'<span style="color:{color}; font-weight:bold">{icon} {level}</span> — {desc}',
                unsafe_allow_html=True,
            )
    st.divider()


# ── main tabs ─────────────────────────────────────────────────────────────────

tab_chat, tab_hcp = st.tabs(["Patient Chat", "HCP Dashboard"])

# ════════════════════════════════════════════════════════════════════
# Tab 1: Patient Chat
# ════════════════════════════════════════════════════════════════════

with tab_chat:
    st.header("Patient Check-in")
    st.caption(
        "Type a message as a patient. The agent runs safety triage first (deterministic), "
        "then generates a care-plan-grounded reply."
    )

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    # Render previous turns
    for turn in st.session_state["chat_history"]:
        with st.chat_message("user"):
            st.write(turn["user_message"])
        with st.chat_message("assistant"):
            level = turn["triage_level"]
            color = _LEVEL_COLOR.get(level, "#555")
            icon = _LEVEL_ICON.get(level, "")
            st.markdown(
                f'<span style="color:{color}; font-weight:bold">'
                f'{icon} Triage: {level}</span>',
                unsafe_allow_html=True,
            )
            if turn.get("triage_reasons"):
                st.caption(" | ".join(turn["triage_reasons"]))
            if level in ("EMERGENCY", "URGENT") and turn.get("patient_actions"):
                for a in turn["patient_actions"]:
                    st.error(a)
            st.write(turn["reply"])

    # Quick-reply buttons (illness-specific pre-made messages)
    pending = st.session_state.pop("pending_message", None)
    if care_plan.quick_messages:
        st.caption("Quick messages:")
        cols = st.columns(min(len(care_plan.quick_messages), 3))
        for i, qm in enumerate(care_plan.quick_messages):
            if cols[i % 3].button(qm, key=f"qm_{i}", use_container_width=True):
                st.session_state["pending_message"] = qm
                st.rerun()

    # Input
    typed = st.chat_input("Type your message here…")
    user_message = pending or typed
    if user_message:
        with st.chat_message("user"):
            st.write(user_message)

        with st.chat_message("assistant"):
            with st.spinner("Processing…"):
                from care.safety import triage as _triage
                from care.conversation import check_in
                from care.adherence import AdherenceLog

                log = _seed_demo_log()
                metrics = log.get_metrics(patient_id)
                t = _triage(user_message, missed_dose_streak=metrics["missed_dose_streak"])

                level = t.level
                color = _LEVEL_COLOR.get(level, "#555")
                icon = _LEVEL_ICON.get(level, "")
                st.markdown(
                    f'<span style="color:{color}; font-weight:bold">'
                    f'{icon} Triage: {level}</span>',
                    unsafe_allow_html=True,
                )

                if t.reasons:
                    st.caption(" | ".join(t.reasons))

                if level in ("EMERGENCY", "URGENT"):
                    for a in t.patient_actions:
                        st.error(a)

                try:
                    from care.llm import default_client
                    llm = default_client()
                    turn = check_in(user_message, care_plan, t, llm)
                    reply = turn.reply
                except RuntimeError as e:
                    reply = (
                        f"_(LLM unavailable — {e}. "
                        f"Safety triage above is active regardless.)_"
                    )
                    turn = type("T", (), {"reply": reply, "detected_concerns": []})()

                st.write(reply)

            st.session_state["chat_history"].append({
                "user_message": user_message,
                "triage_level": level,
                "triage_reasons": t.reasons,
                "patient_actions": t.patient_actions,
                "reply": reply,
            })

        if level == "EMERGENCY":
            st.error("EMERGENCY ALERT — HCP notification sent. Call 911 immediately.")
        elif level == "URGENT":
            st.warning("URGENT ALERT — HCP has been notified.")
        elif level == "FLAG":
            st.warning("FLAG — Care team notified of missed dose.")


# ════════════════════════════════════════════════════════════════════
# Tab 2: HCP Dashboard
# ════════════════════════════════════════════════════════════════════

with tab_hcp:
    st.header("HCP Dashboard")
    st.caption("Adherence metrics, triage status, and causal uplift next-best-action.")

    log = _seed_demo_log()
    metrics = log.get_metrics(patient_id)

    col1, col2, col3 = st.columns(3)
    with col1:
        adh30 = metrics["adherence_rate_30d"]
        delta_color = "normal" if adh30 >= 0.8 else "inverse"
        st.metric("30-day Adherence", f"{adh30:.0%}", delta_color=delta_color)
    with col2:
        adh7 = metrics["adherence_rate_7d"]
        st.metric("7-day Adherence", f"{adh7:.0%}")
    with col3:
        streak = metrics["missed_dose_streak"]
        st.metric("Missed-dose Streak", f"{streak} doses",
                  delta=f"-{streak}" if streak > 0 else None,
                  delta_color="inverse" if streak > 0 else "normal")

    st.divider()

    # ── Uplift model section ──────────────────────────────────────

    st.subheader("Causal Uplift: Next-Best Intervention")
    st.caption(
        "T-learner CATE per intervention arm. Recommends 'no contact' when all uplift ≤ 0 "
        "(avoids notification fatigue)."
    )

    with st.expander("Patient features (editable)", expanded=True):
        col_a, col_b = st.columns(2)
        with col_a:
            feat_age = st.slider("Age", 18, 80, 42)
            feat_complexity = st.slider("Regimen complexity (1–4)", 1, 4, 2)
            feat_adh = st.slider("Prior 30d adherence", 0.0, 1.0,
                                 float(round(metrics["adherence_rate_30d"], 2)), 0.05)
        with col_b:
            feat_sfx = st.slider("Side-effect score", 0.0, 1.0, 0.20, 0.05)
            feat_eng = st.slider("Engagement score", 0.0, 1.0, 0.40, 0.05)

    features = {
        "age": float(feat_age),
        "regimen_complexity": float(feat_complexity),
        "prior_adherence_30d": feat_adh,
        "side_effect_score": feat_sfx,
        "engagement_score": feat_eng,
    }

    model = _get_uplift_model()
    if model is None:
        st.warning(
            "Uplift model not available — run `python scripts/generate_patients.py` first."
        )
        nba, scores = "none", {}
    else:
        nba, scores = model.next_best_action(features)

    from care.interventions import describe as _desc

    if nba == "none":
        st.success("No intervention recommended — patient appears adherent/engaged. (Avoids fatigue.)")
    else:
        info = _desc(nba)
        st.info(
            f"**Recommended:** {info['name']}  \n"
            f"**Description:** {info['description']}  \n"
            f"**Channel:** {info['channel']}  \n"
            f"**Best for:** {info['best_for']}"
        )

    if scores and model is not None:
        import pandas as pd
        from care.interventions import describe as _desc_arm
        ci_data = model.score_ci(features)
        rows = []
        for arm, v in sorted(scores.items(), key=lambda x: -x[1]):
            ci = ci_data.get(arm, {})
            lo, hi = ci.get("lo", float("nan")), ci.get("hi", float("nan"))
            trust = "✓" if v > 0 else "⚠ noise"
            rows.append({
                "Intervention": _desc_arm(arm)["name"],
                "CATE": round(v, 4),
                "95% CI": f"[{lo:+.3f}, {hi:+.3f}]",
                "Trust": trust,
            })
        scores_df = pd.DataFrame(rows)
        st.dataframe(
            scores_df,
            hide_index=True,
            use_container_width=True,
            column_config={
                "CATE": st.column_config.NumberColumn(
                    "CATE",
                    help=(
                        "Conditional Average Treatment Effect — estimated increase in "
                        "adherence probability for this intervention vs. no contact. "
                        "Higher is better."
                    ),
                ),
                "Trust": st.column_config.TextColumn(
                    "Trust",
                    help=(
                        "✓ = CATE > 0 (positive directional estimate, intervention likely helps).  "
                        "⚠ noise = CATE ≤ 0, effect may be zero or negative."
                    ),
                ),
            },
        )

    st.divider()

    # ── Escalation brief download ─────────────────────────────────

    st.subheader("HCP Escalation Brief")

    # Use last triage from chat or compute from last message
    last_chat = st.session_state.get("chat_history", [])
    if last_chat:
        last = last_chat[-1]
        from care.safety import TriageResult
        t = TriageResult(
            level=last["triage_level"],
            reasons=last["triage_reasons"],
            patient_actions=last["patient_actions"],
            hcp_alert=last["triage_level"] != "OK",
        )
        from care.conversation import ConversationTurn
        conv = ConversationTurn(reply=last["reply"], triage_level_confirmed=last["triage_level"])
    else:
        from care.safety import TriageResult
        t = TriageResult(level="OK")
        from care.conversation import ConversationTurn
        conv = ConversationTurn(reply="(No messages yet)", triage_level_confirmed="OK")

    from care.escalation import to_markdown
    brief_md = to_markdown(patient_id, t, conv, metrics, nba, scores, care_plan)

    st.download_button(
        "Download escalation brief (.md)",
        data=brief_md,
        file_name=f"uc19_brief_{patient_id}.md",
        mime="text/markdown",
    )

    with st.expander("Preview brief"):
        st.markdown(brief_md)
