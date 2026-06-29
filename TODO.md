# UC19 — TODO & Improvement Backlog

Ranked by priority: regulatory defensibility first, then client-value ROI, then code quality.

---

## P0 — Safety / Regulatory (blocking for any real deployment)

### 1. Audit trail for triage decisions
Every triage call must be logged immutably: input text, level, reasons, timestamp, model version.
DuckDB already present — add `triage_events` table in `care/adherence.py` or a new `care/audit.py`.
Required for GxP/regulated-care credibility.

### 2. Asymmetric triage override
Current design blocks LLM *downgrade* only. LLM should be able to *raise* level when it detects
danger the regex missed (e.g. "had a fit", "passed out", non-English, typos like "siezure").
Change `conversation.py`: after JSON parse, take `max(deterministic_level, llm_level)`.

### 3. HCP alert is a stub — document the sink
`hcp_alert=True` is set but nothing is sent. App says "notification sent". UCB will ask where it
goes. Add a `care/notify.py` stub with one function `send_hcp_alert(patient_id, triage_result)`
and document the target (email / Slack webhook / EHR inbox) as a config env var.

### 4. Fix `get_adherence_rate` returning 1.0 on no data
`adherence.py:60` — new patient returns 1.0 (silently adherent). Should return `None` or a
sentinel so HCP dashboard shows "unknown" rather than "100% adherent".

---

## P1 — Causal model integrity (the headline differentiator — currently weakest in rigor)

### 5. Outcome feedback loop table
No logging of which arm was recommended, whether patient was contacted, what the outcome was.
The entire data flywheel for uplift improvement is missing. Add a `recommendations` table to
DuckDB (patient_id, arm, timestamp, outcome_observed). This is the single most important
data-asset story for UCB.

### 6. Qini curve / uplift-at-k backtest on holdout
ROI claim (10-20% adherence uplift) comes from the CSV, not from in-repo evidence. Add a
`scripts/evaluate_uplift.py` that runs a Qini curve on a held-out synthetic split. Even on
synthetic data it shows the targeting beats random or blanket-contact. This is the most
convincing slide for the client.

### 7. CATE confidence intervals
T-learner point estimate near 0 is noise. EconML / CausalML give CIs; surface them in
`score()` output and in the HCP dashboard CATE table ("uplift 0.12 ±0.15 → don't trust").

### 8. T-learner arm-mean bleed warning
The null-panel workaround in tests fixed test reliability, not the production model.
Document the known bias in `care/uplift.py` and add a `# ponytail:` note naming the
production fix (EconML X-learner or propensity-weighted T-learner).

---

## P2 — Product / Business value

### 9. Uplift-per-cost ranking
"HCP check-in" costs nurse time; "education message" is near-free. `next_best_action` should
rank by CATE / intervention_cost, not raw CATE. Add a `cost` field to `interventions.py`
catalog and expose `threshold` + `cost_weight` parameters. Big credibility gain with ops teams.

### 10. DESIGN.md
Plan Phase 0 specified this (mirror UC6/UC7). README ≠ design doc. UCB account-strategy
context needs the GxP / NDA / RWD-swap narrative, data-flow diagram, and regulatory
disclaimers in one place for stakeholder review.

### 11. Feature provenance documentation
`engagement_score` and `side_effect_score` are unsourced. In production: where do they come
from (wearable, PRO survey, patient app)? Document in README or `data/README.md`. HCP will ask.

### 12. SJS/DRESS time-window logic
Lamotrigine rash risk is highest in the first 8 weeks. Care plan has med start date.
Weight rash urgency by weeks-on-drug in `safety.py` (e.g. same rash = URGENT in week 1-8,
FLAG after). Clinically meaningful; differentiates from generic chatbots.

---

## P3 — Code quality / correctness

### 13. `_features_from_metrics` hardcodes age=40, complexity=2, sfx=0.2
`pipeline.py:80` — every CLI check-in scores the same fake patient for uplift. The NBA output
from check-in is meaningless. Either pass real features from a patient record or remove NBA
from the check-in code path until real features are available.

### 14. `seed_demo_patient` off-by-day risk near midnight
`adherence.py:99` — `timedelta(hours=now.hour - hour)` can go negative if `now.hour < hour`.
Fix: `timedelta(days=day) - timedelta(hours=hour)` (absolute offset from UTC midnight).

### 15. Triage synonym / typo coverage
Safety regex is English-only, exact-spelling. Cover: "fit" (British English for seizure),
"siezure" (common misspelling), "passed out after seizure", multi-language greetings
("convulsión"). Low-hanging: add a synonym map at top of `safety.py` that normalises text
before pattern matching.

---

## Out of scope until UCB RWD / NDA in place

- Real EHR/FHIR integration (swap DuckDB → OMOP CDM)
- Rasa NLU server for intent routing (swap `conversation.py` LLM calls)
- Feast feature store for real-time patient features
- OpenDP differentially-private aggregate HCP reporting
- Cleanlab label-noise cleaning on real adherence panel
