"""Dose-event log backed by DuckDB.

Zero PHI — patient_id is a pseudonym; all times are UTC.
Use db_path=':memory:' for tests and the CLI demo.
# ponytail: DuckDB single-file store covers the demo; swap to PostgreSQL/OMOP CDM
# behind NDA/GxP controls when real RWD is needed.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import duckdb


class AdherenceLog:
    """Local DuckDB dose-event store."""

    def __init__(self, db_path: str = ":memory:"):
        self.conn = duckdb.connect(db_path)
        self._init()

    def _init(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS dose_events (
                patient_id  VARCHAR   NOT NULL,
                medication  VARCHAR   NOT NULL,
                scheduled_time TIMESTAMP NOT NULL,
                taken       BOOLEAN   NOT NULL,
                taken_time  TIMESTAMP,
                notes       VARCHAR   DEFAULT ''
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS recommendations (
                patient_id       VARCHAR   NOT NULL,
                arm              VARCHAR   NOT NULL,
                cate             DOUBLE,
                timestamp        TIMESTAMP NOT NULL,
                contacted        BOOLEAN   DEFAULT FALSE,
                outcome_observed BOOLEAN
            )
        """)

    def log_dose(
        self,
        patient_id: str,
        medication: str,
        scheduled_time: datetime,
        taken: bool,
        taken_time: datetime | None = None,
        notes: str = "",
    ) -> None:
        self.conn.execute(
            "INSERT INTO dose_events VALUES (?, ?, ?, ?, ?, ?)",
            [patient_id, medication, scheduled_time, taken, taken_time, notes],
        )

    def get_adherence_rate(self, patient_id: str, days: int = 30) -> float:
        """Fraction of scheduled doses taken in the last N days."""
        since = datetime.utcnow() - timedelta(days=days)
        row = self.conn.execute(
            """SELECT COUNT(*) AS total,
                      SUM(CAST(taken AS INTEGER)) AS taken_count
               FROM dose_events
               WHERE patient_id = ? AND scheduled_time >= ?""",
            [patient_id, since],
        ).fetchone()
        total, taken_count = row
        if not total:
            return 1.0  # no data => assume adherent (conservative)
        return (taken_count or 0) / total

    def get_missed_streak(self, patient_id: str) -> int:
        """Count consecutive most-recent missed doses."""
        rows = self.conn.execute(
            """SELECT taken FROM dose_events
               WHERE patient_id = ?
               ORDER BY scheduled_time DESC
               LIMIT 30""",
            [patient_id],
        ).fetchall()
        streak = 0
        for (taken,) in rows:
            if not taken:
                streak += 1
            else:
                break
        return streak

    def get_metrics(self, patient_id: str) -> dict:
        return {
            "adherence_rate_30d": self.get_adherence_rate(patient_id, days=30),
            "adherence_rate_7d": self.get_adherence_rate(patient_id, days=7),
            "missed_dose_streak": self.get_missed_streak(patient_id),
        }

    def log_recommendation(
        self,
        patient_id: str,
        arm: str,
        cate: float | None = None,
        contacted: bool = False,
        ts: datetime | None = None,
    ) -> None:
        """Record which intervention arm was recommended and its CATE estimate."""
        self.conn.execute(
            "INSERT INTO recommendations VALUES (?, ?, ?, ?, ?, ?)",
            [patient_id, arm, cate, ts or datetime.utcnow(), contacted, None],
        )

    def record_outcome(self, patient_id: str, arm: str, outcome_observed: bool) -> None:
        """Update outcome for the most recent recommendation for this patient+arm."""
        self.conn.execute(
            """UPDATE recommendations
               SET outcome_observed = ?
               WHERE rowid = (
                   SELECT rowid FROM recommendations
                   WHERE patient_id = ? AND arm = ?
                   ORDER BY timestamp DESC LIMIT 1
               )""",
            [outcome_observed, patient_id, arm],
        )

    def get_recommendations(self, patient_id: str | None = None) -> list[dict]:
        """Return recommendation rows, optionally filtered by patient."""
        if patient_id is not None:
            rows = self.conn.execute(
                "SELECT * FROM recommendations WHERE patient_id = ? ORDER BY timestamp DESC, rowid DESC",
                [patient_id],
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM recommendations ORDER BY timestamp DESC, rowid DESC"
            ).fetchall()
        cols = ["patient_id", "arm", "cate", "timestamp", "contacted", "outcome_observed"]
        return [dict(zip(cols, r)) for r in rows]

    def close(self) -> None:
        self.conn.close()


def seed_demo_patient(log: AdherenceLog, patient_id: str = "demo") -> None:
    """Seed a demo patient with realistic dose history (28 days, ~85% adherence)."""
    import random
    rng = random.Random(42)
    now = datetime.utcnow()
    med = "levetiracetam (Keppra)"
    for day in range(28, 0, -1):
        for hour in [8, 20]:
            scheduled = now - timedelta(days=day, hours=now.hour - hour)
            taken = rng.random() < 0.85
            log.log_dose(
                patient_id, med, scheduled, taken,
                taken_time=(scheduled + timedelta(minutes=rng.randint(0, 30))) if taken else None,
            )
    # Plant two recent misses to trigger FLAG
    for day in [1, 0]:
        for hour in [8]:
            scheduled = now - timedelta(days=day, hours=now.hour - hour)
            log.log_dose(patient_id, med, scheduled, False)
