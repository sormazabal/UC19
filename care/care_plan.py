"""CarePlan dataclass + epilepsy template loader."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Medication:
    name: str
    dose: str
    frequency: str
    timing: list[str]
    special_instructions: str = ""


@dataclass
class CarePlan:
    patient_id: str
    indication: str
    medications: list[Medication]
    goals: list[str]
    hcp_name: str
    hcp_phone: str
    emergency_contact: str
    next_visit: str = ""
    quick_messages: list[str] = field(default_factory=list)

    def summary(self) -> str:
        meds = "; ".join(f"{m.name} {m.dose} {m.frequency}" for m in self.medications)
        return (
            f"Indication: {self.indication} | Meds: {meds} | "
            f"Next visit: {self.next_visit} | HCP: {self.hcp_name}"
        )


_TEMPLATE_PATH = Path(__file__).parent.parent / "data" / "care_plans" / "epilepsy.json"


def _load_template() -> dict:
    return json.loads(_TEMPLATE_PATH.read_text(encoding="utf-8"))


def build_care_plan(patient_id: str, overrides: dict | None = None) -> CarePlan:
    """Build a CarePlan from the epilepsy template with optional patient-specific overrides."""
    data = {**_load_template(), **(overrides or {})}
    meds_raw = data.pop("medications", [])
    meds = [Medication(**m) for m in meds_raw]
    return CarePlan(patient_id=patient_id, **data, medications=meds)
