"""Loading of the demonstration scenarios shipped in ``scenarios/``.

Every scenario file carries ``"synthetic": true`` and a ``disclaimer``: the
*tasks* are fictitious, the *LLM characteristics* come from the official dataset.
The UI prints the disclaimer next to any result obtained on a scenario.
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import config as C
from ..optimization.problem import Budgets, Task, tasks_from_json


def list_scenarios() -> list[Path]:
    return sorted(C.SCENARIO_DIR.glob("*.json"))


def load_scenario(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = C.SCENARIO_DIR / path
    raw = json.loads(path.read_text(encoding="utf-8"))
    tasks = tasks_from_json(json.dumps(raw.get("tasks", [])))
    s = raw.get("settings", {})
    budgets = Budgets(
        energy_wh=s.get("energy_budget_wh"),
        carbon_g=s.get("carbon_budget_g"),
        water_ml=s.get("water_budget_ml"),
    )
    return {
        "name": raw.get("name", path.stem),
        "description": raw.get("description", ""),
        "synthetic": bool(raw.get("synthetic", True)),
        "disclaimer": raw.get("disclaimer", "Scénario synthétique."),
        "tasks": tasks,
        "budgets": budgets,
        "concurrency": int(s.get("concurrency", C.DEFAULT_CONCURRENCY)),
        "robust_k": float(s.get("robust_k", C.DEFAULT_ROBUST_K)),
        "dynamic_events": raw.get("dynamic_events", []),
        "path": str(path),
    }


def urgent_task_from_event(event: dict) -> Task:
    return Task(**event["task"])
