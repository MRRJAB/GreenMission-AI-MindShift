"""Shared fixtures: the official dataset is loaded once per test session."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src.data.catalog import build_catalog  # noqa: E402
from src.data.loader import choose_reference_snapshot, get_snapshot, load_raw  # noqa: E402
from src.optimization.problem import Task  # noqa: E402
from src.simulation.scenarios import load_scenario  # noqa: E402


@pytest.fixture(scope="session")
def loaded():
    if not C.DATASET_PATH.exists():
        pytest.skip("dataset officiel absent de data/")
    return load_raw(C.DATASET_PATH)


@pytest.fixture(scope="session")
def df(loaded):
    return loaded[0]


@pytest.fixture(scope="session")
def report(loaded):
    return loaded[1]


@pytest.fixture(scope="session")
def ref_date(df):
    return choose_reference_snapshot(df)[0]


@pytest.fixture(scope="session")
def snapshot(df, ref_date):
    return get_snapshot(df, ref_date)


@pytest.fixture(scope="session")
def catalog(snapshot):
    return build_catalog(snapshot)[0]


@pytest.fixture(scope="session")
def scenario():
    return load_scenario("novadocs_multiagent.json")


@pytest.fixture(scope="session")
def by_name(catalog):
    return {r.model: r for r in catalog}


@pytest.fixture(scope="session")
def small_catalog(catalog):
    """Six varied models: small enough for exhaustive search."""
    names = sorted(r.model for r in catalog)
    step = max(len(names) // 6, 1)
    pick = set(names[::step][:6])
    return [r for r in catalog if r.model in pick]


def make_task(tid, ttype="factual_qa", tokens=300, cap=20.0, prio="normal", **kw):
    return Task(task_id=tid, name=f"Tâche {tid}", task_type=ttype, output_tokens=tokens,
                min_capability=cap, priority=prio, **kw)
