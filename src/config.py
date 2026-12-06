"""Central configuration: dataset column names, task-type -> benchmark mapping, defaults.

Every column name below was verified against the real header of
``master_environmental_dataset.csv`` (109 columns, 59 926 rows).
Nothing here is invented: see ``docs/DATASET_REPORT.md`` for the audit trail.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
SCENARIO_DIR = PROJECT_ROOT / "scenarios"
DOCS_DIR = PROJECT_ROOT / "docs"

DATASET_FILENAME = "master_environmental_dataset.csv"
#: Override with the GREENMISSION_DATASET environment variable (see .env.example).
DATASET_PATH = (Path(os.environ["GREENMISSION_DATASET"]) if os.environ.get("GREENMISSION_DATASET")
                else DATA_DIR / DATASET_FILENAME)

# --------------------------------------------------------------------------- #
# Identification columns (10)
# --------------------------------------------------------------------------- #

COL_DATE = "SnapshotDate"
COL_MODEL = "Model"
COL_API_ID = "API ID"
COL_COMPANY = "Company"
COL_SIZE = "Size"
COL_HARDWARE = "Hardware"
COL_HOST = "Host"
COL_CONTEXT_WINDOW = "ContextWindow"
COL_LENGTH_LABEL = "length"
COL_QUERY_LENGTH = "Query Length"  # NOTE: *generated output* tokens, not prompt size.

ID_COLUMNS = [
    COL_DATE, COL_MODEL, COL_API_ID, COL_COMPANY, COL_SIZE,
    COL_HARDWARE, COL_HOST, COL_CONTEXT_WINDOW, COL_LENGTH_LABEL, COL_QUERY_LENGTH,
]

# --------------------------------------------------------------------------- #
# Environmental impact per request (the 30-column family)
# --------------------------------------------------------------------------- #

COL_ENERGY_MEAN = "Mean Combined Energy (Wh)"
COL_ENERGY_STD = "Std Combined Energy (Wh)"
COL_CARBON_MEAN = "Mean Combined Carbon (gCO2e)"
COL_CARBON_STD = "Std Combined Carbon (gCO2e)"
COL_WATER_MEAN = "Mean Combined Water (Site & Source, mL)"
COL_WATER_STD = "Std Combined Water (Site & Source, mL)"
COL_WATER_SITE_MEAN = "Mean Combined Water (Site, mL)"
COL_WATER_SOURCE_MEAN = "Mean Combined Water (Source, mL)"

COL_ENERGY_MIN_MEAN = "Mean Min Energy (Wh)"
COL_ENERGY_MAX_MEAN = "Mean Max Energy (Wh)"
COL_ENERGY_MIN_STD = "Std Min Energy (Wh)"
COL_ENERGY_MAX_STD = "Std Max Energy (Wh)"

ENV_METRICS = ("energy", "carbon", "water")

ENV_MEAN_COLUMNS = {
    "energy": COL_ENERGY_MEAN,
    "carbon": COL_CARBON_MEAN,
    "water": COL_WATER_MEAN,
}
ENV_STD_COLUMNS = {
    "energy": COL_ENERGY_STD,
    "carbon": COL_CARBON_STD,
    "water": COL_WATER_STD,
}
ENV_UNITS = {"energy": "Wh", "carbon": "gCO2e", "water": "mL"}
ENV_LABELS = {"energy": "Énergie", "carbon": "Carbone", "water": "Eau"}

# --------------------------------------------------------------------------- #
# Performance columns (11)
# --------------------------------------------------------------------------- #

COL_TTFT = "First AnswerToken (s)"  # includes the reasoning phase of reasoning models
COL_TPS = "MedianTokens/s"

TTFT_PERCENTILE_COLUMNS = [
    "P5First Chunk (s)",
    "P25First Chunk (s)",
    "MedianFirst Chunk (s)",
    "P75First Chunk (s)",
    "P95First Chunk (s)",
]
TPS_PERCENTILE_COLUMNS = [
    "P5Tokens/s",
    "P25Tokens/s",
    "MedianTokens/s",
    "P75Tokens/s",
    "P95Tokens/s",
]

# --------------------------------------------------------------------------- #
# Infrastructure columns (9) - constant per host
# --------------------------------------------------------------------------- #

COL_GPU_POWER = "GPUs Power Draw"            # kW
COL_NONGPU_POWER = "Non-GPUs Power Draw"     # kW
COL_GPU_UTIL_MAX = "Max GPU Power Utilization"
COL_GPU_UTIL_MIN = "Min GPU Power Utilization"
COL_NONGPU_UTIL = "Non-GPU Power Utilization"
COL_PUE = "PUE"
COL_WUE_SITE = "WUE (Site)"                  # L/kWh
COL_WUE_SOURCE = "WUE (Source)"              # L/kWh
COL_CIF = "CIF"                              # kgCO2e/kWh

INFRA_COLUMNS = [
    COL_GPU_POWER, COL_NONGPU_POWER, COL_GPU_UTIL_MAX, COL_GPU_UTIL_MIN,
    COL_NONGPU_UTIL, COL_PUE, COL_WUE_SITE, COL_WUE_SOURCE, COL_CIF,
]

# --------------------------------------------------------------------------- #
# Quality / benchmark columns (22)
# --------------------------------------------------------------------------- #

COL_AA_INDEX = "Artificial Analysis Intelligence Index"

BENCHMARK_COLUMNS = [
    COL_AA_INDEX,
    "ArtificialAnalysisOmniscience Index",
    "AA-LCR (Long Context Reasoning)",
    "AA-OmniscienceAccuracy",
    "AA-OmniscienceNon-HallucinationRate",
    "AIME 2024 (Competition Math)",
    "AIME 2025 (Competition Math)",
    "APEX-Agents-AA",
    "Chatbot Arena",
    "CritPt (Physics Reasoning)",
    "GDPval-AA",
    "GPQA Diamond (Scientific Reasoning)",
    "HumanEval (Coding)",
    "Humanity's Last Exam (Reasoning & Knowledge)",
    "IFBench (Instruction Following)",
    "LiveCodeBench (Coding)",
    "MMLU-Pro (Reasoning & Knowledge)",
    "MMMU-Pro (Visual Reasoning)",
    "Math 500 (Competition Math)",
    "SciCode (Coding)",
    "Terminal-Bench Hard (Agentic Coding & Terminal Use)",
    "\U0001d70f²-Bench Telecom (Agentic Tool Use)",
]

#: Benchmarks whose published scale is *not* a 0-100 percentage.
#: ``ArtificialAnalysisOmniscience Index`` takes negative values in the file
#: (e.g. -11, written with a Unicode minus sign), so it is never used as a
#: capability score on its own.
NON_PERCENT_BENCHMARKS = ("ArtificialAnalysisOmniscience Index",)

# --------------------------------------------------------------------------- #
# Task types -> benchmark mapping
# --------------------------------------------------------------------------- #
# Each entry gives the *specialised* benchmarks for the task family, with
# weights, plus whether falling back to the general intelligence index is
# acceptable. The mapping is a documented modelling choice, not a dataset fact
# (see docs/METHODOLOGY.md, section "Capability model"). No dataset has a
# translation or administrative-writing benchmark, so those task types declare
# `proxy_only=True` and the UI labels their score as a proxy.

TASK_TYPES: dict[str, dict] = {
    "coding": {
        "label": "Programmation",
        "benchmarks": {
            "LiveCodeBench (Coding)": 0.5,
            "SciCode (Coding)": 0.3,
            "HumanEval (Coding)": 0.2,
        },
        "proxy_only": False,
    },
    "math": {
        "label": "Mathématiques",
        "benchmarks": {
            "AIME 2025 (Competition Math)": 0.5,
            "Math 500 (Competition Math)": 0.3,
            "AIME 2024 (Competition Math)": 0.2,
        },
        "proxy_only": False,
    },
    "reasoning": {
        "label": "Raisonnement complexe",
        "benchmarks": {
            "GPQA Diamond (Scientific Reasoning)": 0.45,
            "Humanity's Last Exam (Reasoning & Knowledge)": 0.35,
            "MMLU-Pro (Reasoning & Knowledge)": 0.20,
        },
        "proxy_only": False,
    },
    "instruction_following": {
        "label": "Respect des instructions",
        "benchmarks": {"IFBench (Instruction Following)": 1.0},
        "proxy_only": False,
    },
    "long_context": {
        "label": "Contexte long / synthèse de documents",
        "benchmarks": {"AA-LCR (Long Context Reasoning)": 1.0},
        "proxy_only": False,
    },
    "summarization": {
        "label": "Résumé de documents",
        "benchmarks": {
            "AA-LCR (Long Context Reasoning)": 0.6,
            "IFBench (Instruction Following)": 0.4,
        },
        "proxy_only": False,
    },
    "extraction": {
        "label": "Extraction d'informations",
        "benchmarks": {
            "IFBench (Instruction Following)": 0.4,
            "AA-OmniscienceNon-HallucinationRate": 0.35,
            "AA-OmniscienceAccuracy": 0.25,
        },
        "proxy_only": False,
    },
    "factual_qa": {
        "label": "Questions factuelles",
        "benchmarks": {
            "AA-OmniscienceAccuracy": 0.6,
            "AA-OmniscienceNon-HallucinationRate": 0.4,
        },
        "proxy_only": False,
    },
    "agentic_tool_use": {
        "label": "Agents / usage d'outils",
        "benchmarks": {
            "Terminal-Bench Hard (Agentic Coding & Terminal Use)": 0.4,
            "\U0001d70f²-Bench Telecom (Agentic Tool Use)": 0.4,
            "APEX-Agents-AA": 0.2,
        },
        "proxy_only": False,
    },
    "professional_task": {
        "label": "Tâche professionnelle (GDPval)",
        "benchmarks": {"GDPval-AA": 1.0},
        "proxy_only": False,
    },
    "visual_reasoning": {
        "label": "Raisonnement visuel",
        "benchmarks": {"MMMU-Pro (Visual Reasoning)": 1.0},
        "proxy_only": False,
    },
    "physics": {
        "label": "Physique avancée",
        "benchmarks": {"CritPt (Physics Reasoning)": 1.0},
        "proxy_only": False,
    },
    # ---- task families with NO dedicated benchmark in the dataset -----------
    "translation": {
        "label": "Traduction (proxy)",
        "benchmarks": {
            "IFBench (Instruction Following)": 0.5,
            "MMLU-Pro (Reasoning & Knowledge)": 0.5,
        },
        "proxy_only": True,
    },
    "writing": {
        "label": "Rédaction / administratif (proxy)",
        "benchmarks": {"IFBench (Instruction Following)": 1.0},
        "proxy_only": True,
    },
    "general": {
        "label": "Tâche générale",
        "benchmarks": {},  # general index only
        "proxy_only": True,
    },
}

#: Fallback used when no specialised benchmark is available for a model.
#: Rescaled from the published index to a 0-100 comparable score; the flag
#: ``capability_is_proxy`` is raised whenever this path is taken.
GENERAL_CAPABILITY_COLUMN = COL_AA_INDEX

# --------------------------------------------------------------------------- #
# Modelling defaults
# --------------------------------------------------------------------------- #

#: Official output-length categories documented in the cahier des charges.
OFFICIAL_QUERY_LENGTHS = (300, 1000, 1500, 2000)

#: Minimum share of a task family's benchmark weight that must be published for
#: a model before its specialised score is trusted.  Averaging only the
#: benchmarks that happen to exist would otherwise inflate models that lack the
#: hardest benchmark of the family (e.g. a "reasoning" score built on GPQA alone,
#: without Humanity's Last Exam).
DEFAULT_MIN_COVERAGE = 0.5

#: k in  E_robust = mean + k * std.  NOT a confidence interval (see LIMITATIONS).
DEFAULT_ROBUST_K = 1.0

#: Number of tasks that may run concurrently in the scheduling model.
DEFAULT_CONCURRENCY = 2

#: Time resolution of the CP-SAT scheduling model, in deciseconds.
TIME_SCALE = 10          # 1 unit = 0.1 s
ENERGY_SCALE = 1000      # 1 unit = 1 mWh
CARBON_SCALE = 1000      # 1 unit = 1 mgCO2e
WATER_SCALE = 100        # 1 unit = 0.01 mL
CAPABILITY_SCALE = 100   # 1 unit = 0.01 capability point

ENV_SCALES = {"energy": ENERGY_SCALE, "carbon": CARBON_SCALE, "water": WATER_SCALE}

# Branding
BRAND = {
    "name": "GreenMission AI",
    "tagline": "Intelligent LLM Resource Optimizer",
    "primary": "#0E7C66",
    "primary_dark": "#075245",
    "primary_light": "#5FC8AE",
    "accent": "#C9A227",
    "ink": "#102A26",
    "muted": "#5A7470",
    "surface": "#F4F8F6",
    "danger": "#B3402F",
    "warning": "#C97B1E",
    "ok": "#2E7D32",
}
