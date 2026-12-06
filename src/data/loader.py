"""Loading and cleaning of ``master_environmental_dataset.csv``.

Cleaning rules applied here (all of them reversible and logged, never silent):

1. ``--`` / ``-`` / empty strings become ``NaN``.  The file uses ``--`` as its
   "not measured" marker; read naively it would become the string ``"--"`` and
   silently poison every numeric column.
2. Benchmark columns are stored as percentage strings (``"85%"``).  They are
   parsed to floats on a 0-100 scale.  The Unicode minus sign ``U+2212`` used by
   ``ArtificialAnalysisOmniscience Index`` is normalised to ASCII ``-``.
3. ``MedianTokens/s`` and the other throughput columns are stored as text and
   parsed to float.
4. ``SnapshotDate`` is parsed with the explicit ``%m/%d/%Y`` format of the file.
5. ``ContextWindow`` (``"128k"``, ``"1m"``) is parsed to an integer token count
   in a *new* column; the original text column is preserved.
6. Missing values are **never** replaced by zero.  They stay ``NaN`` and the
   catalog builder reports them.
7. 519 rows of the file share the key ``(SnapshotDate, Model, Query Length)``
   with a different row (only DeepSeek-hosted models, two independent source
   entries with genuinely different values).  They are collapsed by taking the
   mean of the numeric columns, and ``n_source_rows`` records how many rows
   were merged so the user can see it.

The original CSV in ``data/`` is never modified.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as C

NA_TOKENS = ["--", "-", "", " ", "N/A", "NA", "n/a", "null", "None"]

#: Columns stored as text in the file but numeric in meaning.
_TEXT_NUMERIC_COLUMNS = tuple(C.BENCHMARK_COLUMNS) + (
    "MedianTokens/s", "P5Tokens/s", "P25Tokens/s", "P75Tokens/s", "P95Tokens/s",
)


def _to_numeric(series: pd.Series) -> pd.Series:
    """Parse a text column that holds numbers, percentages or Unicode minus."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = (
        series.astype("string")
        .str.replace("−", "-", regex=False)   # Unicode MINUS SIGN
        .str.replace("–", "-", regex=False)   # EN DASH
        .str.replace("%", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def parse_context_window(value) -> float:
    """``"128k"`` -> 128000, ``"1m"`` -> 1000000, anything else -> NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("nan")
    text = str(value).strip().lower()
    if not text:
        return float("nan")
    multiplier = 1
    if text.endswith("k"):
        multiplier, text = 1_000, text[:-1]
    elif text.endswith("m"):
        multiplier, text = 1_000_000, text[:-1]
    try:
        return float(text) * multiplier
    except ValueError:
        return float("nan")


@dataclasses.dataclass(frozen=True)
class LoadReport:
    """Everything that happened while loading, so the UI can show it."""

    path: str
    sha256: str
    n_rows_raw: int
    n_columns: int
    n_rows_clean: int
    n_duplicate_keys_merged: int
    n_exact_duplicate_rows: int
    date_min: pd.Timestamp
    date_max: pd.Timestamp
    n_snapshots: int
    n_models: int
    n_api_ids: int
    n_companies: int
    query_lengths: tuple[int, ...]
    all_nan_columns: tuple[str, ...]
    text_numeric_columns_parsed: tuple[str, ...]

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["date_min"] = str(self.date_min.date())
        d["date_max"] = str(self.date_max.date())
        return d


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_raw(path: str | Path | None = None) -> tuple[pd.DataFrame, LoadReport]:
    """Load and clean the official dataset.

    Raises
    ------
    FileNotFoundError
        If the official dataset is absent.  The project deliberately refuses to
        fall back to synthetic data: synthetic rows exist only inside the unit
        tests and must never be presented as official results.
    """
    path = Path(path) if path is not None else C.DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset officiel introuvable : {path}\n"
            "GreenMission AI ne fonctionne qu'avec master_environmental_dataset.csv. "
            "Placez le fichier dans le dossier data/ (voir README, section Dataset). "
            "Aucune donnée synthétique n'est utilisée en remplacement."
        )

    df = pd.read_csv(
        path,
        low_memory=False,
        na_values=NA_TOKENS,
        keep_default_na=True,
        encoding="utf-8",
    )
    n_rows_raw, n_columns = df.shape
    n_exact_dupes = int(df.duplicated().sum())

    # 2 & 3 - parse text columns that hold numbers
    parsed: list[str] = []
    for col in _TEXT_NUMERIC_COLUMNS:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = _to_numeric(df[col])
            parsed.append(col)

    # Any other object column that is numeric in disguise (defensive).
    protected = set(C.ID_COLUMNS)
    for col in df.columns:
        if col in protected or pd.api.types.is_numeric_dtype(df[col]):
            continue
        candidate = _to_numeric(df[col])
        non_null = df[col].notna().sum()
        if non_null and candidate.notna().sum() >= 0.95 * non_null:
            df[col] = candidate
            parsed.append(col)

    # 4 - dates
    df[C.COL_DATE] = pd.to_datetime(df[C.COL_DATE], format="%m/%d/%Y", errors="coerce")
    if df[C.COL_DATE].isna().any():
        bad = int(df[C.COL_DATE].isna().sum())
        raise ValueError(f"{bad} lignes ont une SnapshotDate illisible (format attendu m/d/Y).")

    # 5 - context window in tokens, original column kept
    df["ContextWindowTokens"] = df[C.COL_CONTEXT_WINDOW].map(parse_context_window)

    # 7 - collapse duplicated keys
    key = [C.COL_DATE, C.COL_MODEL, C.COL_QUERY_LENGTH]
    n_dupe_keys = int(df.duplicated(subset=key).sum())
    if n_dupe_keys:
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        other_cols = [c for c in df.columns if c not in numeric_cols and c not in key]
        agg = {c: "mean" for c in numeric_cols if c not in key}
        agg.update({c: "first" for c in other_cols})
        grouped = df.groupby(key, as_index=False, sort=False).agg(agg)
        counts = df.groupby(key, as_index=False, sort=False).size().rename(
            columns={"size": "n_source_rows"}
        )
        df = grouped.merge(counts, on=key, how="left")
    else:
        df["n_source_rows"] = 1

    all_nan = tuple(c for c in df.columns if df[c].isna().all())

    report = LoadReport(
        path=str(path),
        sha256=_sha256(path),
        n_rows_raw=n_rows_raw,
        n_columns=n_columns,
        n_rows_clean=len(df),
        n_duplicate_keys_merged=n_dupe_keys,
        n_exact_duplicate_rows=n_exact_dupes,
        date_min=df[C.COL_DATE].min(),
        date_max=df[C.COL_DATE].max(),
        n_snapshots=int(df[C.COL_DATE].nunique()),
        n_models=int(df[C.COL_MODEL].nunique()),
        n_api_ids=int(df[C.COL_API_ID].nunique()),
        n_companies=int(df[C.COL_COMPANY].nunique()),
        query_lengths=tuple(sorted(int(v) for v in df[C.COL_QUERY_LENGTH].dropna().unique())),
        all_nan_columns=all_nan,
        text_numeric_columns_parsed=tuple(sorted(set(parsed))),
    )
    return df, report


@functools.lru_cache(maxsize=4)
def load_cached(path: str | None = None) -> tuple[pd.DataFrame, LoadReport]:
    """Process-level cache so the 75 MB file is parsed once per interpreter."""
    df, report = load_raw(path)
    return df, report


# --------------------------------------------------------------------------- #
# Snapshot selection
# --------------------------------------------------------------------------- #

def snapshot_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Per-snapshot coverage table used to choose a defensible reference date."""
    required = [C.COL_ENERGY_MEAN, C.COL_CARBON_MEAN, C.COL_WATER_MEAN,
                C.COL_ENERGY_STD, C.COL_TTFT, C.COL_TPS]
    rows = []
    for date, g in df.groupby(C.COL_DATE, sort=True):
        complete = g[required].notna().all(axis=1)
        lengths_per_model = g.groupby(C.COL_MODEL)[C.COL_QUERY_LENGTH].nunique()
        bench_available = [c for c in C.BENCHMARK_COLUMNS
                           if c in g.columns and g[c].notna().any()]
        rows.append({
            "SnapshotDate": date,
            "n_rows": len(g),
            "n_models": int(g[C.COL_MODEL].nunique()),
            "n_complete_rows": int(complete.sum()),
            "complete_fraction": float(complete.mean()),
            "n_models_multi_length": int((lengths_per_model >= 2).sum()),
            "n_benchmarks_available": len(bench_available),
            "query_lengths": tuple(sorted(int(v) for v in g[C.COL_QUERY_LENGTH].dropna().unique())),
            "aa_index_coverage": float(g[C.COL_AA_INDEX].notna().mean())
            if C.COL_AA_INDEX in g.columns else 0.0,
        })
    return pd.DataFrame(rows)


def choose_reference_snapshot(
    df: pd.DataFrame,
    min_models: int = 30,
    min_benchmarks: int = 8,
    min_complete_fraction: float = 0.9,
) -> tuple[pd.Timestamp, pd.DataFrame]:
    """Pick the most recent snapshot that has sufficient coverage.

    "Sufficient" means: at least ``min_models`` distinct models, at least
    ``min_benchmarks`` benchmark columns with at least one value, and at least
    ``min_complete_fraction`` of rows with a complete environment+performance
    record.  The chosen date is always displayed in the UI; snapshots are never
    mixed silently.
    """
    cov = snapshot_coverage(df)
    eligible = cov[
        (cov["n_models"] >= min_models)
        & (cov["n_benchmarks_available"] >= min_benchmarks)
        & (cov["complete_fraction"] >= min_complete_fraction)
    ]
    if eligible.empty:
        raise ValueError(
            "Aucun snapshot ne satisfait les critères de couverture "
            f"(>= {min_models} modèles, >= {min_benchmarks} benchmarks, "
            f">= {min_complete_fraction:.0%} de lignes complètes)."
        )
    best = eligible.sort_values("SnapshotDate").iloc[-1]
    return best["SnapshotDate"], cov


def get_snapshot(df: pd.DataFrame, date: pd.Timestamp | str) -> pd.DataFrame:
    """Rows of a single snapshot. Never mixes dates."""
    date = pd.Timestamp(date)
    out = df[df[C.COL_DATE] == date].copy()
    if out.empty:
        raise KeyError(f"Snapshot {date.date()} absent du dataset.")
    return out
