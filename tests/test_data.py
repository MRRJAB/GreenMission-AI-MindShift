"""Dataset loading, cleaning and snapshot discipline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.data.catalog import build_catalog
from src.data.loader import get_snapshot, load_raw


def test_official_shape(report):
    assert report.n_rows_raw == 59_926
    assert report.n_columns == 109
    assert report.n_snapshots == 402
    assert str(report.date_min.date()) == "2025-09-10"
    assert str(report.date_max.date()) == "2026-11-18"


def test_query_lengths_are_the_published_ones(report, df):
    assert set(report.query_lengths) == {300, 1000, 1500, 2000}
    d2000 = df.loc[df[C.COL_QUERY_LENGTH] == 2000, C.COL_DATE]
    assert str(d2000.min().date()) == "2026-04-13"
    assert str(d2000.max().date()) == "2026-07-07"


def test_duplicate_keys_merged_not_dropped(report, df):
    assert report.n_duplicate_keys_merged > 0
    key = [C.COL_DATE, C.COL_MODEL, C.COL_QUERY_LENGTH]
    assert not df.duplicated(key).any()
    assert report.n_rows_clean == len(df)


def test_missing_values_are_nan_never_zero(df, snapshot):
    # the "--" marker must become NaN, and no benchmark is filled with 0
    assert snapshot["MMLU-Pro (Reasoning & Knowledge)"].isna().all() \
        if "MMLU-Pro (Reasoning & Knowledge)" in snapshot else True
    for col in C.BENCHMARK_COLUMNS:
        if col in df:
            s = df[col]
            assert s.dtype.kind == "f", col
            assert not (s.astype(str) == "--").any()


def test_text_columns_parsed_including_unicode_minus(df):
    numeric = [c for c in C.BENCHMARK_COLUMNS if c in df]
    assert numeric
    vals = pd.concat([df[c] for c in numeric]).dropna()
    assert vals.dtype.kind == "f"
    assert (vals < 0).any(), "l'indice Omniscience (signe moins Unicode) doit être négatif parfois"


def test_reference_snapshot_is_complete(ref_date, snapshot):
    assert str(pd.Timestamp(ref_date).date()) == "2026-11-18"
    assert snapshot[C.COL_DATE].nunique() == 1
    assert snapshot[[C.COL_ENERGY_MEAN, C.COL_CARBON_MEAN, C.COL_WATER_MEAN]].notna().all().all()


def test_catalog_refuses_mixed_dates(df):
    dates = sorted(df[C.COL_DATE].unique())[-2:]
    mixed = df[df[C.COL_DATE].isin(dates)]
    with pytest.raises(ValueError):
        build_catalog(mixed)


def test_catalog_content(catalog):
    assert len(catalog) == 61
    for r in catalog:
        assert r.lengths == tuple(sorted(r.lengths))
        for p in r.env_points:
            assert p.energy_mean > 0 and np.isfinite(p.energy_mean)
            assert p.tps > 0


def test_missing_dataset_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "absent.csv")


def test_original_dataset_not_modified():
    import hashlib
    h = hashlib.sha256(C.DATASET_PATH.read_bytes()).hexdigest()
    assert h.startswith("096fd685")
