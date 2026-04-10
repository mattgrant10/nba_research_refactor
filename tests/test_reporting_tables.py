"""Tests for console-table helpers."""

from __future__ import annotations

import pandas as pd

from study.reporting.tables import TableConfig, _select_rows


def test_select_rows_inserts_spacer_for_large_frames() -> None:
    df = pd.DataFrame({"a": list(range(30))})
    trimmed = _select_rows(df, TableConfig(max_rows=10))

    assert len(trimmed) == 11
    assert trimmed.iloc[5, 0] == "..."
