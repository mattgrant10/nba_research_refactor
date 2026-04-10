"""Tabular output formatting and dataframe previews."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from tabulate import tabulate

from study.reporting.console import print_section, style_text
from study.reporting.logging_utils import get_logger


logger = get_logger(__name__)
_TITLE_SUFFIX = ""


@dataclass(slots=True)
class TableConfig:
    """Display rules for console dataframe rendering."""

    max_rows: int = 20
    max_cols: int | None = None
    cols_per_chunk: int = 12
    tablefmt: str = "grid"
    float_precision: int = 2
    show_index: bool = True
    string_max_width: int = 40


DEFAULT_TABLE_CONFIG = TableConfig()


def set_title_suffix(suffix: str | None) -> None:
    """Set a suffix appended to table titles."""
    global _TITLE_SUFFIX
    _TITLE_SUFFIX = suffix or ""


def _with_suffix(title: str) -> str:
    if not _TITLE_SUFFIX or _TITLE_SUFFIX in title:
        return title
    return f"{title}\n{_TITLE_SUFFIX}"


def _prepare_display_df(df: pd.DataFrame, config: TableConfig) -> pd.DataFrame:
    display_df = df.copy()

    numeric_cols = display_df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        display_df[numeric_cols] = display_df[numeric_cols].round(config.float_precision)

    for col in display_df.columns:
        if pd.api.types.is_object_dtype(display_df[col]) or pd.api.types.is_string_dtype(display_df[col]):
            display_df[col] = display_df[col].astype(str).str.slice(stop=config.string_max_width)

    return display_df


def _select_columns(df: pd.DataFrame, config: TableConfig) -> list[str]:
    if config.max_cols is None or len(df.columns) <= config.max_cols:
        return df.columns.tolist()
    return df.columns[: config.max_cols].tolist()


def _select_rows(df: pd.DataFrame, config: TableConfig) -> pd.DataFrame:
    if len(df) <= config.max_rows:
        return df

    head_rows = config.max_rows // 2
    tail_rows = config.max_rows - head_rows
    spacer = pd.DataFrame([["..."] * len(df.columns)], columns=df.columns)
    return pd.concat([df.head(head_rows), spacer, df.tail(tail_rows)], ignore_index=True)


def _iter_column_chunks(columns: list[str], cols_per_chunk: int) -> list[list[str]]:
    return [columns[idx:idx + cols_per_chunk] for idx in range(0, len(columns), cols_per_chunk)]


def display_dataframe(
    df: pd.DataFrame,
    title: str = "DataFrame",
    config: TableConfig | None = None,
) -> None:
    """Display a dataframe in a console-friendly way."""
    table_config = config or DEFAULT_TABLE_CONFIG
    title = _with_suffix(title)

    print_section(title, width=80)
    logger.info("Shape: %s rows x %s columns", f"{df.shape[0]:,}", df.shape[1])

    if df.empty:
        logger.warning("DataFrame is empty.")
        return

    logger.info("Columns: %s", ", ".join(df.columns.tolist()))

    display_df = _prepare_display_df(df, table_config)
    selected_cols = _select_columns(display_df, table_config)
    selected_df = _select_rows(display_df[selected_cols], table_config)

    chunks = _iter_column_chunks(selected_cols, table_config.cols_per_chunk)
    for chunk_idx, chunk_cols in enumerate(chunks, start=1):
        if len(chunks) > 1:
            print()
            print(style_text(f"CHUNK {chunk_idx}/{len(chunks)}: {', '.join(chunk_cols)}", "accent"))
        print()
        print(
            tabulate(
                selected_df[chunk_cols],
                headers="keys",
                tablefmt=table_config.tablefmt,
                showindex=table_config.show_index,
            )
        )
        print()


def display_summary_stats(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    title: str = "Summary Statistics",
    config: TableConfig | None = None,
) -> None:
    """Display numeric summary statistics in a console-friendly way."""
    table_config = config or DEFAULT_TABLE_CONFIG
    stats_cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()

    print_section(_with_suffix(title), width=80)

    if not stats_cols:
        logger.warning("No numeric columns available for summary statistics.")
        return

    stats_df = df[stats_cols].describe().T
    stats_df["missing"] = df[stats_cols].isna().sum()
    stats_df["missing_pct"] = (df[stats_cols].isna().sum() / len(df) * 100).round(table_config.float_precision)
    stats_df["unique"] = df[stats_cols].nunique()

    display_df = _prepare_display_df(stats_df.reset_index().rename(columns={"index": "column"}), table_config)
    print()
    print(
        tabulate(
            display_df,
            headers="keys",
            tablefmt=table_config.tablefmt,
            showindex=False,
        )
    )
    print()


def print_table(
    df: pd.DataFrame,
    title: str,
    config: TableConfig | None = None,
) -> None:
    """Alias for dataframe display when a table-shaped object is already prepared."""
    display_dataframe(df, title=title, config=config)
