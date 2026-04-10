"""Tests for saved reporting artefacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from study.reporting.artifacts import (
    save_manifest,
    save_markdown_report,
    save_named_tables,
    slugify,
)


def test_slugify_creates_stable_file_safe_names() -> None:
    assert slugify("Broad Raw-Value Dependence") == "broad_raw_value_dependence"


def test_save_named_tables_writes_non_empty_tables(tmp_path: Path) -> None:
    saved = save_named_tables(
        {
            "summary table": pd.DataFrame({"a": [1], "b": [2]}),
            "empty table": pd.DataFrame(),
        },
        category="tables",
        root_dir=tmp_path,
    )

    assert "summary table" in saved
    assert "empty table" not in saved
    assert (tmp_path / "tables" / "summary_table.csv").exists()


def test_save_manifest_and_markdown_report(tmp_path: Path) -> None:
    manifest_path = save_manifest({"saved_tables": 3, "saved_figures": 2}, root_dir=tmp_path, name="test_manifest")
    report_path = save_markdown_report(
        title="Study Summary",
        sections=[("Artifacts", ["Saved tables: 3", "Saved figures: 2"])],
        root_dir=tmp_path,
        name="test_report",
    )

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    report_text = Path(report_path).read_text(encoding="utf-8")

    assert manifest["saved_tables"] == 3
    assert "# Study Summary" in report_text
    assert "- Saved figures: 2" in report_text
