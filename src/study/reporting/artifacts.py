"""Saved research artefact helpers for tables and run manifests."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pandas as pd

from study.config import REPORTS_DIR


def slugify(value: str) -> str:
    """Convert a human title into a filesystem-safe slug."""
    lowered = value.strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", lowered)
    return cleaned.strip("_")


def save_dataframe_csv(
    df: pd.DataFrame,
    category: str,
    name: str,
    root_dir: Path | None = None,
) -> str | None:
    """Save a dataframe as a CSV artefact and return its path."""
    if df.empty:
        return None

    base_dir = root_dir or REPORTS_DIR
    target_dir = base_dir / category
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"{slugify(name)}.csv"
    df.to_csv(target_path, index=False)
    return str(target_path)


def save_named_tables(
    tables: dict[str, pd.DataFrame],
    category: str,
    root_dir: Path | None = None,
) -> dict[str, str]:
    """Save a bundle of named dataframes to disk."""
    saved: dict[str, str] = {}
    for name, df in tables.items():
        saved_path = save_dataframe_csv(df, category=category, name=name, root_dir=root_dir)
        if saved_path:
            saved[name] = saved_path
    return saved


def save_manifest(
    manifest: dict[str, object],
    name: str = "run_manifest",
    root_dir: Path | None = None,
) -> str:
    """Save a JSON manifest describing artefacts produced by a run."""
    base_dir = root_dir or REPORTS_DIR
    target_path = base_dir / f"{slugify(name)}.json"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return str(target_path)


def save_markdown_report(
    title: str,
    sections: list[tuple[str, list[str]]],
    name: str = "study_run_summary",
    root_dir: Path | None = None,
) -> str:
    """Save a lightweight markdown summary for a study run."""
    base_dir = root_dir or REPORTS_DIR
    target_path = base_dir / f"{slugify(name)}.md"
    target_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [f"# {title}", ""]
    for heading, body_lines in sections:
        lines.append(f"## {heading}")
        lines.append("")
        for line in body_lines:
            lines.append(f"- {line}")
        lines.append("")

    target_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return str(target_path)
