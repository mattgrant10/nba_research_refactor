"""Smoke tests for the refactor scaffold."""

from study.pipeline.study_pipeline import main


def test_pipeline_main_returns_zero() -> None:
    assert main() == 0
