#!/usr/bin/env python3
"""Alias entry point for the refactored pipeline."""

import argparse

from study.pipeline.study_pipeline import main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the NBA research refactor pipeline.")
    parser.add_argument(
        "--input",
        dest="input_path",
        default=None,
        help="Path to the raw CSV/XLSX input file.",
    )
    parser.add_argument(
        "--start-date",
        default=None,
        help="Inclusive lower date bound in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Inclusive upper date bound in YYYY-MM-DD format.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(
        main(
            input_path=args.input_path,
            start_date=args.start_date,
            end_date=args.end_date,
        )
    )
