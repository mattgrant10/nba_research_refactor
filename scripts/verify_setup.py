#!/usr/bin/env python3
"""Lightweight setup verification for the refactor repository."""

from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    required_dirs = [
        "config",
        "data/raw",
        "data/interim",
        "data/processed",
        "output/logs",
        "output/figures",
        "output/reports",
        "scripts",
        "src/study",
        "tests",
    ]

    missing = [path for path in required_dirs if not (root / path).exists()]
    if missing:
        print("Missing paths:")
        for path in missing:
            print(f"  - {path}")
        return 1

    print("Repository scaffold looks valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
