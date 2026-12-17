# NBA player thresholds and historical snapshots

A player can generate many threshold rows in one game. A training cutoff therefore needs to be defined on distinct dates. The [snapshot test](tests/test_leakage_adjusted.py) checks that observations from five previous dates survive and every row on the forecast date is excluded.

- [Threshold construction](src/study/analysis/prop_consistency.py)
- [Chronological comparisons](src/study/analysis/leakage_adjusted.py)
- [Study runner](scripts/run_study.py)

Run `PYTHONPATH=src python -m pytest tests` from the project root.


## Repository Shape

```text
config/              Runtime configuration
data/                Raw, interim, and processed datasets
output/              Logs, figures, and reports
scripts/             Thin entry-point scripts
src/study/io/        Loading, paths, schema helpers
src/study/prep/      Cleaning and feature preparation
src/study/analysis/  Research analysis modules
src/study/modeling/  Modeling and forecasting modules
src/study/backtest/  Backtest logic and metrics
src/study/reporting/ Console, tables, plots, and report export
src/study/pipeline/  End-to-end orchestration
tests/               Test suite
```

## Intended Design

- `analysis` computes results
- `reporting` formats and displays results
- `pipeline` controls step order and artifact flow

The console output is treated as the public interface of the study.

## Plot Guide

Plot structure guidance for the refactor lives in [docs/PLOT_GUIDE.md](docs/PLOT_GUIDE.md).
