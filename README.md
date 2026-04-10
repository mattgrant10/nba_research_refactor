# NBA Research Refactor

Console-first refactor of the NBA study workflow.

This repository is intended to preserve the feel of the current study output:

- step-by-step console execution
- structured table printing
- figures shown throughout the run
- saved logs, figures, and reports

The implementation goal is different from the current repository:

- smaller modules
- clear separation between analysis, reporting, and orchestration
- easier testing
- easier iteration without changing the live console experience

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
