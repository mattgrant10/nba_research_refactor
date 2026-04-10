# Plot Guide

This document defines the intended plot structure for the refactored study.

The goal is to preserve the style and analytical feel of the original repository while making plot generation explicit, reusable, and auditable.

## Style Baseline

The plotting layer follows the old repository as the baseline:

- `seaborn` whitegrid style
- `matplotlib` default figure size around `12 x 8`
- smaller, readable font defaults
- saved static figures with stable filenames
- one plot should answer one analytical question

General plotting rule:

- Split by team when the question is about system effects, role structure, team style, or team-specific dependencies.
- Split by player when the question is about reliability of a specific accumulator leg.
- Split by stat type when the question is about comparing prop families.
- Split by stat pair when the question is about dependence.
- Split by date or season segment when the question is about stability or regime change.

## Core Plot Set

### 1. Hit-rate With Confidence-Interval Dot Plot

Primary split:
- stat type

Secondary split:
- team

Tertiary split:
- player

Use:
- league-wide by stat type first
- team-level versions within each stat type
- player-level drill-down for top-ranked findings

### 2. Sample Size Vs Hit Rate Scatter

Primary split:
- stat type

Secondary split:
- team

Optional encoding:
- threshold band

Use:
- league-wide diagnostic first
- team-level small multiples only where sample density is high enough

### 3. Player-Threshold Hit-Rate Heatmap

Primary split:
- team

Secondary split:
- stat type

Inside plot:
- player x threshold

Use:
- one heatmap per team and stat type
- optional league-wide top-player version only if filtered heavily

### 4. Broad Prop-Family Comparison Plot

Primary split:
- team

Secondary split:
- season segment

Overall grouping:
- stat type

Use:
- league overview
- team-by-stat comparison
- early vs mid vs late season comparison

### 5. Rolling Hit-Rate Time Series

Primary split:
- player

Secondary split:
- stat type

Tertiary split:
- team

Use:
- top candidate legs
- team-level prop-family stability

### 6. Lift Heatmap

Primary split:
- dependency class

Secondary split:
- team or stat pair

Dependency classes:
- within-player stat pairs
- teammate pairs
- opponent pairs
- cross-game context-linked pairs

### 7. Conditional Probability Heatmap

Primary split:
- stat pair

Secondary split:
- team

Use:
- directional relationships such as `P(points over | threes over)`
- teammate-driven conditional relationships

### 8. Dependency Network Graph

Primary split:
- team

Secondary split:
- league-wide

Use:
- one network per team
- optional league-wide strongest-edge version only

### 9. Raw-Stat 2D Density Or Hexbin Plot

Primary split:
- stat pair

Secondary split:
- player or team

Tertiary split:
- regime or date period

Use:
- one stat pair at a time
- player-level deep dives for stars
- team-level structural comparison

### 10. Driver-Model Coefficient Plot

Primary split:
- stat type

Secondary split:
- team

Use:
- one coefficient plot per prop family
- optional team-level versions where data is strong enough

## Extra Time-Based Plot Set

### 11. Rolling Lift Time Series

Primary split:
- stat pair or specific leg pair

Secondary split:
- team

### 12. Change-Point Annotated Time Series

Primary split:
- player-stat-threshold

Secondary split:
- team-stat family

### 13. Team-By-Date Prop Panel

Primary split:
- team

Secondary split:
- stat type

### 14. Calendar-Style Heatmap

Primary split:
- team

Secondary split:
- prop family

Axes:
- calendar date or week
- weekday or week number

## Recommended Default Output Pack

### League-Wide Overview

- hit-rate with confidence intervals by stat type
- sample size vs hit rate by stat type
- broad prop-family comparison
- top dependency lift heatmap by stat pair

### Team-Level Pack

- one player-threshold heatmap per team and stat type
- one team-by-date prop panel per team
- one dependency network per team
- one broad prop-family comparison panel per team

### Player-Level Deep-Dive Pack

- rolling hit-rate time series for strongest legs
- change-point time series for strongest legs
- hit-rate with confidence intervals for top player-stat-threshold combinations
- raw-stat density plots for important within-player stat relationships

### Driver / Model Pack

- one coefficient plot per prop family
- optional team-specific coefficient plots
- optional regime-specific effect plots

## Current Refactor Coverage

The current refactor now includes first-pass versions of:

- hit-rate with confidence-interval dot plot
- sample size vs hit rate scatter
- player-threshold heatmaps for top teams and core stat types
- rolling hit-rate time series for top candidate legs
- lift heatmaps by dependency class
- conditional probability heatmaps by dependency class
- broad reliability and dependence summary plots
- driver coefficient plot

The remaining plots from this guide should be treated as the next extension set rather than ad hoc additions.
