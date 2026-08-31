# Survival Analysis Module

The `survival_analysis` module provides a Python interface to R's `coxph` for fitting Cox Proportional Hazards models. It wraps R's `survival`, `emmeans`, and `adjustedCurves` packages via `rpy2`.

## Requirements

### Python
- `rpy2`

### R packages
```r
install.packages(c("survival", "emmeans", "adjustedCurves", "riskRegression"))
```

- `survival` — Cox PH model fitting (`coxph`, `survfit`)
- `emmeans` — estimated marginal means and contrasts
- `adjustedCurves` — covariate-adjusted survival curves
- `riskRegression` — required by `adjustedCurves` for the `"direct"` standardization method

## Overview

The module provides two classes:

- **`CoxPHModel`** — general-purpose Cox PH wrapper that takes any R-style formula
- **`YlmCoxPHModel`** — subclass with defaults tuned for YLM lifespan data (as returned by `plotting_tools.get_results_as_df()`)

```python
from yeast_lifespan_machine.analysis.survival_analysis import CoxPHModel, YlmCoxPHModel
```

## Constructor

```python
model = CoxPHModel(
    df,                          # pandas DataFrame of lifespan observations
    formula="gene * media",      # right-hand side of the R formula
    duration_col="T",            # column with the time/duration variable
    event_col="E",               # boolean column (True = event observed)
)
```

The left-hand side of the formula (`Surv(duration_col, event_col)`) is constructed automatically. Only the right-hand side needs to be supplied.

### Formula examples

| Formula string | Meaning |
|---|---|
| `"gene"` | Single factor |
| `"gene + media"` | Additive (main effects only) |
| `"gene * media"` | Full interaction (gene + media + gene:media) |
| `"gene + media + cluster(experiment)"` | Clustered standard errors by experiment |
| `"gene * media + strata(batch)"` | Stratified baseline hazard by batch |

### NA coefficient detection

If the fitted model has `NA` coefficients (usually because the design matrix is not fully balanced), the constructor raises a `ValueError` with the names of the offending terms.

## Methods

### `summary()`

Returns the coefficient table from the fitted Cox model, with parsed term names and confidence intervals.

```python
model.summary()
```

| term | coef | coef_lower_ci | coef_upper_ci | exp_coef | se_coef | z | p |
|------|------|---------------|---------------|----------|---------|---|---|
| gene=sir2d | 0.45 | 0.30 | 0.60 | 1.57 | 0.08 | 5.6 | 2e-08 |
| media=DR | -0.22 | -0.35 | -0.09 | 0.80 | 0.07 | -3.1 | 0.002 |
| gene=sir2d:media=DR | 0.10 | -0.12 | 0.32 | 1.11 | 0.11 | 0.9 | 0.37 |

- `coef` — log hazard ratio
- `exp_coef` — hazard ratio
- `coef_lower_ci`, `coef_upper_ci` — 95% confidence interval on the log hazard ratio
- Raw R term names (e.g. `genesir2d`) are automatically parsed into `gene=sir2d` form

---

### `adjusted_median_survival(quantile=0.5, variable=None)`

Returns a DataFrame with the covariate-adjusted survival time at a given survival probability for each group, with 95% confidence intervals. Uses `adjustedCurves` internally.

```python
# Default: median survival (50th percentile)
medians = model.adjusted_median_survival()
```

| gene | duration | lower_ci | upper_ci |
|------|----------|----------|----------|
| WT   | 25.0     | 23.0     | 28.0     |
| sir2d | 15.0    | 13.0     | 18.0     |

```python
# 75th percentile (age at which 75% of cells survive)
q75 = model.adjusted_median_survival(quantile=0.75)

# Stratify by a specific variable
medians = model.adjusted_median_survival(variable="media")

# Stratify by multiple variables (requires interaction in formula)
medians = model.adjusted_median_survival(variable=["gene", "media"])
```

When passing a list of variables with an additive formula (no `*`), a warning is issued because the per-combination estimates come from a separate interaction model.

---

### `adjusted_survival_table(variable=None, conf_int=True)`

Returns a DataFrame of covariate-adjusted (marginalised) survival curves, computed via the R `adjustedCurves` package using the direct standardization method. These curves average over all other covariates.

```python
table = model.adjusted_survival_table()
```

| time | survival | group | lower_ci | upper_ci |
|------|----------|-------|----------|----------|
| 1    | 0.99     | WT    | 0.98     | 1.00     |
| 2    | 0.97     | WT    | 0.95     | 0.99     |
| ...  | ...      | ...   | ...      | ...      |

```python
# Stratify by media instead of the first predictor
table = model.adjusted_survival_table(variable="media")

# Skip confidence intervals for faster computation
table = model.adjusted_survival_table(conf_int=False)
```

---

### `predict_survival_table(variable=None, conf_int=True)`

Returns predicted survival curves from the Cox model via `survfit`. Unlike `adjusted_survival_table`, these are model predictions at specific covariate values (other predictors set to their mode) rather than marginalised estimates.

```python
# Predicted curves for each gene (other predictors at mode)
table = model.predict_survival_table(variable="gene")

# Predicted curves for each gene/media combination
table = model.predict_survival_table(variable=["gene", "media"])
```

The output format is the same as `adjusted_survival_table`.

**When to use which:**
- `adjusted_survival_table` — for population-averaged estimates that properly marginalize over other covariates. Best for reporting and comparing groups.
- `predict_survival_table` — for model-predicted curves at specific covariate values. Handles multiple variables and `strata()` terms without requiring `adjustedCurves`.

---

### `plot_adjusted_survival_curves(variable=None, ...)`

Plots the covariate-adjusted survival curves from `adjusted_survival_table()`.

```python
# Basic plot
ax = model.plot_adjusted_survival_curves()

# Stratify by a specific variable
ax = model.plot_adjusted_survival_curves(variable="media")

# Plot on existing axes with custom colours
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
model.plot_adjusted_survival_curves(ax=ax, palette=["#e41a1c", "#377eb8"])
```

Parameters:
- `variable` — column(s) to stratify by (defaults to first predictor)
- `ax` — matplotlib Axes (creates new figure if `None`)
- `ci` — show 95% confidence bands (default `True`)
- `ci_alpha` — transparency of CI bands (default `0.2`)
- `palette` — list of colour strings
- `legend` — show legend (default `True`)

CI band shading matches the corresponding line colour.

---

### `plot_predicted_survival_curves(variable=None, ...)`

Plots the predicted survival curves from `predict_survival_table()`. Same parameters as `plot_adjusted_survival_curves`.

```python
# Plot predicted curves for each gene/media combination
ax = model.plot_predicted_survival_curves(variable=["gene", "media"])
```

---

### `comparisons(specs=None, method="pairwise", adjust="fdr")`

Tests for significant differences between groups using `emmeans` contrasts on the log-hazard scale. Returns effect sizes, confidence intervals, and adjusted p-values.

```python
# All pairwise comparisons across all predictor combinations
results = model.comparisons()
```

| contrast         | estimate | SE   | z.ratio | p.value | hazard_ratio |
|------------------|----------|------|---------|---------|--------------|
| WT - sir2d       | -0.45    | 0.12 | -3.75   | 0.001   | 0.64         |

The `estimate` column is on the log-hazard-ratio scale. The `hazard_ratio` column (`exp(estimate)`) is added automatically.

#### Comparison methods

```python
# Pairwise (default)
model.comparisons(method="pairwise")

# Each treatment vs. the first level (control)
model.comparisons(method="trt.vs.ctrl")

# Consecutive comparisons (level 1 vs 2, 2 vs 3, ...)
model.comparisons(method="consec")

# Reverse pairwise
model.comparisons(method="revpairwise")
```

#### Controlling which variables to compare

```python
# Compare only across gene (averaging over media)
model.comparisons(specs=["gene"])

# Compare gene levels separately for each media
model.comparisons(specs="~ gene | media")
```

#### P-value adjustment

```python
# Benjamini-Hochberg FDR (default)
model.comparisons(adjust="fdr")

# Bonferroni
model.comparisons(adjust="bonferroni")

# No adjustment
model.comparisons(adjust="none")
```

---

## Full example

```python
import pandas as pd
from yeast_lifespan_machine.analysis.survival_analysis import CoxPHModel

# Load lifespan data
df = pd.read_csv("lifespans.csv")

# Prepare the event column if needed
df["E"] = df["event_type"].str.contains("x")

# Fit the model (duration_col defaults to "T", event_col defaults to "E")
model = CoxPHModel(df, formula="gene * media")

# Inspect coefficients
print(model.summary())

# Get adjusted median lifespans with confidence intervals
medians = model.adjusted_median_survival()
print(medians)

# Plot adjusted survival curves
ax = model.plot_adjusted_survival_curves(variable="gene")

# Plot predicted curves for each gene/media combination
ax = model.plot_predicted_survival_curves(variable=["gene", "media"])

# Test for differences
results = model.comparisons(specs=["gene"], method="trt.vs.ctrl")
print(results[["contrast", "hazard_ratio", "p.value"]])

# Get the full adjusted survival table
table = model.adjusted_survival_table(variable="gene")
print(table.head(10))
```

---

## `YlmCoxPHModel`

A convenience subclass of `CoxPHModel` designed for DataFrames returned by `plotting_tools.get_results_as_df()`. It automatically handles three things that would otherwise require manual preparation:

1. **Event column** — creates `E` from `event_type` (True where it contains `"x"`)
2. **Cluster column** — creates `experiment_channel` by combining `experiment` and `channel`
3. **Default formula** — `strain * media + cluster(experiment_channel)`

```python
from yeast_lifespan_machine.analysis.survival_analysis import YlmCoxPHModel
from yeast_lifespan_machine.analysis.plotting_tools import get_results_as_df

# Get data from the database
df = get_results_as_df(
    catcher__experiment__name="20240101_Lifespans",
    score__gt=0.5,
)

# One line -- no manual column prep needed
model = YlmCoxPHModel(df)

# All CoxPHModel methods work as usual
print(model.summary())
medians = model.adjusted_median_survival()
model.plot_adjusted_survival_curves(variable="strain")
model.plot_predicted_survival_curves(variable=["strain", "media"])
results = model.comparisons(specs=["strain"], method="trt.vs.ctrl")
```

### Overriding defaults

```python
# Custom formula (still auto-creates E and experiment_channel)
model = YlmCoxPHModel(df, formula="strain + cluster(experiment_channel)")

# Use a different duration metric
model = YlmCoxPHModel(df, duration_col="tls")

# If your DataFrame already has an E column, it won't be overwritten
df["E"] = df["score"] > 0.8  # custom event definition
model = YlmCoxPHModel(df)
```

### What it expects

The input DataFrame should have these columns (all present in `get_results_as_df()` output):

| Column | Used for |
|---|---|
| `strain` | Predictor variable (from formula) |
| `media` | Predictor variable (from formula) |
| `experiment` | Combined with `channel` to form the cluster term |
| `channel` | Combined with `experiment` to form the cluster term |
| `bud_cnt` | Duration/time variable (default) |
| `event_type` | Used to create the event indicator `E` |

## Relationship to `ylm_statistics`

This module replaces the functionality in `ylm_statistics.py`. Key differences:

- **Class-based**: the model is fitted once and reused across all queries
- **Formula-driven**: clustering, stratification, and interactions are controlled via the formula string rather than separate arguments
- **`adjustedCurves`**: survival curves use the `adjustedCurves` R package for proper covariate adjustment via direct standardization
- **Predicted curves**: `predict_survival_table` provides `survfit`-based predictions as an alternative to marginalised curves
- **Flexible comparisons**: the `comparisons()` method supports any `emmeans` contrast method, not just pairwise
