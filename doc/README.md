# Documentation

This folder holds some limited documentation we've found useful for various
parts of the Yeast Lifespan Machine codebase. It is **not comprehensive** and is
provided **as-is** — it covers only a handful of topics, but may be helpful.

## Contents

- [`annotate_dataframe_with_event.md`](annotate_dataframe_with_event.md) —
  using `annotate_dataframe_with_event`, a general-purpose helper for annotating
  a dataframe with custom event detectors.
- [`survival_analysis.md`](survival_analysis.md) — the `survival_analysis`
  module: a Python interface (via `rpy2`) to R's `coxph` / `survival` /
  `emmeans` / `adjustedCurves` for Cox proportional-hazards models.
- [`zarr_unified_access.md`](zarr_unified_access.md) — the unified image-access
  layer and why the project uses Zarr.
