"""Survival analysis module providing a Python interface to R's coxph.

This module wraps R's survival and emmeans packages via rpy2 to fit
Cox Proportional Hazards models and extract covariate-adjusted survival
curves, median survival times, and pairwise comparisons.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

try:
    import rpy2.robjects as ro
    from rpy2.robjects import Formula, default_converter, pandas2ri
    from rpy2.robjects.conversion import localconverter
    from rpy2.robjects.packages import importr
except ImportError:
    raise ImportError(
        "rpy2 is required for survival_analysis. "
        "Install it with: pip install rpy2"
    )

logger = logging.getLogger(__name__)

# R package imports
_base = importr("base")
_stats = importr("stats")

try:
    _survival = importr("survival")
except Exception:
    raise RuntimeError(
        "The R 'survival' package is required. "
        "Install it in R with: install.packages('survival')"
    )

try:
    _emmeans = importr("emmeans")
except Exception:
    raise RuntimeError(
        "The R 'emmeans' package is required. "
        "Install it in R with: install.packages('emmeans')"
    )

try:
    _adjustedCurves = importr("adjustedCurves")
except Exception:
    raise RuntimeError(
        "The R 'adjustedCurves' package is required. "
        "Install it in R with: install.packages('adjustedCurves')"
    )


def _to_r_dataframe(df: pd.DataFrame) -> ro.DataFrame:
    """Convert a pandas DataFrame to an R DataFrame with proper types."""
    df = df.copy()
    for col in df.select_dtypes(include="bool").columns:
        df[col] = df[col].astype(int)
    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].astype(np.float64)
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str)
    with localconverter(default_converter + pandas2ri.converter):
        return ro.conversion.py2rpy(df)


def _r_to_pandas(r_obj) -> pd.DataFrame:
    """Convert an R object to a pandas DataFrame."""
    as_data_frame = ro.r("as.data.frame")
    r_df = as_data_frame(r_obj)
    with localconverter(default_converter + pandas2ri.converter):
        return ro.conversion.rpy2py(r_df)


class CoxPHModel:
    """Cox Proportional Hazards model fitted via R's ``coxph``.

    Parameters
    ----------
    df : pd.DataFrame
        Lifespan observation data.
    formula : str
        Right-hand side of an R-style formula describing the model.
        For example: ``"gene * media"`` or ``"gene + media + cluster(experiment)"``.
    duration_col : str
        Column in *df* containing the time/duration variable.
    event_col : str
        Column in *df* containing a boolean event indicator
        (``True`` = event observed, ``False`` = censored).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        formula: str,
        duration_col: str = "T",
        event_col: str = "E",
    ) -> None:
        self.df = df.copy()
        self.formula_rhs = formula
        self.duration_col = duration_col
        self.event_col = event_col

        # Validate inputs
        if duration_col not in self.df.columns:
            raise ValueError(f"duration_col '{duration_col}' not found in DataFrame")
        if event_col not in self.df.columns:
            raise ValueError(f"event_col '{event_col}' not found in DataFrame")

        # Ensure event column is integer (R needs 0/1)
        if self.df[event_col].dtype == bool:
            self.df[event_col] = self.df[event_col].astype(int)

        # Build full formula string
        self._full_formula = (
            f"survival::Surv({duration_col}, {event_col}) ~ {formula}"
        )
        logger.info("Fitting model: %s", self._full_formula)

        # Extract the predictor variable names, excluding Surv terms and
        # variables wrapped in cluster() or strata() which are not true
        # predictors for stratification/comparison purposes.
        import re

        self._r_formula = Formula(self._full_formula)
        _non_predictor_funcs = re.findall(
            r"(?:cluster|strata)\((\w+)\)", formula
        )
        _exclude = {duration_col, event_col} | set(_non_predictor_funcs)
        all_vars = list(_base.all_vars(self._r_formula))
        self._predictor_names = [v for v in all_vars if v not in _exclude]
        self._has_interaction = "*" in formula or ":" in formula

        # If there are multiple predictors, create an interaction column
        # and fit a second model with it so adjustedCurves can stratify
        # by all predictor combinations at once
        self._interaction_col = None
        self._interaction_fit = None
        if len(self._predictor_names) > 1:
            self._interaction_col = ".".join(self._predictor_names)
            self.df[self._interaction_col] = (
                self.df[self._predictor_names]
                .astype(str)
                .agg(".".join, axis=1)
            )

        # Remove unused categories from categorical columns to avoid
        # conversion issues with R
        for col in all_vars:
            if col in self.df.columns and pd.api.types.is_categorical_dtype(self.df[col]):
                self.df[col] = self.df[col].cat.remove_unused_categories()

        # Convert and fit
        self._r_df = _to_r_dataframe(self.df)
        self._fit = _survival.coxph(
            self._r_formula, data=self._r_df, x=True, y=True,
        )

        # Fit the interaction model (replaces predictor terms with
        # the single interaction column, keeps strata/cluster terms)
        if self._interaction_col is not None:
            _aux_terms = re.findall(
                r"(?:cluster|strata)\(\w+\)", formula
            )
            interaction_rhs = self._interaction_col
            if _aux_terms:
                interaction_rhs += " + " + " + ".join(_aux_terms)
            interaction_formula = (
                f"survival::Surv({duration_col}, {event_col}) ~ {interaction_rhs}"
            )
            self._interaction_fit = _survival.coxph(
                Formula(interaction_formula), data=self._r_df, x=True, y=True,
            )

        # Check for NA coefficients (usually from unbalanced design)
        coefs = ro.r("coef")(self._fit)
        na_mask = list(ro.r("is.na")(coefs))
        if any(na_mask):
            na_names = [
                name for name, is_na in zip(coefs.names, na_mask) if is_na
            ]
            raise ValueError(
                f"Model has NA coefficients: {na_names}. "
                "This usually means your design matrix is not fully balanced "
                "(e.g. a factor level has zero observations in some stratum)."
            )

    def _parse_term(self, raw_term: str) -> str:
        """Parse an R coefficient name into a readable ``variable=level`` form.

        For example ``strain_categorysir2d`` becomes
        ``strain_category=sir2d`` and
        ``strain_categorysir2d:media_shortYPD`` becomes
        ``strain_category=sir2d:media_short=YPD``.
        """
        # Get the factor levels from the fitted model
        xlevels = self._fit.rx2("xlevels")
        xlevels_dict: dict[str, list[str]] = {}
        if xlevels != ro.NULL:
            for name in xlevels.names:
                xlevels_dict[name] = list(xlevels.rx2(name))

        def _parse_part(part: str) -> str:
            for var, levels in xlevels_dict.items():
                if part.startswith(var):
                    level = part[len(var):]
                    if level in levels:
                        return f"{var}={level}"
            return part

        parts = raw_term.split(":")
        return ":".join(_parse_part(p) for p in parts)

    def summary(self) -> pd.DataFrame:
        """Return the coefficient table from the fitted Cox model.

        Returns
        -------
        pd.DataFrame
            One row per coefficient with columns: ``term``, ``coef``,
            ``coef_lower_ci``, ``coef_upper_ci``, ``exp_coef``
            (hazard ratio), ``se_coef``, ``z``, and ``p``.
        """
        r_summary_table = ro.r(
            """
            function(fit) {
                s <- summary(fit)
                ct <- s$coefficients
                ci <- confint(fit)
                data.frame(
                    term = rownames(ct),
                    coef = ct[, "coef"],
                    coef_lower_ci = ci[, 1],
                    coef_upper_ci = ci[, 2],
                    exp_coef = ct[, "exp(coef)"],
                    se_coef = ct[, "se(coef)"],
                    z = ct[, "z"],
                    p = ct[, "Pr(>|z|)"],
                    row.names = NULL
                )
            }
            """
        )
        result = _r_to_pandas(r_summary_table(self._fit))
        result["term"] = result["term"].map(self._parse_term)
        return result

    def adjusted_median_survival(
        self,
        quantile: float = 0.5,
        variable: Optional[str | list[str]] = None,
        method: str = "direct",
        n_boot: int = 500,
    ) -> pd.DataFrame:
        """Return the survival time at a given survival probability.

        By default returns median survival (50th percentile) with 95%
        confidence intervals for each group, derived from the
        covariate-adjusted survival curves (``adjustedCurves``).

        Parameters
        ----------
        quantile : float
            Survival probability to query (default 0.5 = median).
            For example, 0.75 returns the age at which 75% survive.
        variable : str or list of str, optional
            Column(s) to stratify by. Defaults to the first predictor.
            When a list is provided, groups are defined by all
            combinations of the listed variables.

        Returns
        -------
        pd.DataFrame
            One row per group with columns for each variable
            plus ``duration``, ``lower_ci``, and ``upper_ci``.
        """
        # Default for adjusted curves is the first predictor.
        if variable is None:
            var_names = [self._predictor_names[0]]
        elif isinstance(variable, str):
            var_names = [variable]
        else:
            var_names = list(variable)
        table = self.adjusted_survival_table(
            variable=variable, conf_int=True, method=method, n_boot=n_boot,
        )
        return self._table_to_quantile(table, quantile, var_names)

    def predicted_median_survival(
        self,
        quantile: float = 0.5,
        variable: Optional[str | list[str]] = None,
    ) -> pd.DataFrame:
        """Return Cox-model-predicted survival time at a given quantile.

        Like :meth:`adjusted_median_survival` but uses the Cox model's
        own predicted survival curves (:meth:`predict_survival_table`)
        instead of the covariate-adjusted curves from
        ``adjustedCurves::adjustedsurv``. For each level of *variable*,
        other predictors are pinned to their most common value and the
        model predicts survival from that single reference profile —
        no marginalization, no IPTW, no bootstrap.

        Much lighter on memory than the adjusted version (no
        ``riskRegression`` prediction matrix), and works for any model
        even with a single predictor.

        Parameters
        ----------
        quantile : float
            Survival probability to query (default ``0.5`` = median).
        variable : str or list of str, optional
            Column(s) to stratify by. Defaults to all predictors
            (matches :meth:`predict_survival_table`).

        Returns
        -------
        pd.DataFrame
            One row per group with columns for each variable plus
            ``duration``, ``lower_ci``, ``upper_ci``.
        """
        # Default for predicted curves is all predictors.
        if variable is None:
            var_names = list(self._predictor_names)
        elif isinstance(variable, str):
            var_names = [variable]
        else:
            var_names = list(variable)
        table = self.predict_survival_table(variable=var_names, conf_int=True)
        return self._table_to_quantile(table, quantile, var_names)

    def _table_to_quantile(
        self,
        table: pd.DataFrame,
        quantile: float,
        var_names: list[str],
    ) -> pd.DataFrame:
        """Collapse a long-format survival table into one row per group
        with the duration at which ``survival`` crosses *quantile*."""
        rows = []
        for group, gdf in table.groupby("group"):
            gdf = gdf.sort_values("time")
            # Split interaction groups back into separate columns
            if len(var_names) > 1:
                parts = str(group).split(".")
                row = dict(zip(var_names, parts))
            else:
                row = {var_names[0]: group}
            # Find the first time survival drops to or below the quantile
            below = gdf[gdf["survival"] <= quantile]
            row["duration"] = float(below["time"].iloc[0]) if len(below) else np.nan
            if "lower_ci" in gdf.columns:
                below_lower = gdf[gdf["lower_ci"] <= quantile]
                below_upper = gdf[gdf["upper_ci"] <= quantile]
                # Lower survival band crosses earlier → lower CI of median
                row["lower_ci"] = (
                    float(below_lower["time"].iloc[0]) if len(below_lower) else np.nan
                )
                # Upper survival band crosses later → upper CI of median
                row["upper_ci"] = (
                    float(below_upper["time"].iloc[0]) if len(below_upper) else np.nan
                )
            rows.append(row)
        return pd.DataFrame(rows)

    def _plot_survival(
        self,
        curves_df: pd.DataFrame,
        variable: Optional[str | list[str]],
        ax=None,
        ci: bool = True,
        ci_alpha: float = 0.2,
        palette: Optional[list[str]] = None,
        legend: bool = True,
    ):
        """Shared plotting logic for survival curve DataFrames."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5))

        groups = curves_df["group"].unique()
        colours = palette or [None] * len(groups)

        for i, group in enumerate(groups):
            gdf = curves_df[curves_df["group"] == group]
            color = colours[i % len(colours)]
            line = ax.step(
                gdf["time"],
                gdf["survival"],
                where="post",
                label=group,
                color=color,
            )
            if ci and "lower_ci" in gdf.columns:
                ax.fill_between(
                    gdf["time"],
                    gdf["lower_ci"],
                    gdf["upper_ci"],
                    step="post",
                    alpha=ci_alpha,
                    color=line[0].get_color(),
                )

        ax.set_xlabel(self.duration_col)
        ax.set_ylabel("Survival probability")
        ax.set_ylim(0, 1.05)
        if legend:
            if isinstance(variable, list):
                title = " / ".join(variable)
            else:
                title = variable or self._predictor_names[0]
            ax.legend(title=title)
        return ax

    def plot_adjusted_survival_curves(
        self,
        variable: Optional[str | list[str]] = None,
        ax=None,
        ci: bool = True,
        ci_alpha: float = 0.2,
        palette: Optional[list[str]] = None,
        legend: bool = True,
        method: str = "direct",
        n_boot: int = 500,
    ):
        """Plot covariate-adjusted survival curves with confidence intervals.

        Parameters
        ----------
        variable : str or list of str, optional
            Column(s) to stratify by. Defaults to the first predictor.
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. If ``None``, a new figure is created.
        ci : bool
            Whether to show 95% confidence bands.
        ci_alpha : float
            Transparency of CI bands.
        palette : list of str, optional
            Colours for each group.
        legend : bool
            Whether to show the legend.

        Returns
        -------
        matplotlib.axes.Axes
        """
        curves_df = self.adjusted_survival_table(
            variable=variable, conf_int=ci, method=method, n_boot=n_boot,
        )
        return self._plot_survival(
            curves_df, variable, ax=ax, ci=ci, ci_alpha=ci_alpha,
            palette=palette, legend=legend,
        )

    def plot_predicted_survival_curves(
        self,
        variable: Optional[str | list[str]] = None,
        ax=None,
        ci: bool = True,
        ci_alpha: float = 0.2,
        palette: Optional[list[str]] = None,
        legend: bool = True,
    ):
        """Plot predicted survival curves from the Cox model via ``survfit``.

        Unlike :meth:`plot_adjusted_survival_curves`, these curves are
        model predictions at specific covariate values (other predictors
        set to their mode) rather than marginalised estimates.

        Parameters
        ----------
        variable : str or list of str, optional
            Column(s) to stratify by. Defaults to all predictors.
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. If ``None``, a new figure is created.
        ci : bool
            Whether to show 95% confidence bands.
        ci_alpha : float
            Transparency of CI bands.
        palette : list of str, optional
            Colours for each group.
        legend : bool
            Whether to show the legend.

        Returns
        -------
        matplotlib.axes.Axes
        """
        curves_df = self.predict_survival_table(variable=variable, conf_int=ci)
        return self._plot_survival(
            curves_df, variable, ax=ax, ci=ci, ci_alpha=ci_alpha,
            palette=palette, legend=legend,
        )

    def comparisons(
        self,
        specs: Optional[list[str] | str] = None,
        method: str = "pairwise",
        adjust: str = "fdr",
    ) -> pd.DataFrame:
        """Test for significant differences between strata.

        Uses ``emmeans`` to compute estimated marginal means on the
        linear predictor (log-hazard) scale and then performs contrasts.

        Parameters
        ----------
        specs : list of str or str, optional
            Variables to compare over. Passed to ``emmeans::emmeans(specs=...)``.
            Defaults to all predictor variables.
        method : str
            Contrast method (default ``"pairwise"``). Other useful
            options include ``"trt.vs.ctrl"``, ``"revpairwise"``,
            ``"consec"``, etc.
        adjust : str
            P-value adjustment method (default ``"fdr"``).

        Returns
        -------
        pd.DataFrame
            Contrasts with columns for estimate (log hazard ratio),
            SE, z.ratio, p.value, and (where possible) confidence intervals.
        """
        if specs is None:
            specs = self._predictor_names

        emm = _emmeans.emmeans(self._fit, specs=specs)
        contrasts = _emmeans.contrast(emm, method=method, adjust=adjust)
        result = _r_to_pandas(contrasts)

        # Add hazard ratio (exp of estimate) for interpretability
        if "estimate" in result.columns:
            result["hazard_ratio"] = np.exp(result["estimate"])

        return result

    def adjusted_survival_table(
        self,
        variable: Optional[str | list[str]] = None,
        conf_int: bool = True,
        method: str = "direct",
        n_boot: int = 500,
    ) -> pd.DataFrame:
        """Return covariate-adjusted survival curves as a DataFrame.

        Uses the R ``adjustedCurves`` package to compute
        covariate-adjusted survival curves stratified by *variable*.

        Parameters
        ----------
        variable : str or list of str, optional
            Column name(s) to stratify by. Defaults to the first
            predictor variable in the model formula. When a list is
            provided, a temporary interaction column is created so that
            groups are defined by all combinations of the listed
            variables.
        conf_int : bool
            Whether to include bootstrap confidence intervals
            (default ``True``).
        method : str
            ``adjustedCurves::adjustedsurv`` method. Defaults to
            ``"direct"`` (G-computation using the Cox outcome model).
            Alternatives include ``"iptw_km"``, ``"iptw_cox"``,
            ``"matching"``, ``"aiptw"``, etc. — see the adjustedCurves
            docs. A propensity ``treatment_model`` is auto-fit when the
            chosen method needs one. Note that some methods
            (``aiptw``, ``aiptw_pseudo``, ``tmle``, ``ostmle``) only
            support binary treatment.
        n_boot : int
            Bootstrap iterations for variance estimation (default 500).
            Methods like ``iptw_*``, ``aiptw*``, ``matching`` have no
            analytic variance — bootstrap is auto-enabled for them when
            *conf_int* is ``True``. Set to 0 to disable bootstrapping
            (much faster, but ``lower_ci`` / ``upper_ci`` will be
            ``NaN`` for those methods).

        Returns
        -------
        pd.DataFrame
            Columns: ``time``, ``survival``, ``group``, and
            (if *conf_int*) ``lower_ci``, ``upper_ci``.
        """
        # adjustedCurves::adjustedsurv marginalizes over the model's
        # other structure (extra predictors, strata, cluster terms).
        # If the formula has *only* a single predictor and no other
        # terms there is nothing to marginalize over — the call is
        # degenerate and can crash R (segfault inside adjustedCurves)
        # on some inputs. A formula like "x + strata(y)" or
        # "x + cluster(z)" is fine: the strata/cluster term gives the
        # adjustment something to integrate across.
        import re as _re
        _has_strata = bool(_re.search(r"\bstrata\(", self.formula_rhs))
        _has_cluster = bool(_re.search(r"\bcluster\(", self.formula_rhs))
        if (
            len(self._predictor_names) < 2
            and not _has_strata
            and not _has_cluster
        ):
            raise ValueError(
                "adjusted_survival_table needs the model to have either "
                "≥2 predictors or a strata()/cluster() term so there is "
                "something to marginalize over. With a lone predictor "
                f"({self._predictor_names[0]!r}) and no other model "
                "structure, use km_survival_table instead."
            )

        if variable is None:
            variable = self._predictor_names[0]

        # Hold onto the originally requested form (str | list[str]) so
        # _build_treatment_model can exclude the right columns when
        # building the propensity formula for IPTW/matching methods.
        variable_arg = variable

        # When a list of variables is requested, use the pre-built
        # interaction column and its dedicated model
        use_interaction = isinstance(variable, list)
        if use_interaction:
            if not self._has_interaction:
                import warnings

                warnings.warn(
                    "Stratifying by multiple variables, but the model formula "
                    "does not include an interaction term ('*'). The per-"
                    "combination survival curves are computed from a separate "
                    "interaction model, not the additive model you specified. "
                    "Consider using '*' in your formula if you want per-"
                    "combination estimates, or query one variable at a time "
                    "to marginalize over the other.",
                    UserWarning,
                    stacklevel=2,
                )
            variable = ".".join(variable)
        outcome_model = (
            self._interaction_fit
            if use_interaction and self._interaction_fit is not None
            else self._fit
        )

        r_data = self._r_df
        # adjustedCurves requires the variable column to be an R factor.
        # We mutate self._r_df in place here (the original behavior at
        # ea54bebb). Re-running this on a column that's already a factor
        # is idempotent. Building a fresh R DataFrame each call instead
        # held two copies of the data in memory and pushed `direct`-method
        # fits over the OOM threshold on machines that previously worked.
        r_data[r_data.colnames.index(variable)] = ro.r("as.factor")(
            r_data.rx2(variable)
        )

        # IPTW / matching / AIPTW methods need a treatment-assignment
        # model. Auto-fit one from the formula's other variables
        # (other predictors + cluster/strata vars) so callers can pick
        # any method without constructing the helper model by hand.
        _methods_with_tx_model = {
            "iptw_km", "iptw_cox", "iptw_pseudo",
            "aiptw", "aiptw_pseudo", "matching",
        }
        # Same set: these methods have no analytic variance, so
        # bootstrap is required for confidence intervals.
        _methods_needing_bootstrap = _methods_with_tx_model

        call_kwargs = {
            "data": r_data,
            "variable": variable,
            "ev_time": self.duration_col,
            "event": self.event_col,
            "method": method,
            "outcome_model": outcome_model,
            "conf_int": conf_int,
        }
        if method in _methods_with_tx_model:
            call_kwargs["treatment_model"] = self._build_treatment_model(
                treatment_var=variable,
                r_data=r_data,
                requested_variable=variable_arg,
            )
        if (
            method in _methods_needing_bootstrap
            and conf_int
            and n_boot > 0
        ):
            call_kwargs["bootstrap"] = True
            call_kwargs["n_boot"] = n_boot

        adj = _adjustedCurves.adjustedsurv(**call_kwargs)

        result = _r_to_pandas(adj.rx2("adj"))
        # Standardise column names
        rename_map = {"surv": "survival"}
        if "ci_lower" in result.columns:
            rename_map["ci_lower"] = "lower_ci"
        if "ci_upper" in result.columns:
            rename_map["ci_upper"] = "upper_ci"
        result = result.rename(columns=rename_map)
        return result

    def _build_treatment_model(
        self,
        treatment_var: str,
        r_data,
        requested_variable,
    ):
        """Auto-fit a treatment-assignment (propensity) model.

        Used internally by :meth:`adjusted_survival_table` for methods
        like ``"iptw_*"``, ``"aiptw"``, ``"aiptw_pseudo"``, and
        ``"matching"`` which require a ``treatment_model`` argument.

        Predicts *treatment_var* from every other variable in the Cox
        formula (other predictors plus cluster()/strata() vars). Fits
        a binary logistic regression for 2-level treatment, multinomial
        logistic regression (via ``nnet::multinom``) for >2 levels.

        Raising ``ValueError`` here surfaces as HTTP 400 in the API.
        """
        all_vars = list(_base.all_vars(self._r_formula))
        excluded = {self.duration_col, self.event_col, treatment_var}
        if isinstance(requested_variable, list):
            # Multi-variable case: requested_variable is the list of
            # original column names, treatment_var is the joined
            # interaction column. Drop both groups from the predictor list.
            excluded.update(requested_variable)
        aux_vars = [v for v in all_vars if v not in excluded]

        if not aux_vars:
            raise ValueError(
                f"This adjustedsurv method needs a treatment_model, but "
                f"the formula has no covariates other than {treatment_var!r} "
                f"to model treatment assignment from. Either add cluster()/"
                f"strata() / additional predictors to the formula, or use "
                f"a method that doesn't need a propensity model "
                f"(direct, direct_pseudo, emp_lik, strat_amato, "
                f"strat_nieto, strat_cupples)."
            )

        formula_str = f"{treatment_var} ~ {' + '.join(aux_vars)}"

        # Number of levels in the (now factored) treatment column.
        n_levels = len(set(r_data.rx2(treatment_var)))

        if n_levels < 2:
            raise ValueError(
                f"Treatment column {treatment_var!r} has < 2 distinct "
                f"levels — nothing to compare."
            )
        if n_levels == 2:
            return _stats.glm(
                Formula(formula_str),
                data=r_data,
                family=ro.r("binomial")(),
            )
        # >2 levels: need multinomial logistic regression.
        try:
            _nnet = importr("nnet")
        except Exception as exc:
            raise ValueError(
                f"The R 'nnet' package is required to fit a multinomial "
                f"treatment_model for {n_levels}-level {treatment_var!r}. "
                f"Install it in R with: install.packages('nnet'). "
                f"Underlying error: {exc}"
            )
        return _nnet.multinom(
            Formula(formula_str), data=r_data, trace=False,
        )

    def predict_survival_table(
        self,
        variable: Optional[str | list[str]] = None,
        conf_int: bool = True,
    ) -> pd.DataFrame:
        """Return predicted survival curves from the Cox model via ``survfit``.

        Unlike :meth:`adjusted_survival_table` which uses ``adjustedCurves`` to
        compute covariate-adjusted (marginalised) curves, this method
        returns the model-predicted survival function at each unique
        combination of the requested variable(s), using a reference grid
        where other predictors are set to their most common level.

        Parameters
        ----------
        variable : str or list of str, optional
            Column name(s) to stratify by.  Defaults to all predictor
            variables.
        conf_int : bool
            Whether to include confidence intervals (default ``True``).

        Returns
        -------
        pd.DataFrame
            Columns: ``time``, ``survival``, ``group``, and
            (if *conf_int*) ``lower_ci``, ``upper_ci``.
        """
        if variable is None:
            variable = self._predictor_names
        if isinstance(variable, str):
            variable = [variable]

        # Build a reference grid: all unique combos of requested variable(s),
        # with other predictors set to their most common level
        grid_dfs = []
        for v in variable:
            grid_dfs.append(self.df[v].unique())

        import itertools

        combos = list(itertools.product(*grid_dfs))
        ref = pd.DataFrame(combos, columns=variable)

        # Fill in other predictors with their mode
        for pred in self._predictor_names:
            if pred not in variable:
                ref[pred] = self.df[pred].mode().iloc[0]

        # Fill in strata variables with their mode
        import re

        strata_vars = re.findall(r"strata\((\w+)\)", self.formula_rhs)
        for sv in strata_vars:
            if sv not in ref.columns:
                ref[sv] = self.df[sv].mode().iloc[0]

        # Add duration and event columns (needed for R formula)
        ref[self.duration_col] = 0.0
        ref[self.event_col] = 0

        r_newdata = _to_r_dataframe(ref)
        sf = _survival.survfit(self._fit, newdata=r_newdata, se_fit=conf_int)

        # Extract survival curves via R
        r_extract = ro.r(
            """
            function(sf, labels, conf_int) {
                times <- sf$time
                n_strata <- ncol(sf$surv)
                rows <- list()
                for (i in seq_len(n_strata)) {
                    d <- data.frame(
                        time = times,
                        survival = sf$surv[, i],
                        group = rep(labels[i], length(times))
                    )
                    if (conf_int) {
                        d$lower_ci <- sf$lower[, i]
                        d$upper_ci <- sf$upper[, i]
                    }
                    rows[[i]] <- d
                }
                do.call(rbind, rows)
            }
            """
        )

        # Build group labels
        if len(variable) == 1:
            labels = [str(v) for v in ref[variable[0]]]
        else:
            labels = ref[variable].astype(str).agg(".".join, axis=1).tolist()

        result = _r_to_pandas(
            r_extract(sf, ro.StrVector(labels), conf_int)
        )
        return result

    def km_survival_table(
        self,
        variable: Optional[str | list[str]] = None,
        conf_int: bool = True,
        conf_type: str = "log-log",
    ) -> pd.DataFrame:
        """Return Kaplan-Meier survival curves stratified by *variable*.

        Unlike :meth:`adjusted_survival_table` and
        :meth:`predict_survival_table`, the KM estimator is purely
        empirical — it does not use the Cox fit's coefficients. Curves
        are computed via R's ``survival::survfit`` on the
        ``Surv(duration, event)`` outcome alone.

        Parameters
        ----------
        variable : str or list of str, optional
            Column(s) to stratify by. Defaults to the first predictor.
            With multiple variables, a temporary interaction column is
            built so each combination becomes its own stratum.
        conf_int : bool
            Whether to include confidence bands (default ``True``).
        conf_type : str
            Confidence-interval transformation. Defaults to
            ``"log-log"`` because those bands stay within ``[0, 1]``.
            Other options accepted by ``survfit``: ``"plain"``,
            ``"log"``, ``"logit"``, ``"arcsin"``.

        Returns
        -------
        pd.DataFrame
            Columns: ``time``, ``survival``, ``group``, ``n_risk``,
            ``n_event``, ``n_censor``, and (if *conf_int*) ``lower_ci``,
            ``upper_ci``.
        """
        if variable is None:
            variable = self._predictor_names[0]

        # Reuse self._r_df whenever possible — building a fresh R
        # DataFrame here meant holding two copies in memory and pushed
        # large fits over the OOM threshold. We only need to build a
        # fresh one when the user asks to stratify by an interaction
        # of a *subset* of predictors that __init__ didn't pre-compute.
        if isinstance(variable, list):
            if len(variable) == 1:
                variable = variable[0]
                r_data = self._r_df
            else:
                combo_col = ".".join(variable)
                if combo_col in list(self._r_df.colnames):
                    r_data = self._r_df
                    variable = combo_col
                else:
                    df_for_r = self.df.copy()
                    df_for_r[combo_col] = (
                        df_for_r[variable].astype(str).agg(".".join, axis=1)
                    )
                    r_data = _to_r_dataframe(df_for_r)
                    variable = combo_col
        else:
            r_data = self._r_df

        # survfit needs the stratification variable as a factor so each
        # level becomes its own stratum in the output.
        r_data[r_data.colnames.index(variable)] = ro.r("as.factor")(
            r_data.rx2(variable)
        )

        formula_str = (
            f"survival::Surv({self.duration_col}, {self.event_col}) ~ {variable}"
        )
        # survfit.formula passes these through `...` to survfitKM, so they
        # aren't in the dispatched function's formal signature and rpy2's
        # underscore→dot translation doesn't fire. Use the literal R names.
        sf = _survival.survfit(
            Formula(formula_str),
            data=r_data,
            **{"conf.type": conf_type, "se.fit": conf_int},
        )

        r_extract = ro.r(
            """
            function(sf) {
                if (!is.null(sf$strata)) {
                    strata_names <- rep(names(sf$strata), sf$strata)
                    # survfit names strata as "variable=level"; strip the prefix.
                    strata_names <- sub("^[^=]+=", "", strata_names)
                } else {
                    strata_names <- rep("(all)", length(sf$time))
                }
                df <- data.frame(
                    time = sf$time,
                    survival = sf$surv,
                    group = strata_names,
                    n_risk = sf$n.risk,
                    n_event = sf$n.event,
                    n_censor = sf$n.censor,
                    stringsAsFactors = FALSE
                )
                if (!is.null(sf$lower)) {
                    df$lower_ci <- sf$lower
                    df$upper_ci <- sf$upper
                }
                df
            }
            """
        )
        return _r_to_pandas(r_extract(sf))

    def plot_km_curves(
        self,
        variable: Optional[str | list[str]] = None,
        ax=None,
        ci: bool = True,
        ci_alpha: float = 0.2,
        palette: Optional[list[str]] = None,
        legend: bool = True,
        conf_type: str = "log-log",
    ):
        """Plot Kaplan-Meier survival curves stratified by *variable*.

        Parameters mirror :meth:`plot_adjusted_survival_curves`, plus:

        conf_type : str
            CI transformation passed to :meth:`km_survival_table`.
            Defaults to ``"log-log"``.

        Returns
        -------
        matplotlib.axes.Axes
        """
        curves_df = self.km_survival_table(
            variable=variable, conf_int=ci, conf_type=conf_type,
        )
        return self._plot_survival(
            curves_df, variable, ax=ax, ci=ci, ci_alpha=ci_alpha,
            palette=palette, legend=legend,
        )


class YlmCoxPHModel(CoxPHModel):
    """CoxPHModel with defaults for YLM lifespan data.

    Designed to work with DataFrames returned by
    ``plotting_tools.get_results_as_df()``. Automatically:

    - Creates an event column from ``event_type`` (True when it contains "x")
    - Creates an ``experiment_channel`` cluster column from ``experiment``
      and ``channel``
    - Defaults the formula to
      ``strain * media + cluster(experiment_channel)``

    Parameters
    ----------
    df : pd.DataFrame
        Lifespan data, typically from ``get_results_as_df()``.
    formula : str, optional
        Right-hand side of the R formula. Defaults to
        ``"strain * media + cluster(experiment_channel)"``.
    duration_col : str
        Time variable column (default ``"bud_cnt"``).
    event_col : str
        Event indicator column (default ``"E"``). Created automatically
        from ``event_type`` if not present.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        formula: str = "strain * media + cluster(experiment_channel)",
        duration_col: str = "bud_cnt",
        event_col: str = "E",
    ) -> None:
        df = df.copy()

        # Create event column from event_type if needed
        if event_col not in df.columns and "event_type" in df.columns:
            df[event_col] = (
                df["event_type"]
                .str.contains("x", case=False, na=False)
                .astype(bool)
            )

        # Create cluster column combining experiment and channel
        if "experiment_channel" not in df.columns:
            df["experiment_channel"] = (
                df["experiment"].astype(str) + "_" + df["channel"].astype(str)
            )

        super().__init__(
            df=df,
            formula=formula,
            duration_col=duration_col,
            event_col=event_col,
        )