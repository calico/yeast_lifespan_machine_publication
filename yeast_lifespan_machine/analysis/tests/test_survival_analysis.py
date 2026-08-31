"""Tests for the survival_analysis module."""

import numpy as np
import pandas as pd
import pytest

from yeast_lifespan_machine.analysis.survival_analysis import CoxPHModel, YlmCoxPHModel


@pytest.fixture(scope="module")
def lifespan_df():
    """Generate a synthetic lifespan dataset with 100k rows.

    Three factors, each with 3 levels:
      - experiment: exp_1, exp_2, exp_3
      - gene: WT, sir2d, fob1d
      - media: YPD, DR, HG

    Lifespans are drawn from Weibull distributions whose scale parameter
    depends on gene and media so that real survival differences exist:
      - WT has the longest lifespan (scale=30)
      - sir2d is short-lived (scale=18)
      - fob1d is intermediate (scale=24)
      - DR extends lifespan (+5 to scale)
      - HG shortens lifespan (-3 from scale)

    ~10% of observations are right-censored (E=False).
    """
    rng = np.random.default_rng(42)
    n = 100_000

    experiments = rng.choice(["exp_1", "exp_2", "exp_3"], size=n)
    genes = rng.choice(["WT", "sir2d", "fob1d"], size=n)
    medias = rng.choice(["YPD", "DR", "HG"], size=n)

    gene_scale = {"WT": 30.0, "sir2d": 18.0, "fob1d": 24.0}
    media_offset = {"YPD": 0.0, "DR": 5.0, "HG": -3.0}

    scales = np.array([gene_scale[g] + media_offset[m] for g, m in zip(genes, medias)])
    shape = 3.0  # Weibull shape — gives a realistic mortality curve
    bud_cnt = rng.weibull(shape, size=n) * scales
    bud_cnt = np.round(bud_cnt).astype(int)
    bud_cnt = np.clip(bud_cnt, 1, None)

    # ~10% censoring
    E = rng.random(size=n) > 0.10

    df = pd.DataFrame({
        "experiment": experiments,
        "gene": genes,
        "media": medias,
        "T": bud_cnt,
        "E": E,
    })
    return df


@pytest.fixture(scope="module")
def model(lifespan_df):
    """Fit a CoxPHModel with gene * media interaction."""
    return CoxPHModel(
        lifespan_df,
        formula="gene * media",
    )


class TestCoxPHModelConstruction:
    """Tests for model fitting and input validation."""

    def test_model_fits(self, model):
        assert model._fit is not None

    def test_predictor_names(self, model):
        assert "gene" in model._predictor_names
        assert "media" in model._predictor_names

    def test_missing_duration_col(self, lifespan_df):
        with pytest.raises(ValueError, match="duration_col"):
            CoxPHModel(lifespan_df, formula="gene", duration_col="MISSING")

    def test_missing_event_col(self, lifespan_df):
        with pytest.raises(ValueError, match="event_col"):
            CoxPHModel(lifespan_df, formula="gene", event_col="MISSING")

    def test_additive_formula(self, lifespan_df):
        m = CoxPHModel(lifespan_df, formula="gene + media")
        assert m._fit is not None

    def test_single_predictor(self, lifespan_df):
        m = CoxPHModel(lifespan_df, formula="gene")
        assert m._predictor_names == ["gene"]

class TestMedianSurvival:
    """Tests for median_survival()."""

    def test_returns_dataframe(self, model):
        result = model.median_survival()
        assert isinstance(result, pd.DataFrame)

    def test_has_expected_columns(self, model):
        result = model.median_survival()
        assert "duration" in result.columns
        assert "lower_ci" in result.columns
        assert "upper_ci" in result.columns

    def test_one_row_per_group(self, model):
        result = model.median_survival()
        # Default variable is first predictor (gene), 3 levels
        assert len(result) == 3

    def test_stratify_by_media(self, model):
        result = model.median_survival(variable="media")
        assert len(result) == 3
        assert "media" in result.columns

    def test_stratify_by_multiple_variables(self, model):
        result = model.median_survival(variable=["gene", "media"])
        # 3 genes x 3 medias = 9 combinations
        assert len(result) == 9
        assert "gene" in result.columns
        assert "media" in result.columns

    def test_ci_bounds_sensible(self, model):
        result = model.median_survival()
        # Lower CI should be <= duration <= upper CI (where not NaN)
        valid = result.dropna(subset=["duration", "lower_ci", "upper_ci"])
        assert (valid["lower_ci"] <= valid["duration"]).all()
        assert (valid["duration"] <= valid["upper_ci"]).all()

    def test_sir2d_shorter_than_wt(self, model):
        result = model.median_survival()
        wt_median = result[result["gene"] == "WT"]["duration"].iloc[0]
        sir2d_median = result[result["gene"] == "sir2d"]["duration"].iloc[0]
        assert sir2d_median < wt_median

    def test_custom_quantile(self, model):
        q75 = model.median_survival(quantile=0.75)
        q50 = model.median_survival(quantile=0.50)
        # 75th percentile (time when 75% survive) should be earlier
        # than 50th percentile (time when 50% survive)
        assert q75["duration"].mean() < q50["duration"].mean()


class TestSurvivalTable:
    """Tests for survival_table()."""

    def test_returns_dataframe(self, model):
        result = model.survival_table(conf_int=False)
        assert isinstance(result, pd.DataFrame)

    def test_has_expected_columns(self, model):
        result = model.survival_table(conf_int=False)
        assert "time" in result.columns
        assert "survival" in result.columns
        assert "group" in result.columns

    def test_survival_between_0_and_1(self, model):
        result = model.survival_table(conf_int=False)
        assert (result["survival"] >= 0).all()
        assert (result["survival"] <= 1).all()

    def test_groups_match_variable_levels(self, model, lifespan_df):
        result = model.survival_table(variable="gene", conf_int=False)
        expected_groups = set(lifespan_df["gene"].unique())
        actual_groups = set(str(g) for g in result["group"].unique())
        assert actual_groups == expected_groups

    def test_stratify_by_media(self, model, lifespan_df):
        result = model.survival_table(variable="media", conf_int=False)
        expected_groups = set(lifespan_df["media"].unique())
        actual_groups = set(str(g) for g in result["group"].unique())
        assert actual_groups == expected_groups

    def test_conf_int_columns_present(self, model):
        result = model.survival_table(conf_int=True)
        assert "lower_ci" in result.columns
        assert "upper_ci" in result.columns

    def test_survival_decreases_over_time(self, model):
        result = model.survival_table(variable="gene", conf_int=False)
        for group in result["group"].unique():
            grp = result[result["group"] == group].sort_values("time")
            # First survival estimate should be higher than last
            assert grp["survival"].iloc[0] > grp["survival"].iloc[-1]


class TestComparisons:
    """Tests for comparisons()."""

    def test_returns_dataframe(self, model):
        result = model.comparisons()
        assert isinstance(result, pd.DataFrame)

    def test_has_estimate_column(self, model):
        result = model.comparisons()
        assert "estimate" in result.columns

    def test_has_hazard_ratio(self, model):
        result = model.comparisons()
        assert "hazard_ratio" in result.columns
        # hazard_ratio should be exp(estimate)
        np.testing.assert_allclose(
            result["hazard_ratio"],
            np.exp(result["estimate"]),
            rtol=1e-10,
        )

    def test_has_p_value(self, model):
        result = model.comparisons()
        assert "p.value" in result.columns

    def test_single_spec(self, model):
        result = model.comparisons(specs=["gene"])
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_trt_vs_ctrl(self, model):
        result = model.comparisons(specs=["gene"], method="trt.vs.ctrl")
        assert isinstance(result, pd.DataFrame)
        # trt.vs.ctrl with 3 levels gives 2 contrasts
        assert len(result) == 2

    def test_sir2d_significantly_different(self, model):
        result = model.comparisons(specs=["gene"])
        # With 100k rows and a real effect, we expect significant p-values
        assert (result["p.value"] < 0.05).any()

    def test_adjust_bonferroni(self, model):
        fdr = model.comparisons(specs=["gene"], adjust="fdr")
        bonf = model.comparisons(specs=["gene"], adjust="bonferroni")
        # Bonferroni p-values should be >= FDR p-values
        assert (bonf["p.value"].values >= fdr["p.value"].values - 1e-10).all()


class TestPlotSurvivalCurves:
    """Tests for plot_survival_curves()."""

    def test_returns_axes(self, model):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ax = model.plot_survival_curves(ci=False)
        assert ax is not None
        plt.close("all")

    def test_plot_on_existing_axes(self, model):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        returned_ax = model.plot_survival_curves(ax=ax, ci=False)
        assert returned_ax is ax
        plt.close("all")

    def test_plot_with_variable(self, model):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ax = model.plot_survival_curves(variable="media", ci=False)
        # Should have one line per media level
        assert len(ax.get_lines()) == 3
        plt.close("all")

    def test_plot_with_palette(self, model):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        colours = ["red", "blue", "green"]
        ax = model.plot_survival_curves(variable="gene", palette=colours, ci=False)
        assert ax is not None
        plt.close("all")


# ======================================================================
# YlmCoxPHModel tests
# ======================================================================

@pytest.fixture(scope="module")
def ylm_df():
    """Generate a synthetic DataFrame mimicking get_results_as_df() output.

    Columns match the schema returned by plotting_tools.get_results_as_df():
    experiment, channel, strain, media, bud_cnt, event_type.

    Lifespans use the same Weibull scheme as lifespan_df but keyed on
    strain (not gene) to match the YLM naming convention.
    """
    rng = np.random.default_rng(99)
    n = 50_000

    experiments = rng.choice(["20240101_Test", "20240202_Test", "20240303_Test"], size=n)
    channels = rng.choice([1, 2, 3, 4, 5, 6], size=n)
    strains = rng.choice(["WT", "sir2d", "fob1d"], size=n)
    medias = rng.choice(["YPD", "DR", "HG"], size=n)

    strain_scale = {"WT": 30.0, "sir2d": 18.0, "fob1d": 24.0}
    media_offset = {"YPD": 0.0, "DR": 5.0, "HG": -3.0}

    scales = np.array([strain_scale[s] + media_offset[m] for s, m in zip(strains, medias)])
    bud_cnt = rng.weibull(3.0, size=n) * scales
    bud_cnt = np.clip(np.round(bud_cnt).astype(int), 1, None)

    # event_type uses the YLM convention: contains "x" for observed deaths
    is_event = rng.random(size=n) > 0.10
    event_type = np.where(is_event, "x_death", "censored")

    return pd.DataFrame({
        "experiment": experiments,
        "channel": channels,
        "strain": strains,
        "media": medias,
        "bud_cnt": bud_cnt,
        "event_type": event_type,
    })


@pytest.fixture(scope="module")
def ylm_model(ylm_df):
    """Fit a YlmCoxPHModel with default formula."""
    return YlmCoxPHModel(ylm_df)


class TestYlmCoxPHModelConstruction:
    """Tests for YlmCoxPHModel auto-configuration."""

    def test_model_fits(self, ylm_model):
        assert ylm_model._fit is not None

    def test_event_col_created(self, ylm_model):
        """E column should be auto-created from event_type."""
        assert "E" in ylm_model.df.columns

    def test_event_col_is_correct(self, ylm_df, ylm_model):
        """E column should contain both 0 and 1 values matching event_type."""
        # After collapsing, we can't compare row-by-row, but we can check
        # that the E column has both event and censored values
        assert set(ylm_model.df["E"].unique()) == {0, 1}

    def test_cluster_col_created(self, ylm_model):
        """experiment_channel column should be auto-created."""
        assert "experiment_channel" in ylm_model.df.columns

    def test_cluster_col_format(self, ylm_model):
        """experiment_channel should be experiment + '_' + channel."""
        row = ylm_model.df.iloc[0]
        expected = f"{row['experiment']}_{row['channel']}"
        assert row["experiment_channel"] == expected

    def test_cluster_excluded_from_predictors(self, ylm_model):
        """cluster() variables should not appear in _predictor_names."""
        assert "experiment_channel" not in ylm_model._predictor_names

    def test_default_predictors(self, ylm_model):
        """Default formula should give strain and media as predictors."""
        assert ylm_model._predictor_names == ["strain", "media"]

    def test_default_formula(self, ylm_model):
        """Default formula should include strain * media + cluster(...)."""
        assert "strain * media" in ylm_model._full_formula
        assert "cluster(experiment_channel)" in ylm_model._full_formula

    def test_custom_formula(self, ylm_df):
        """Should accept a custom formula override."""
        m = YlmCoxPHModel(ylm_df, formula="strain + cluster(experiment_channel)")
        assert m._predictor_names == ["strain"]

    def test_existing_event_col_not_overwritten(self, ylm_df):
        """If E already exists, it should not be overwritten."""
        df = ylm_df.copy()
        # Use a custom event definition (not all censored, which would
        # produce a degenerate model with NA coefficients)
        df["E"] = df["bud_cnt"] > 20
        m = YlmCoxPHModel(df)
        expected = (df["bud_cnt"] > 20).astype(int)
        assert (m.df["E"] == expected).all()


class TestYlmCoxPHModelMethods:
    """Tests that all inherited methods work correctly with YlmCoxPHModel."""

    def test_median_survival_rows(self, ylm_model):
        result = ylm_model.median_survival()
        # Default variable is first predictor (strain), 3 levels
        assert len(result) == 3

    def test_median_survival_has_strain_col(self, ylm_model):
        result = ylm_model.median_survival()
        assert "strain" in result.columns

    def test_sir2d_shorter_than_wt(self, ylm_model):
        result = ylm_model.median_survival()
        wt = result[result["strain"] == "WT"]["duration"].iloc[0]
        sir2d = result[result["strain"] == "sir2d"]["duration"].iloc[0]
        assert sir2d < wt

    def test_comparisons_strain(self, ylm_model):
        result = ylm_model.comparisons(specs=["strain"])
        assert len(result) == 3  # 3 choose 2 pairwise
        assert (result["p.value"] < 0.05).any()

    def test_survival_table(self, ylm_model):
        result = ylm_model.survival_table(variable="strain", conf_int=False)
        assert set(str(g) for g in result["group"].unique()) == {"WT", "sir2d", "fob1d"}

    def test_plot(self, ylm_model):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ax = ylm_model.plot_survival_curves(variable="strain", ci=False)
        assert len(ax.get_lines()) == 3
        plt.close("all")
