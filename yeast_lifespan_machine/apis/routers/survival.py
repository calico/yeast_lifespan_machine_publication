"""Router exposing the survival-analysis Cox PH models over HTTP."""

import io
import logging
import re
import threading
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import pandas as pd  # noqa: E402
from fastapi import APIRouter, HTTPException, Query, Response, status  # noqa: E402
from rpy2.rinterface_lib.embedded import RRuntimeError  # noqa: E402

from yeast_lifespan_machine.analysis.survival_analysis import (  # noqa: E402
    CoxPHModel,
    YlmCoxPHModel,
)

from ..services.model_cache import model_cache  # noqa: E402
from ..survival_models import (  # noqa: E402
    CacheStats,
    CoxPHCreateRequest,
    ModelTokenResponse,
    RecordsResponse,
    YlmCoxPHCreateRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/survival", tags=["survival"])


@router.get("/health")
async def health_check():
    return {"status": "healthy"}


# R / rpy2 is single-threaded. FastAPI runs sync handlers in a thread
# pool, so a single global lock around every R-touching call keeps
# concurrent requests from corrupting R's interpreter state.
_R_LOCK = threading.Lock()


# ── Helpers ────────────────────────────────────────────────────────


_BOOL_TRUE_STRS = {"true", "True", "TRUE", "T"}
_BOOL_FALSE_STRS = {"false", "False", "FALSE", "F"}
_BOOL_STRS = _BOOL_TRUE_STRS | _BOOL_FALSE_STRS


def _df_from_records(records: list[dict]) -> pd.DataFrame:
    if not records:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "df must contain at least one row"
        )
    df = pd.DataFrame.from_records(records)
    # Browser CSV parsers (e.g. PapaParse) leave a column as mixed-type
    # if even one cell is empty / null, which makes pandas infer `object`
    # dtype. `_to_r_dataframe` then casts those columns to strings, and
    # R's Surv() rejects non-numeric status values. Recover dtypes here.
    for col in df.select_dtypes(include="object").columns:
        series = df[col]
        non_null = series.dropna()
        if non_null.empty:
            continue
        # Try numeric coercion. If every non-null cell parses cleanly,
        # the column is genuinely numeric — swap it.
        coerced = pd.to_numeric(series, errors="coerce")
        if not (coerced.isna() & series.notna()).any():
            df[col] = coerced
            continue
        # Bool-style strings ("True"/"False") survive PapaParse's
        # dynamicTyping unchanged because PapaParse only lowercase-matches.
        # Convert to float 1.0/0.0 so they pass R's Surv() status check.
        if non_null.astype(str).isin(_BOOL_STRS).all():
            df[col] = series.map(
                lambda v: 1.0 if str(v) in _BOOL_TRUE_STRS
                else (0.0 if pd.notna(v) else v)
            ).astype(float)
    return df


def _get_model(token: str) -> CoxPHModel:
    try:
        return model_cache.get(token)
    except KeyError:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"Model {token} not found or expired",
        )


def _to_metadata(token: str, model: CoxPHModel) -> ModelTokenResponse:
    return ModelTokenResponse(
        token=token,
        model_type=type(model).__name__,
        formula=model.formula_rhs,
        duration_col=model.duration_col,
        event_col=model.event_col,
        predictor_names=list(model._predictor_names),
        n_obs=len(model.df),
    )


def _normalize_variable(values: Optional[list[str]]):
    """Collapse a query-list into ``None`` / ``str`` / ``list[str]``."""
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return values


def _records(df: pd.DataFrame) -> RecordsResponse:
    safe = df.where(df.notnull(), None)
    return RecordsResponse(records=safe.to_dict(orient="records"))


# Common rpy2 errors translated into actionable hints. Each pattern is
# matched against the R error message; the first hit wins.
_R_ERROR_HINTS: list[tuple[str, str]] = [
    (
        r"Invalid status value",
        "the event column must be numeric (0/1) or boolean. "
        "If your CSV has 'True'/'False' strings, the API converts them "
        "automatically — check that the column you named in 'event_col' "
        "is actually the one with the event indicator.",
    ),
    (
        r"object '(.+?)' not found",
        "a variable referenced in the formula is missing from the "
        "DataFrame. Check that every term in your formula matches a "
        "column name exactly (R is case-sensitive).",
    ),
    (
        r"contrasts can be applied only to factors with 2 or more levels",
        "one of your predictor columns has only a single value, so the "
        "model has nothing to compare against. Drop that predictor or "
        "include rows with at least 2 distinct values.",
    ),
    (
        r"NA/NaN/Inf in '?(?:y|x)'?",
        "the duration or a predictor column contains NaN/Inf. Drop or "
        "impute those rows before fitting.",
    ),
    (
        r"X matrix deemed to be singular",
        "predictors are linearly dependent (collinear). Two columns "
        "carry the same information — drop one or change the formula.",
    ),
]


def _r_error_to_message(exc: RRuntimeError) -> str:
    raw = str(exc).strip()
    for pattern, hint in _R_ERROR_HINTS:
        if re.search(pattern, raw):
            return f"R error: {raw}\n\nHint: {hint}"
    return f"R error: {raw}"


def _fit_or_raise(factory, /, **kwargs):
    """Run a Cox model constructor, translating fit failures to HTTP 400."""
    try:
        with _R_LOCK:
            return factory(**kwargs)
    except ValueError as exc:
        # CoxPHModel raises ValueError for missing columns and NA coefficients.
        msg = str(exc)
        if "not found in DataFrame" in msg:
            available = sorted(kwargs["df"].columns)
            msg = f"{msg} Available columns: {', '.join(available)}"
        raise HTTPException(status.HTTP_400_BAD_REQUEST, msg)
    except RRuntimeError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, _r_error_to_message(exc))


def _call_or_raise(method, /, **kwargs):
    """Run a model method under the R lock, translating failures to 400.

    Use this for every endpoint that calls into a fitted model — it
    keeps stray rpy2 errors from bubbling up as opaque 500s and prevents
    a single bad request from crashing the API process.
    """
    try:
        with _R_LOCK:
            return method(**kwargs)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc))
    except RRuntimeError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, _r_error_to_message(exc))


def _render_png(fig) -> Response:
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    finally:
        plt.close(fig)
    return Response(content=buf.getvalue(), media_type="image/png")


# ── Model lifecycle ────────────────────────────────────────────────


@router.post("/models/coxph", response_model=ModelTokenResponse)
def create_coxph_model(request: CoxPHCreateRequest) -> ModelTokenResponse:
    df = _df_from_records(request.df)
    model = _fit_or_raise(
        CoxPHModel,
        df=df,
        formula=request.formula,
        duration_col=request.duration_col,
        event_col=request.event_col,
    )
    token = model_cache.put(model)
    logger.info("Fitted CoxPHModel: token=%s formula=%s", token[:8], request.formula)
    return _to_metadata(token, model)


@router.post("/models/ylm-coxph", response_model=ModelTokenResponse)
def create_ylm_coxph_model(request: YlmCoxPHCreateRequest) -> ModelTokenResponse:
    df = _df_from_records(request.df)
    model = _fit_or_raise(
        YlmCoxPHModel,
        df=df,
        formula=request.formula,
        duration_col=request.duration_col,
        event_col=request.event_col,
    )
    token = model_cache.put(model)
    logger.info("Fitted YlmCoxPHModel: token=%s formula=%s", token[:8], request.formula)
    return _to_metadata(token, model)


@router.get("/models/{token}", response_model=ModelTokenResponse)
def get_model_metadata(token: str) -> ModelTokenResponse:
    return _to_metadata(token, _get_model(token))


@router.delete("/models/{token}", status_code=status.HTTP_204_NO_CONTENT)
def delete_model(token: str) -> Response:
    if not model_cache.delete(token):
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"Model {token} not found or expired"
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/cache", response_model=CacheStats)
def get_cache_stats() -> CacheStats:
    return CacheStats(
        size=model_cache.size,
        maxsize=model_cache.maxsize,
        ttl_seconds=model_cache.ttl,
    )


# ── Tabular methods ────────────────────────────────────────────────


@router.get("/models/{token}/summary", response_model=RecordsResponse)
def summary(token: str) -> RecordsResponse:
    model = _get_model(token)
    df = _call_or_raise(model.summary)
    return _records(df)


@router.get(
    "/models/{token}/adjusted-median-survival", response_model=RecordsResponse
)
def adjusted_median_survival(
    token: str,
    quantile: float = Query(0.5, ge=0.0, le=1.0),
    variable: Optional[list[str]] = Query(None),
    method: str = Query(
        "direct",
        description="adjustedCurves method: direct (default), iptw_km, iptw_cox, matching, aiptw, etc.",
    ),
    n_boot: int = Query(
        500,
        ge=0,
        description="Bootstrap iterations (auto-enabled for IPTW/matching/AIPTW). 0 disables.",
    ),
) -> RecordsResponse:
    model = _get_model(token)
    df = _call_or_raise(
        model.adjusted_median_survival,
        quantile=quantile,
        variable=_normalize_variable(variable),
        method=method,
        n_boot=n_boot,
    )
    return _records(df)


@router.get(
    "/models/{token}/adjusted-survival-table", response_model=RecordsResponse
)
def adjusted_survival_table(
    token: str,
    variable: Optional[list[str]] = Query(None),
    conf_int: bool = True,
    method: str = Query(
        "direct",
        description="adjustedCurves method: direct (default), iptw_km, iptw_cox, matching, aiptw, etc.",
    ),
    n_boot: int = Query(
        500,
        ge=0,
        description="Bootstrap iterations (auto-enabled for IPTW/matching/AIPTW). 0 disables.",
    ),
) -> RecordsResponse:
    model = _get_model(token)
    df = _call_or_raise(
        model.adjusted_survival_table,
        variable=_normalize_variable(variable),
        conf_int=conf_int,
        method=method,
        n_boot=n_boot,
    )
    return _records(df)


@router.get(
    "/models/{token}/predicted-median-survival", response_model=RecordsResponse
)
def predicted_median_survival(
    token: str,
    quantile: float = Query(0.5, ge=0.0, le=1.0),
    variable: Optional[list[str]] = Query(None),
) -> RecordsResponse:
    model = _get_model(token)
    df = _call_or_raise(
        model.predicted_median_survival,
        quantile=quantile,
        variable=_normalize_variable(variable),
    )
    return _records(df)


@router.get(
    "/models/{token}/predict-survival-table", response_model=RecordsResponse
)
def predict_survival_table(
    token: str,
    variable: Optional[list[str]] = Query(None),
    conf_int: bool = True,
) -> RecordsResponse:
    model = _get_model(token)
    df = _call_or_raise(
        model.predict_survival_table,
        variable=_normalize_variable(variable),
        conf_int=conf_int,
    )
    return _records(df)


@router.get(
    "/models/{token}/km-survival-table", response_model=RecordsResponse
)
def km_survival_table(
    token: str,
    variable: Optional[list[str]] = Query(None),
    conf_int: bool = True,
    conf_type: str = Query(
        "log-log",
        description="CI transformation: log-log (default), log, plain, logit, arcsin.",
    ),
) -> RecordsResponse:
    model = _get_model(token)
    df = _call_or_raise(
        model.km_survival_table,
        variable=_normalize_variable(variable),
        conf_int=conf_int,
        conf_type=conf_type,
    )
    return _records(df)


@router.get("/models/{token}/comparisons", response_model=RecordsResponse)
def comparisons(
    token: str,
    specs: Optional[list[str]] = Query(None),
    method: str = "pairwise",
    adjust: str = "fdr",
) -> RecordsResponse:
    model = _get_model(token)
    df = _call_or_raise(
        model.comparisons,
        specs=_normalize_variable(specs),
        method=method,
        adjust=adjust,
    )
    return _records(df)


# ── Plots ──────────────────────────────────────────────────────────


@router.get(
    "/models/{token}/plot/adjusted-survival",
    responses={200: {"content": {"image/png": {}}}},
    response_class=Response,
)
def plot_adjusted_survival(
    token: str,
    variable: Optional[list[str]] = Query(None),
    ci: bool = True,
    ci_alpha: float = Query(0.2, ge=0.0, le=1.0),
    palette: Optional[list[str]] = Query(None),
    legend: bool = True,
    method: str = Query("direct"),
    n_boot: int = Query(500, ge=0),
) -> Response:
    model = _get_model(token)
    fig, ax = plt.subplots(figsize=(8, 5))
    try:
        _call_or_raise(
            model.plot_adjusted_survival_curves,
            variable=_normalize_variable(variable),
            ax=ax, ci=ci, ci_alpha=ci_alpha, palette=palette, legend=legend,
            method=method, n_boot=n_boot,
        )
    except HTTPException:
        plt.close(fig)
        raise
    return _render_png(fig)


@router.get(
    "/models/{token}/plot/km",
    responses={200: {"content": {"image/png": {}}}},
    response_class=Response,
)
def plot_km(
    token: str,
    variable: Optional[list[str]] = Query(None),
    ci: bool = True,
    ci_alpha: float = Query(0.2, ge=0.0, le=1.0),
    palette: Optional[list[str]] = Query(None),
    legend: bool = True,
    conf_type: str = Query("log-log"),
) -> Response:
    model = _get_model(token)
    fig, ax = plt.subplots(figsize=(8, 5))
    try:
        _call_or_raise(
            model.plot_km_curves,
            variable=_normalize_variable(variable),
            ax=ax, ci=ci, ci_alpha=ci_alpha, palette=palette, legend=legend,
            conf_type=conf_type,
        )
    except HTTPException:
        plt.close(fig)
        raise
    return _render_png(fig)


@router.get(
    "/models/{token}/plot/predicted-survival",
    responses={200: {"content": {"image/png": {}}}},
    response_class=Response,
)
def plot_predicted_survival(
    token: str,
    variable: Optional[list[str]] = Query(None),
    ci: bool = True,
    ci_alpha: float = Query(0.2, ge=0.0, le=1.0),
    palette: Optional[list[str]] = Query(None),
    legend: bool = True,
) -> Response:
    model = _get_model(token)
    fig, ax = plt.subplots(figsize=(8, 5))
    try:
        _call_or_raise(
            model.plot_predicted_survival_curves,
            variable=_normalize_variable(variable),
            ax=ax, ci=ci, ci_alpha=ci_alpha, palette=palette, legend=legend,
        )
    except HTTPException:
        plt.close(fig)
        raise
    return _render_png(fig)
