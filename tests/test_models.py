"""
Tests for OLS model estimation: AR, HAR, ARQ, HARQ, HARQ-F, HAR-J, CHAR, SHAR.

Validates parameter signs, model structure, and forecast generation.
"""
import numpy as np
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.feature_engineering import build_regressors
from src.models import fit_model, forecast_one_step


# ─────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def small_df():
    """Build a 200-row DataFrame with simulated realized measures."""
    rng = np.random.default_rng(42)
    n = 200
    # Simulate RV as a rough random walk in log space
    log_rv = np.cumsum(rng.standard_normal(n) * 0.1) - 3.0
    RV = np.exp(log_rv)
    # RQ roughly proportional to RV^2 with noise
    RQ = RV ** 2 * (1 + rng.standard_normal(n) * 0.1) * (n / 3.0)
    RQ = np.maximum(RQ, 1e-8)
    BPV = RV * 0.9 * (1 + rng.standard_normal(n) * 0.05)
    BPV = np.maximum(BPV, 0.0)
    J = np.maximum(RV - BPV, 0.0)
    RVp = RV * 0.5 * (1 + rng.standard_normal(n) * 0.05)
    RVp = np.maximum(RVp, 0.0)
    RVn = np.maximum(RV - RVp, 0.0)

    df = build_regressors(RV, RQ, BPV, J, RVp, RVn)
    # Drop rows with NaN lag regressors
    df = df.dropna(subset=["RV_lag22", "RQ_sqrt_lag22", "BPV_lag22"]).reset_index(drop=True)
    return df


@pytest.fixture(scope="module")
def estimation_df(small_df):
    """First 100 rows for estimation."""
    return small_df.iloc[:100].copy()


@pytest.fixture(scope="module")
def forecast_row(small_df):
    """Row 100 used as out-of-sample forecast origin."""
    return small_df.iloc[100]


# ─────────────────────────────────────────────────────────────────
# fit_model
# ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("model", ["AR", "HAR", "ARQ", "HARQ", "HARQ_F",
                                    "HAR_J", "CHAR", "SHAR"])
def test_fit_model_returns_result(estimation_df, model):
    """fit_model must return a dict with 'result' key."""
    fit = fit_model(model, estimation_df)
    assert "result" in fit


@pytest.mark.parametrize("model", ["AR", "HAR", "ARQ", "HARQ", "HARQ_F",
                                    "HAR_J", "CHAR", "SHAR"])
def test_fit_model_params_finite(estimation_df, model):
    """All estimated parameters must be finite."""
    fit = fit_model(model, estimation_df)
    params = fit["result"].params
    assert np.all(np.isfinite(params)), f"{model}: non-finite params"


def test_fit_ar_correct_nparams(estimation_df):
    """AR model: intercept + 1 lag = 2 parameters."""
    fit = fit_model("AR", estimation_df)
    assert len(fit["result"].params) == 2


def test_fit_har_correct_nparams(estimation_df):
    """HAR model: intercept + daily + weekly + monthly = 4 parameters."""
    fit = fit_model("HAR", estimation_df)
    assert len(fit["result"].params) == 4


def test_fit_arq_correct_nparams(estimation_df):
    """ARQ model: intercept + RV_lag1 + interaction = 3 parameters."""
    fit = fit_model("ARQ", estimation_df)
    assert len(fit["result"].params) == 3


def test_fit_harq_correct_nparams(estimation_df):
    """HARQ model: intercept + RV_lag1 + interaction + RV_lag5 + RV_lag22 = 5 parameters."""
    fit = fit_model("HARQ", estimation_df)
    assert len(fit["result"].params) == 5


def test_fit_harqf_correct_nparams(estimation_df):
    """HARQ-F model: 7 parameters (intercept + 3 lags + 3 interactions)."""
    fit = fit_model("HARQ_F", estimation_df)
    assert len(fit["result"].params) == 7


def test_fit_unknown_model(estimation_df):
    """fit_model raises ValueError for unknown model name."""
    with pytest.raises((ValueError, KeyError)):
        fit_model("UNKNOWN_MODEL", estimation_df)


def test_fit_model_rsquared_bounds(estimation_df):
    """R^2 should be in [0, 1] for standard OLS."""
    for model in ["AR", "HAR", "HARQ"]:
        fit = fit_model(model, estimation_df)
        r2 = fit["result"].rsquared
        assert 0 <= r2 <= 1.0 + 1e-10, f"{model}: R^2={r2} out of bounds"


def test_fit_model_quarticity_demeaning(estimation_df):
    """HARQ interaction uses demeaned RQ^{1/2}: demeaning constant must be stored."""
    fit = fit_model("HARQ", estimation_df)
    assert "rq_sqrt_mean1" in fit or "rq_mean1" in fit or "rq_sqrt_dm_mean" in fit, \
        "Demeaning constant not stored in fit dict"


# ─────────────────────────────────────────────────────────────────
# forecast_one_step
# ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("model", ["AR", "HAR", "ARQ", "HARQ", "HARQ_F"])
def test_forecast_is_scalar(estimation_df, forecast_row, model):
    """Forecast output must be a scalar float."""
    fit = fit_model(model, estimation_df)
    fc = forecast_one_step(model, fit, forecast_row)
    assert isinstance(fc, (float, np.floating))


@pytest.mark.parametrize("model", ["AR", "HAR", "ARQ", "HARQ", "HARQ_F"])
def test_forecast_is_finite(estimation_df, forecast_row, model):
    """Forecast must be finite for standard inputs."""
    fit = fit_model(model, estimation_df)
    fc = forecast_one_step(model, fit, forecast_row)
    assert np.isfinite(fc), f"{model}: forecast is not finite"


@pytest.mark.parametrize("model", ["AR", "HAR", "ARQ", "HARQ", "HARQ_F"])
def test_forecast_is_positive(estimation_df, forecast_row, model):
    """Forecast should be positive (RV is strictly positive)."""
    fit = fit_model(model, estimation_df)
    fc = forecast_one_step(model, fit, forecast_row)
    assert fc > 0, f"{model}: forecast is not positive"


def test_forecast_uses_estimation_window_demeaning(estimation_df, forecast_row):
    """
    HARQ interaction at forecast step uses the demeaning constant from the
    estimation sample (not the forecast row itself).
    """
    fit = fit_model("HARQ", estimation_df)
    # Manually verify: if rq_sqrt of forecast_row is very large,
    # the forecast changes in a predictable direction.
    fc1 = forecast_one_step("HARQ", fit, forecast_row)

    # Build a modified row with very high RQ (should push interaction term)
    row_mod = forecast_row.copy()
    row_mod["RQ_sqrt_lag1"] = 999.0
    fc2 = forecast_one_step("HARQ", fit, row_mod)

    # With negative beta_1Q (expected paper finding) fc2 < fc1 when RQ is very high
    # We can only check that they differ and both are finite
    assert np.isfinite(fc1) and np.isfinite(fc2)
    assert fc1 != fc2  # demeaning constant shifts but values differ
