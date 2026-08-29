"""
Tests for the rolling and expanding-window forecast engine.
"""
import numpy as np
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.feature_engineering import build_regressors
from src.rolling_forecasts import rolling_forecast, insample_fit


# ─────────────────────────────────────────────────────────────────
# Fixture
# ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def medium_df():
    """300-row DataFrame built from synthetic realized measures."""
    rng = np.random.default_rng(77)
    n = 300
    log_rv = np.cumsum(rng.standard_normal(n) * 0.08) - 3.0
    RV = np.exp(log_rv)
    RQ = RV ** 2 * n * (1 + rng.standard_normal(n) * 0.1)
    RQ = np.maximum(RQ, 1e-10)
    BPV = np.maximum(RV * 0.9, 0.0)
    J = np.maximum(RV - BPV, 0.0)
    RVp = RV * 0.5
    RVn = RV - RVp
    df = build_regressors(RV, RQ, BPV, J, RVp, RVn)
    return df.dropna(subset=["RV_lag22", "RQ_sqrt_lag22"]).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────
# rolling_forecast
# ─────────────────────────────────────────────────────────────────

def test_rolling_forecast_output_keys(medium_df):
    """rolling_forecast must return forecasts for each model plus RV_actual."""
    models = ["AR", "HAR", "HARQ"]
    result = rolling_forecast(medium_df, models, window=100, scheme="rolling")
    for m in models:
        assert m in result
    assert "RV_actual" in result


def test_rolling_forecast_shape_consistency(medium_df):
    """All forecast arrays and RV_actual must have the same length."""
    models = ["AR", "HAR", "HARQ"]
    result = rolling_forecast(medium_df, models, window=100, scheme="rolling")
    n_oos = len(result["RV_actual"])
    for m in models:
        assert len(result[m]) == n_oos, f"{m} forecast length mismatch"


def test_rolling_forecast_positive_forecasts(medium_df):
    """Forecasts should be positive or NaN (never negative finite values)."""
    models = ["AR", "HAR", "HARQ"]
    result = rolling_forecast(medium_df, models, window=100, scheme="rolling")
    for m in models:
        fc = result[m]
        finite_fc = fc[np.isfinite(fc)]
        assert np.all(finite_fc > 0), f"{m} has non-positive finite forecasts"


def test_rolling_forecast_neg_count_key(medium_df):
    """rolling_forecast must track negative forecast count."""
    models = ["HAR"]
    result = rolling_forecast(medium_df, models, window=100, scheme="rolling")
    assert "neg_forecast_count" in result
    assert "HAR" in result["neg_forecast_count"]


def test_expanding_forecast_more_data(medium_df):
    """Expanding window uses more data over time → generally better estimates."""
    models = ["HAR"]
    result_rw = rolling_forecast(medium_df, models, window=100, scheme="rolling")
    result_ew = rolling_forecast(medium_df, models, window=100, scheme="expanding")
    # Both should return finite forecasts for the same period
    rw_finite = np.isfinite(result_rw["HAR"]).sum()
    ew_finite = np.isfinite(result_ew["HAR"]).sum()
    # Both should have a reasonable number of finite forecasts
    assert rw_finite > 0 and ew_finite > 0


def test_rolling_vs_expanding_window_differ(medium_df):
    """Rolling and expanding forecasts should not be identical (different estimation windows)."""
    models = ["HAR"]
    result_rw = rolling_forecast(medium_df, models, window=100, scheme="rolling")
    result_ew = rolling_forecast(medium_df, models, window=100, scheme="expanding")
    # At least some forecasts should differ
    diff = result_rw["HAR"] - result_ew["HAR"]
    finite_diff = diff[np.isfinite(diff)]
    assert len(finite_diff) > 0
    # They should not all be identical (window effects differ)
    assert not np.allclose(result_rw["HAR"][np.isfinite(result_rw["HAR"])],
                           result_ew["HAR"][np.isfinite(result_ew["HAR"])], atol=0)


def test_rolling_window_too_large_raises(medium_df):
    """Window larger than data should raise ValueError."""
    with pytest.raises(ValueError):
        rolling_forecast(medium_df, ["HAR"], window=100_000, scheme="rolling")


def test_rolling_forecast_all_models(medium_df):
    """All 8 paper models should run without errors."""
    models = ["AR", "HAR", "ARQ", "HARQ", "HARQ_F", "HAR_J", "CHAR", "SHAR"]
    result = rolling_forecast(medium_df, models, window=100, scheme="rolling")
    for m in models:
        assert m in result, f"{m} missing from output"
        assert np.any(np.isfinite(result[m])), f"{m} has no finite forecasts"


# ─────────────────────────────────────────────────────────────────
# insample_fit
# ─────────────────────────────────────────────────────────────────

def test_insample_fit_keys(medium_df):
    """insample_fit must return dict with 'fitted', 'residuals', 'coefs', 'rsquared'."""
    models = ["HAR", "HARQ"]
    result = insample_fit(medium_df, models)
    for m in models:
        assert m in result
        for key in ["fitted", "residuals", "coefs", "rsquared"]:
            assert key in result[m], f"Missing {key} for {m}"


def test_insample_fit_rsquared_bounds(medium_df):
    """In-sample R^2 must be in [0, 1]."""
    result = insample_fit(medium_df, ["HAR", "HARQ"])
    for m in ["HAR", "HARQ"]:
        r2 = result[m]["rsquared"]
        assert 0 <= r2 <= 1.0 + 1e-10, f"{m}: R^2={r2} out of bounds"


def test_insample_fit_residuals_sum_near_zero(medium_df):
    """OLS residuals sum must be near zero (OLS property with constant)."""
    result = insample_fit(medium_df, ["HAR"])
    resid = result["HAR"]["residuals"]
    assert abs(np.sum(resid)) < 1.0, "Residuals should sum near zero"
