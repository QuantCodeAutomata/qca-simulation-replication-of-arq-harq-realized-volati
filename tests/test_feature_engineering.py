"""
Tests for feature engineering: lag averages and regressor DataFrame construction.
"""
import numpy as np
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.feature_engineering import build_regressors, lag_averages


# ─────────────────────────────────────────────────────────────────
# lag_averages — returns (lag1, lag5, lag22) tuple
# ─────────────────────────────────────────────────────────────────

def test_lag_averages_daily():
    """lag_averages returns a tuple of 3 arrays; lag-1 element equals previous value."""
    x = np.arange(10.0) + 1.0
    lag1, lag5, lag22 = lag_averages(x)
    # lag1[t] = x[t-1]; first element is NaN
    assert np.isnan(lag1[0])
    np.testing.assert_allclose(lag1[1], x[0], rtol=1e-12)
    np.testing.assert_allclose(lag1[5], x[4], rtol=1e-12)


def test_lag_averages_weekly():
    """lag-5 component is the mean of the previous 5 values."""
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    _, lag5, _ = lag_averages(x)
    # lag5[5] = mean(x[0:5]) = 3.0
    assert np.isnan(lag5[4])
    np.testing.assert_allclose(lag5[5], np.mean(x[:5]), rtol=1e-12)


def test_lag_averages_monthly():
    """lag-22 component requires at least 22 preceding observations."""
    x = np.ones(30)
    _, _, lag22 = lag_averages(x)
    assert np.all(np.isnan(lag22[:22]))
    np.testing.assert_allclose(lag22[22], 1.0, rtol=1e-12)


def test_lag_averages_nan_propagation():
    """NaN in input propagates into the rolling lag window."""
    x = np.ones(10)
    x[2] = np.nan
    _, lag5, _ = lag_averages(x)
    # lag5[5] includes x[0:5], and x[2] is NaN → lag5[5] is NaN
    assert np.isnan(lag5[5])


def test_lag_averages_shape():
    """All 3 output arrays have the same shape as the input."""
    x = np.random.default_rng(0).standard_normal(100)
    lag1, lag5, lag22 = lag_averages(x)
    assert lag1.shape == x.shape
    assert lag5.shape == x.shape
    assert lag22.shape == x.shape


# ─────────────────────────────────────────────────────────────────
# build_regressors
# ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def regressor_data():
    rng = np.random.default_rng(99)
    n = 100
    RV = np.abs(rng.standard_normal(n)) + 0.01
    RQ = RV ** 2 * n
    BPV = RV * 0.95
    J = np.maximum(RV - BPV, 0.0)
    RVp = RV * 0.5
    RVn = RV - RVp
    return build_regressors(RV, RQ, BPV, J, RVp, RVn)


def test_build_regressors_required_columns(regressor_data):
    """build_regressors must include all required column names."""
    required = [
        "RV", "RV_lag1", "RV_lag5", "RV_lag22",
        "RQ", "RQ_lag1", "RQ_sqrt_lag1", "RQ_sqrt_lag5", "RQ_sqrt_lag22",
        "BPV_lag1", "BPV_lag5", "BPV_lag22",
        "J_lag1", "RVp_lag1", "RVn_lag1",
    ]
    for col in required:
        assert col in regressor_data.columns, f"Missing column: {col}"


def test_build_regressors_rv_lag1_offset(regressor_data):
    """RV_lag1[t] must equal RV[t-1]."""
    df = regressor_data
    valid = df.dropna(subset=["RV_lag1"])
    # First row of valid data: RV_lag1 = RV from the previous row
    idx = valid.index[0]
    assert abs(df.loc[idx, "RV_lag1"] - df.loc[idx - 1, "RV"]) < 1e-12


def test_build_regressors_weekly_lag_value(regressor_data):
    """RV_lag5[t] = mean(RV[t-5:t])."""
    df = regressor_data
    valid = df.dropna(subset=["RV_lag5"])
    idx = valid.index[0]  # first row with valid weekly lag
    expected = df["RV"].values[idx - 5: idx].mean()
    np.testing.assert_allclose(df.loc[idx, "RV_lag5"], expected, rtol=1e-12)


def test_build_regressors_rq_sqrt():
    """RQ_sqrt_lag1 = sqrt(RQ_lag1)."""
    rng = np.random.default_rng(3)
    n = 50
    RV = np.abs(rng.standard_normal(n)) + 0.01
    RQ = RV ** 2 * n
    BPV = RV * 0.95
    J = np.maximum(RV - BPV, 0.0)
    RVp = RV * 0.5
    RVn = RV - RVp
    df = build_regressors(RV, RQ, BPV, J, RVp, RVn)
    valid = df.dropna(subset=["RQ_lag1", "RQ_sqrt_lag1"])
    np.testing.assert_allclose(
        valid["RQ_sqrt_lag1"].values,
        np.sqrt(valid["RQ_lag1"].values),
        rtol=1e-12,
    )


def test_build_regressors_first_22_rows_nan():
    """First 22 rows should have NaN for the monthly lag regressor."""
    rng = np.random.default_rng(4)
    n = 60
    RV = np.abs(rng.standard_normal(n)) + 0.01
    RQ = RV ** 2 * n
    BPV = RV * 0.95
    J = np.zeros(n)
    RVp = RV * 0.5
    RVn = RV - RVp
    df = build_regressors(RV, RQ, BPV, J, RVp, RVn)
    assert df["RV_lag22"].iloc[:22].isna().all()


def test_build_regressors_single_row():
    """build_regressors handles edge case of 1-row input gracefully."""
    RV = np.array([0.01])
    RQ = np.array([0.001])
    BPV = np.array([0.009])
    J = np.array([0.001])
    RVp = np.array([0.005])
    RVn = np.array([0.005])
    df = build_regressors(RV, RQ, BPV, J, RVp, RVn)
    # All lag values should be NaN for a single row
    assert df["RV_lag1"].isna().all()
    assert df["RV_lag22"].isna().all()


def test_build_regressors_shape(regressor_data):
    """Output DataFrame must have same number of rows as input."""
    # The input had 100 rows
    assert len(regressor_data) == 100
