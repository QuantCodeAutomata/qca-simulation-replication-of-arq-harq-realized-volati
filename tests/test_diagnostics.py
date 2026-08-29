"""
Tests for persistence and implied lag-weight diagnostics.
"""
import numpy as np
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.diagnostics import (
    har_persistence,
    implied_har_weights,
    mean_lag,
    summarize_diagnostics,
)


# ─────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────

@pytest.fixture
def har_coefs():
    """Synthetic HAR coefficients: const=0, beta1=0.3, beta2=0.3, beta3=0.3."""
    return pd.Series({"const": 0.01, "RV_lag1": 0.3, "RV_lag5": 0.3, "RV_lag22": 0.3})


@pytest.fixture
def ar_coefs():
    """Synthetic AR(1) coefficients."""
    return pd.Series({"const": 0.005, "RV_lag1": 0.7})


@pytest.fixture
def harq_coefs():
    """Synthetic HARQ coefficients: same HAR base + negative interaction."""
    return pd.Series({
        "const": 0.01,
        "RV_lag1": 0.35,
        "RV_lag5": 0.25,
        "RV_lag22": 0.25,
        # Interaction key — using a name that includes 'interaction'
        "RV_lag1_interaction": -0.05,
    })


# ─────────────────────────────────────────────────────────────────
# har_persistence
# ─────────────────────────────────────────────────────────────────

def test_har_persistence_known_value(har_coefs):
    """HAR persistence = sum of all lag coefs = 0.9."""
    p = har_persistence(har_coefs)
    np.testing.assert_allclose(p, 0.9, rtol=1e-12)


def test_har_persistence_excludes_const(har_coefs):
    """The constant term must not contribute to persistence."""
    p = har_persistence(har_coefs)
    # If const were included: 0.01 + 0.3 + 0.3 + 0.3 = 0.91 ≠ 0.9
    assert abs(p - 0.91) > 1e-6


def test_ar_persistence(ar_coefs):
    """AR(1) persistence = beta_1 = 0.7."""
    p = har_persistence(ar_coefs)
    np.testing.assert_allclose(p, 0.7, rtol=1e-12)


def test_persistence_zero_coefficients():
    """All-zero lag coefficients → persistence = 0."""
    coefs = pd.Series({"const": 0.0, "RV_lag1": 0.0, "RV_lag5": 0.0, "RV_lag22": 0.0})
    p = har_persistence(coefs)
    np.testing.assert_allclose(p, 0.0, atol=1e-20)


# ─────────────────────────────────────────────────────────────────
# implied_har_weights
# ─────────────────────────────────────────────────────────────────

def test_implied_weights_shape(har_coefs):
    """implied_har_weights must return 22 weights."""
    w = implied_har_weights(har_coefs)
    assert w.shape == (22,)


def test_implied_weights_first_lag_largest(har_coefs):
    """Lag 1 weight = beta_1 + beta_2/5 + beta_3/22 (largest of all)."""
    w = implied_har_weights(har_coefs)
    # Each lag 2-5 = beta_2/5 + beta_3/22, and lag 6-22 = beta_3/22
    assert w[0] >= w[1], "Lag-1 weight should be at least as large as lag-2 weight"


def test_implied_weights_structure(har_coefs):
    """Lags 2-5 have equal weights; lags 6-22 have equal weights."""
    w = implied_har_weights(har_coefs)
    np.testing.assert_allclose(w[1:5], w[1], rtol=1e-12)  # lags 2-5 equal
    np.testing.assert_allclose(w[5:22], w[5], rtol=1e-12)  # lags 6-22 equal


def test_implied_weights_values(har_coefs):
    """Check exact weight values for known coefficients."""
    w = implied_har_weights(har_coefs)
    b1, b2, b3 = 0.3, 0.3, 0.3
    expected_w1 = b1 + b2 / 5 + b3 / 22
    expected_w2 = b2 / 5 + b3 / 22
    expected_w6 = b3 / 22
    np.testing.assert_allclose(w[0], expected_w1, rtol=1e-12)
    np.testing.assert_allclose(w[1], expected_w2, rtol=1e-12)
    np.testing.assert_allclose(w[5], expected_w6, rtol=1e-12)


# ─────────────────────────────────────────────────────────────────
# mean_lag
# ─────────────────────────────────────────────────────────────────

def test_mean_lag_uniform_weights():
    """All equal weights → mean lag = 11.5 (mean of 1..22)."""
    w = np.ones(22) / 22.0
    ml = mean_lag(w)
    np.testing.assert_allclose(ml, np.mean(np.arange(1, 23)), rtol=1e-12)


def test_mean_lag_all_on_lag_1():
    """All weight on lag 1 → mean lag = 1."""
    w = np.zeros(22)
    w[0] = 1.0
    ml = mean_lag(w)
    np.testing.assert_allclose(ml, 1.0, rtol=1e-12)


def test_mean_lag_zero_weights():
    """All zero weights → NaN (not a crash)."""
    w = np.zeros(22)
    ml = mean_lag(w)
    assert np.isnan(ml)


def test_mean_lag_monotone_relationship():
    """Weights concentrated near lag 1 → smaller mean lag than near lag 22."""
    w_front = np.zeros(22)
    w_front[0] = 1.0  # all weight on lag 1
    w_back = np.zeros(22)
    w_back[-1] = 1.0  # all weight on lag 22
    assert mean_lag(w_front) < mean_lag(w_back)


# ─────────────────────────────────────────────────────────────────
# HAR vs HARQ mean-lag: HARQ should be more front-loaded
# ─────────────────────────────────────────────────────────────────

def test_harq_more_front_loaded_than_har():
    """
    HARQ shifts implied lag weights toward more recent lags compared to HAR.

    For the same beta_2 + beta_3, if HARQ beta_1 is larger (compensating
    for downward-adjusted daily coefficient on high-RQ days), the mean lag is lower.
    """
    # HAR with balanced persistence
    har_coefs = pd.Series({"const": 0.0, "RV_lag1": 0.2, "RV_lag5": 0.4, "RV_lag22": 0.3})
    # HARQ with more weight on lag 1
    harq_coefs = pd.Series({"const": 0.0, "RV_lag1": 0.4, "RV_lag5": 0.3, "RV_lag22": 0.2})
    w_har = implied_har_weights(har_coefs)
    w_harq = implied_har_weights(harq_coefs)
    ml_har = mean_lag(w_har)
    ml_harq = mean_lag(w_harq)
    assert ml_harq < ml_har, "HARQ should have a smaller mean lag than HAR"


# ─────────────────────────────────────────────────────────────────
# summarize_diagnostics
# ─────────────────────────────────────────────────────────────────

def test_summarize_diagnostics_output(har_coefs, ar_coefs):
    """summarize_diagnostics returns a DataFrame with expected index."""
    coef_dict = {"HAR": har_coefs, "AR": ar_coefs}
    result = summarize_diagnostics(coef_dict)
    assert "Persistence" in result.columns
    assert "MeanLag" in result.columns
    assert "HAR" in result.index
    assert "AR" in result.index


def test_summarize_diagnostics_har_persistence(har_coefs):
    """Persistence for HAR in summarize_diagnostics matches har_persistence()."""
    result = summarize_diagnostics({"HAR": har_coefs})
    np.testing.assert_allclose(
        result.loc["HAR", "Persistence"], har_persistence(har_coefs), rtol=1e-12
    )
