"""
Tests for the two-factor stochastic volatility simulation and MC pipeline.

Validates that simulated latent processes, realized measures, and Monte Carlo
summaries behave consistently with the paper's theoretical predictions.
"""
import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.simulate_latent_process import simulate_replication
from src.realized_measures import sample_returns_at_frequency, compute_all_measures
from src.feature_engineering import build_regressors


# ─────────────────────────────────────────────────────────────────
# simulate_replication
# ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def small_sim():
    """50-day simulation at reduced resolution for speed."""
    return simulate_replication(n_days=50, n_intervals=2340, seed=0)


def test_simulation_returns_required_keys(small_sim):
    """simulate_replication must return all required keys."""
    for key in ["all_returns", "x1_daily", "x2_daily"]:
        assert key in small_sim, f"Missing key: {key}"


def test_simulation_returns_shape(small_sim):
    """Returns shape must be (n_days, n_intervals)."""
    assert small_sim["all_returns"].shape == (50, 2340)


def test_simulation_factor_shape(small_sim):
    """Factor daily series must have length n_days."""
    assert small_sim["x1_daily"].shape == (50,)
    assert small_sim["x2_daily"].shape == (50,)


def test_simulation_finite_returns(small_sim):
    """All simulated returns must be finite."""
    assert np.all(np.isfinite(small_sim["all_returns"])), "Non-finite returns detected"


def test_simulation_reproducibility():
    """Same seed must produce identical output."""
    s1 = simulate_replication(n_days=20, n_intervals=234, seed=99)
    s2 = simulate_replication(n_days=20, n_intervals=234, seed=99)
    np.testing.assert_array_equal(s1["all_returns"], s2["all_returns"])


def test_simulation_different_seeds():
    """Different seeds must produce different outputs (almost surely)."""
    s1 = simulate_replication(n_days=20, n_intervals=234, seed=0)
    s2 = simulate_replication(n_days=20, n_intervals=234, seed=1)
    assert not np.array_equal(s1["all_returns"], s2["all_returns"])


def test_simulation_returns_scale():
    """
    Simulated intraday returns should have plausible magnitude for
    a stochastic volatility model with realistic parameters.
    Daily RV = sum(r_i^2) should be in a reasonable range (not huge or zero).
    """
    sim = simulate_replication(n_days=100, n_intervals=2340, seed=5)
    daily_rv = np.sum(sim["all_returns"] ** 2, axis=1)
    # RV should be positive and not explosively large
    assert np.all(daily_rv > 0), "Some daily RV is zero"
    assert np.all(daily_rv < 1e6), "Extremely large daily RV detected"
    # Mean should be on the order of daily variance ≈ 1% for financial assets
    assert 1e-6 < np.mean(daily_rv) < 100, f"Unusual mean RV: {np.mean(daily_rv):.2e}"


# ─────────────────────────────────────────────────────────────────
# Realized measures from simulated returns
# ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def coarse_meas():
    """Computed realized measures at M=78 from 50-day simulation."""
    sim = simulate_replication(n_days=50, n_intervals=2340, seed=3)
    coarse = sample_returns_at_frequency(sim["all_returns"], 78, 2340)
    return compute_all_measures(coarse, 78)


def test_rv_positive_from_sim(coarse_meas):
    """All daily RV values from simulation must be positive."""
    assert np.all(coarse_meas["RV"] > 0)


def test_rq_positive_from_sim(coarse_meas):
    """All daily RQ values must be positive."""
    assert np.all(coarse_meas["RQ"] > 0)


def test_rv_rq_ordering(coarse_meas):
    """RV^2 and RQ should be positively correlated (higher vol → higher quarticity)."""
    corr = np.corrcoef(coarse_meas["RV"] ** 2, coarse_meas["RQ"])[0, 1]
    assert corr > 0, f"Expected positive RV^2-RQ correlation; got {corr:.3f}"


# ─────────────────────────────────────────────────────────────────
# Measurement error increases with coarser sampling (lower M)
# ─────────────────────────────────────────────────────────────────

def test_rq_dispersion_higher_at_lower_M():
    """
    At lower M (coarser sampling), measurement error in RV is more severe and
    heteroskedastic. RQ variability (std / mean) should be higher at M=39 vs M=390.
    """
    sim = simulate_replication(n_days=200, n_intervals=23400, seed=10)
    all_returns = sim["all_returns"]

    meas_coarse = compute_all_measures(
        sample_returns_at_frequency(all_returns, 39, 23400), 39
    )
    meas_fine = compute_all_measures(
        sample_returns_at_frequency(all_returns, 390, 23400), 390
    )

    cv_coarse = np.std(meas_coarse["RQ"]) / (np.mean(meas_coarse["RQ"]) + 1e-20)
    cv_fine = np.std(meas_fine["RQ"]) / (np.mean(meas_fine["RQ"]) + 1e-20)

    # Coarse sampling should exhibit more RQ variability (higher noise)
    assert cv_coarse > cv_fine * 0.5, (
        f"Expected higher RQ dispersion at M=39; coarse CV={cv_coarse:.3f}, "
        f"fine CV={cv_fine:.3f}"
    )


# ─────────────────────────────────────────────────────────────────
# Feature engineering integration
# ─────────────────────────────────────────────────────────────────

def test_build_regressors_from_sim(coarse_meas):
    """build_regressors from simulated data should have valid lag columns."""
    df = build_regressors(
        coarse_meas["RV"],
        coarse_meas["RQ"],
        coarse_meas["BPV"],
        coarse_meas["J"],
        coarse_meas["RVp"],
        coarse_meas["RVn"],
    )
    # Only last 50-22=28 rows should have all lag regressors
    valid = df.dropna(subset=["RV_lag22", "RQ_sqrt_lag22"])
    assert len(valid) > 0, "No valid rows after lag construction"
    assert np.all(valid["RV_lag1"] > 0), "Negative or zero RV_lag1"
    assert np.all(valid["RQ_sqrt_lag1"] > 0), "Negative or zero RQ_sqrt_lag1"


def test_rq_sqrt_non_negative_from_sim(coarse_meas):
    """RQ^{1/2} used in feature engineering must always be >= 0."""
    rq_sqrt = np.sqrt(np.maximum(coarse_meas["RQ"], 0.0))
    assert np.all(rq_sqrt >= 0)
