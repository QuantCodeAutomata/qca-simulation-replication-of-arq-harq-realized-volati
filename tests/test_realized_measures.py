"""
Tests for realized-measure construction from intraday returns.

Validates correctness of RV, RQ, BPV, J, RVp, RVn computations and
the realized-measure sampling pipeline.
"""
import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.realized_measures import (
    realized_variance,
    realized_quarticity,
    bipower_variation,
    jump_component,
    signed_semivariance,
    compute_all_measures,
    sample_returns_at_frequency,
    MU1,
)


# ─────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────

@pytest.fixture
def simple_returns():
    """Small deterministic return matrix for exact arithmetic tests."""
    rng = np.random.default_rng(0)
    return rng.standard_normal((20, 78))


@pytest.fixture
def constant_returns():
    """All returns = c → known analytical answers."""
    c = 0.01
    returns = np.full((5, 78), c)
    return returns, c


# ─────────────────────────────────────────────────────────────────
# realized_variance
# ─────────────────────────────────────────────────────────────────

def test_rv_non_negative(simple_returns):
    """RV = sum(r^2) must always be >= 0."""
    RV = realized_variance(simple_returns)
    assert np.all(RV >= 0), "RV should be non-negative"


def test_rv_known_value(constant_returns):
    """RV of constant returns = M * c^2."""
    returns, c = constant_returns
    M = returns.shape[1]
    RV = realized_variance(returns)
    expected = M * c ** 2
    np.testing.assert_allclose(RV, expected, rtol=1e-12)


def test_rv_shape(simple_returns):
    """RV output shape = (n_days,)."""
    RV = realized_variance(simple_returns)
    assert RV.shape == (simple_returns.shape[0],)


def test_rv_zero_returns():
    """RV of all-zero returns = 0."""
    returns = np.zeros((3, 50))
    RV = realized_variance(returns)
    np.testing.assert_array_equal(RV, np.zeros(3))


# ─────────────────────────────────────────────────────────────────
# realized_quarticity
# ─────────────────────────────────────────────────────────────────

def test_rq_non_negative(simple_returns):
    """RQ = (M/3) sum r^4 must be >= 0."""
    M = simple_returns.shape[1]
    RQ = realized_quarticity(simple_returns, M)
    assert np.all(RQ >= 0)


def test_rq_known_value(constant_returns):
    """RQ of constant returns = (M/3) * M * c^4."""
    returns, c = constant_returns
    M = returns.shape[1]
    RQ = realized_quarticity(returns, M)
    expected = (M / 3.0) * M * c ** 4
    np.testing.assert_allclose(RQ, expected, rtol=1e-12)


def test_rq_scaling_factor():
    """Verify (M/3) scaling exactly."""
    returns = np.ones((1, 30))
    M = 30
    RQ = realized_quarticity(returns, M)
    assert abs(RQ[0] - (M / 3.0) * M * 1.0) < 1e-12


# ─────────────────────────────────────────────────────────────────
# bipower_variation
# ─────────────────────────────────────────────────────────────────

def test_bpv_non_negative(simple_returns):
    """BPV must be >= 0."""
    BPV = bipower_variation(simple_returns)
    assert np.all(BPV >= 0)


def test_bpv_mu1_value():
    """Check mu_1 = sqrt(2/pi) is used correctly in BPV."""
    assert abs(MU1 - np.sqrt(2.0 / np.pi)) < 1e-15


def test_bpv_constant_returns(constant_returns):
    """BPV of constant returns: mu1^{-2} * (M-1) * c^2."""
    returns, c = constant_returns
    M = returns.shape[1]
    BPV = bipower_variation(returns)
    expected = (1.0 / MU1 ** 2) * (M - 1) * c ** 2
    np.testing.assert_allclose(BPV, expected, rtol=1e-12)


def test_bpv_shape(simple_returns):
    """BPV output shape = (n_days,)."""
    BPV = bipower_variation(simple_returns)
    assert BPV.shape == (simple_returns.shape[0],)


# ─────────────────────────────────────────────────────────────────
# jump_component
# ─────────────────────────────────────────────────────────────────

def test_jump_non_negative(simple_returns):
    """J = max(RV - BPV, 0) must be >= 0."""
    M = simple_returns.shape[1]
    RV = realized_variance(simple_returns)
    BPV = bipower_variation(simple_returns)
    J = jump_component(RV, BPV)
    assert np.all(J >= 0)


def test_jump_clamps_negative():
    """When BPV > RV, J should be 0 (not negative)."""
    RV = np.array([1.0, 0.5])
    BPV = np.array([1.5, 0.3])
    J = jump_component(RV, BPV)
    assert J[0] == 0.0
    np.testing.assert_allclose(J[1], 0.2, rtol=1e-12)


# ─────────────────────────────────────────────────────────────────
# signed_semivariance
# ─────────────────────────────────────────────────────────────────

def test_semivariance_partition(simple_returns):
    """RV^+ + RV^- must equal RV for random returns (no exact zeros)."""
    RV = realized_variance(simple_returns)
    RVp, RVn = signed_semivariance(simple_returns)
    np.testing.assert_allclose(RVp + RVn, RV, rtol=1e-12)


def test_semivariance_non_negative(simple_returns):
    """Both RV^+ and RV^- must be >= 0."""
    RVp, RVn = signed_semivariance(simple_returns)
    assert np.all(RVp >= 0)
    assert np.all(RVn >= 0)


def test_semivariance_all_positive():
    """All positive returns → RV^- = 0."""
    returns = np.abs(np.random.default_rng(1).standard_normal((3, 50)))
    RVp, RVn = signed_semivariance(returns)
    np.testing.assert_array_equal(RVn, np.zeros(3))


def test_semivariance_all_negative():
    """All negative returns → RV^+ = 0."""
    returns = -np.abs(np.random.default_rng(2).standard_normal((3, 50)))
    RVp, RVn = signed_semivariance(returns)
    np.testing.assert_array_equal(RVp, np.zeros(3))


# ─────────────────────────────────────────────────────────────────
# sample_returns_at_frequency
# ─────────────────────────────────────────────────────────────────

def test_sampling_shape():
    """Output shape should be (n_days, M)."""
    rng = np.random.default_rng(5)
    fine = rng.standard_normal((10, 390))
    coarse = sample_returns_at_frequency(fine, 78, 390)
    assert coarse.shape == (10, 78)


def test_sampling_aggregation():
    """Each coarse return = sum of corresponding fine-grid block."""
    fine = np.arange(390, dtype=float).reshape(1, 390)
    M = 5
    coarse = sample_returns_at_frequency(fine, M, 390)
    block = 390 // M  # = 78
    for j in range(M):
        expected = np.sum(fine[0, j * block: (j + 1) * block])
        np.testing.assert_allclose(coarse[0, j], expected, rtol=1e-12)


def test_sampling_divisibility():
    """Raises AssertionError when n_intervals is not divisible by M."""
    fine = np.ones((5, 100))
    with pytest.raises(AssertionError):
        sample_returns_at_frequency(fine, 7, 100)


# ─────────────────────────────────────────────────────────────────
# compute_all_measures
# ─────────────────────────────────────────────────────────────────

def test_compute_all_keys(simple_returns):
    """compute_all_measures must return all required keys."""
    M = simple_returns.shape[1]
    meas = compute_all_measures(simple_returns, M)
    for key in ["RV", "RQ", "BPV", "J", "RVp", "RVn"]:
        assert key in meas, f"Missing key: {key}"


def test_compute_all_positivity(simple_returns):
    """All measures from compute_all_measures must be >= 0."""
    M = simple_returns.shape[1]
    meas = compute_all_measures(simple_returns, M)
    for key, arr in meas.items():
        assert np.all(arr >= 0), f"{key} has negative values"


def test_compute_all_consistency(simple_returns):
    """J = max(RV - BPV, 0); RVp + RVn = RV."""
    M = simple_returns.shape[1]
    meas = compute_all_measures(simple_returns, M)
    expected_J = np.maximum(meas["RV"] - meas["BPV"], 0.0)
    np.testing.assert_allclose(meas["J"], expected_J, rtol=1e-12)
    np.testing.assert_allclose(meas["RVp"] + meas["RVn"], meas["RV"], rtol=1e-12)
