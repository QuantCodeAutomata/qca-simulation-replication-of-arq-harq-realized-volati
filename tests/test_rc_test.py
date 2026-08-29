"""
Tests for White's Reality Check and stratified loss ratio analysis.
"""
import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.rc_test import (
    stationary_bootstrap_indices,
    reality_check,
    stratified_loss_ratios,
)


# ─────────────────────────────────────────────────────────────────
# stationary_bootstrap_indices
# ─────────────────────────────────────────────────────────────────

def test_bootstrap_indices_shape():
    """Indices must have shape (n_bootstrap, T)."""
    T, B, b = 100, 50, 5
    rng = np.random.default_rng(0)
    idx = stationary_bootstrap_indices(T, B, b, rng)
    assert idx.shape == (B, T)


def test_bootstrap_indices_in_range():
    """All indices must be in [0, T-1]."""
    T, B, b = 200, 30, 5
    rng = np.random.default_rng(1)
    idx = stationary_bootstrap_indices(T, B, b, rng)
    assert np.all(idx >= 0) and np.all(idx < T)


def test_bootstrap_indices_integer_type():
    """Indices must be integer-typed."""
    rng = np.random.default_rng(2)
    idx = stationary_bootstrap_indices(50, 10, 5, rng)
    assert np.issubdtype(idx.dtype, np.integer)


def test_bootstrap_different_seeds():
    """Different seeds must produce different index sequences (almost surely)."""
    rng1 = np.random.default_rng(0)
    rng2 = np.random.default_rng(999)
    idx1 = stationary_bootstrap_indices(100, 20, 5, rng1)
    idx2 = stationary_bootstrap_indices(100, 20, 5, rng2)
    assert not np.array_equal(idx1, idx2)


def test_bootstrap_reproducibility():
    """Same seed must produce identical indices."""
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    idx1 = stationary_bootstrap_indices(100, 20, 5, rng1)
    idx2 = stationary_bootstrap_indices(100, 20, 5, rng2)
    np.testing.assert_array_equal(idx1, idx2)


# ─────────────────────────────────────────────────────────────────
# reality_check — structure
# ─────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_differentials():
    """Loss differentials where HARQ clearly beats all competitors."""
    rng = np.random.default_rng(7)
    T, K = 300, 4
    # All differentials positive on average (HARQ always better)
    d = rng.standard_normal((T, K)) + 2.0
    return d


@pytest.fixture
def zero_differentials():
    """Loss differentials centred at zero (no model dominates)."""
    rng = np.random.default_rng(8)
    T, K = 300, 4
    return rng.standard_normal((T, K))


def test_rc_returns_required_keys(synthetic_differentials):
    """reality_check must return dict with 'stat', 'p_value', 'boot_dist', 'mean_diffs'."""
    result = reality_check(synthetic_differentials, n_bootstrap=99, seed=0)
    for key in ["stat", "p_value", "boot_dist", "mean_diffs"]:
        assert key in result, f"Missing key: {key}"


def test_rc_pvalue_in_unit_interval(synthetic_differentials):
    """P-value must be in [0, 1]."""
    result = reality_check(synthetic_differentials, n_bootstrap=99, seed=0)
    assert 0.0 <= result["p_value"] <= 1.0


def test_rc_boot_dist_shape(synthetic_differentials):
    """Bootstrap distribution must have n_bootstrap elements."""
    n_boot = 99
    result = reality_check(synthetic_differentials, n_bootstrap=n_boot, seed=0)
    assert len(result["boot_dist"]) == n_boot


def test_rc_mean_diffs_shape(synthetic_differentials):
    """mean_diffs must have K elements (one per competitor)."""
    K = synthetic_differentials.shape[1]
    result = reality_check(synthetic_differentials, n_bootstrap=99, seed=0)
    assert len(result["mean_diffs"]) == K


def test_rc_stat_is_min_of_mean_diffs(synthetic_differentials):
    """Observed stat = min_k mean(d_t^k)."""
    result = reality_check(synthetic_differentials, n_bootstrap=99, seed=0)
    expected = float(np.min(np.nanmean(synthetic_differentials, axis=0)))
    np.testing.assert_allclose(result["stat"], expected, rtol=1e-12)


# ─────────────────────────────────────────────────────────────────
# reality_check — power properties
# ─────────────────────────────────────────────────────────────────

def test_rc_low_pvalue_when_harq_clearly_better(synthetic_differentials):
    """When HARQ clearly beats all competitors, p-value should be small."""
    result = reality_check(synthetic_differentials, n_bootstrap=999, seed=42)
    assert result["p_value"] < 0.1, f"Expected low p-value; got {result['p_value']:.3f}"


def test_rc_high_pvalue_when_no_difference(zero_differentials):
    """When differentials are centred at zero, p-value should not be tiny."""
    result = reality_check(zero_differentials, n_bootstrap=999, seed=42)
    # With pure noise, we don't always get p > 0.5 but should be >> 0 more often
    # at least it shouldn't reject at 1% level most of the time
    assert result["p_value"] > 0.01, f"Unexpected low p-value for zero differentials"


def test_rc_reproducibility():
    """Same seed produces identical result."""
    rng = np.random.default_rng(5)
    d = rng.standard_normal((200, 3)) + 0.5
    r1 = reality_check(d, n_bootstrap=99, seed=123)
    r2 = reality_check(d, n_bootstrap=99, seed=123)
    np.testing.assert_allclose(r1["p_value"], r2["p_value"])
    np.testing.assert_array_equal(r1["boot_dist"], r2["boot_dist"])


# ─────────────────────────────────────────────────────────────────
# stratified_loss_ratios
# ─────────────────────────────────────────────────────────────────

@pytest.fixture
def stratified_data():
    rng = np.random.default_rng(20)
    T = 500
    actual = np.abs(rng.standard_normal(T)) + 0.01
    # HARQ is better in high-RQ days (top 5%)
    rq_lag1 = np.abs(rng.standard_normal(T)) + 0.5
    threshold = np.quantile(rq_lag1, 0.95)
    harq_fc = actual.copy()
    har_fc = actual.copy()
    # On high-RQ days, HARQ error is much smaller
    high_mask = rq_lag1 >= threshold
    harq_fc[high_mask] += 0.01
    har_fc[high_mask] += 0.2
    # On low-RQ days, roughly equal
    harq_fc[~high_mask] += 0.05
    har_fc[~high_mask] += 0.05
    return actual, harq_fc, har_fc, rq_lag1


def test_stratified_returns_required_keys(stratified_data):
    """stratified_loss_ratios must return correct keys."""
    actual, harq_fc, har_fc, rq_lag1 = stratified_data
    result = stratified_loss_ratios(actual, harq_fc, har_fc, rq_lag1)
    for key in ["ratio_high_rq", "ratio_low_rq", "threshold_rq", "n_high_rq", "n_low_rq"]:
        assert key in result, f"Missing key: {key}"


def test_stratified_ratios_bounded(stratified_data):
    """Loss ratios should be finite positive numbers."""
    actual, harq_fc, har_fc, rq_lag1 = stratified_data
    result = stratified_loss_ratios(actual, harq_fc, har_fc, rq_lag1)
    assert np.isfinite(result["ratio_high_rq"])
    assert np.isfinite(result["ratio_low_rq"])
    assert result["ratio_high_rq"] > 0
    assert result["ratio_low_rq"] > 0


def test_stratified_high_rq_smaller_ratio(stratified_data):
    """HARQ/HAR loss ratio should be lower in high-RQ days than low-RQ days."""
    actual, harq_fc, har_fc, rq_lag1 = stratified_data
    result = stratified_loss_ratios(actual, harq_fc, har_fc, rq_lag1)
    assert result["ratio_high_rq"] < result["ratio_low_rq"], \
        "Expected HARQ advantage to be stronger on high-RQ days"


def test_stratified_counts_partition(stratified_data):
    """n_high_rq + n_low_rq should equal total (minus NaN)."""
    actual, harq_fc, har_fc, rq_lag1 = stratified_data
    result = stratified_loss_ratios(actual, harq_fc, har_fc, rq_lag1)
    assert result["n_high_rq"] + result["n_low_rq"] == len(rq_lag1)


def test_stratified_top5_percent(stratified_data):
    """Top 5% cutoff should give approximately 5% of observations."""
    actual, harq_fc, har_fc, rq_lag1 = stratified_data
    T = len(rq_lag1)
    result = stratified_loss_ratios(actual, harq_fc, har_fc, rq_lag1, top_pct=0.05)
    pct_high = result["n_high_rq"] / T
    # Allow slight rounding around 5%
    assert 0.03 <= pct_high <= 0.08, f"Expected ~5% high-RQ; got {pct_high:.2%}"


def test_stratified_qlike_loss(stratified_data):
    """stratified_loss_ratios works with QLIKE loss function."""
    actual, harq_fc, har_fc, rq_lag1 = stratified_data
    result = stratified_loss_ratios(actual, harq_fc, har_fc, rq_lag1, loss_fn="QLIKE")
    assert np.isfinite(result["ratio_high_rq"])
    assert np.isfinite(result["ratio_low_rq"])
