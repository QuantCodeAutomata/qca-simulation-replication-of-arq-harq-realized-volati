"""
Tests for forecast evaluation loss functions: MSE and QLIKE.
"""
import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.metrics import mse, qlike, avg_loss, loss_ratio, compute_all_losses


# ─────────────────────────────────────────────────────────────────
# MSE
# ─────────────────────────────────────────────────────────────────

def test_mse_perfect_forecast():
    """MSE = 0 when forecast equals actual."""
    actual = np.array([1.0, 2.0, 3.0])
    fc = actual.copy()
    result = mse(actual, fc)
    np.testing.assert_allclose(result, 0.0, atol=1e-20)


def test_mse_known_value():
    """MSE = (1-2)^2 = 1."""
    actual = np.array([1.0])
    fc = np.array([2.0])
    result = mse(actual, fc)
    np.testing.assert_allclose(result, np.array([1.0]), rtol=1e-12)


def test_mse_non_negative():
    """MSE loss is always >= 0."""
    rng = np.random.default_rng(0)
    actual = np.abs(rng.standard_normal(100)) + 0.001
    fc = np.abs(rng.standard_normal(100)) + 0.001
    result = mse(actual, fc)
    assert np.all(result[~np.isnan(result)] >= 0)


def test_mse_negative_forecast_is_nan():
    """Non-positive forecast → NaN loss (do not silently clip)."""
    actual = np.array([1.0, 1.0])
    fc = np.array([-0.1, 0.0])
    result = mse(actual, fc)
    assert np.isnan(result[0])
    assert np.isnan(result[1])


def test_mse_nan_propagation():
    """NaN in actual or forecast → NaN in output."""
    actual = np.array([1.0, np.nan, 1.0])
    fc = np.array([1.0, 1.0, np.nan])
    result = mse(actual, fc)
    assert np.isnan(result[1])
    assert np.isnan(result[2])


# ─────────────────────────────────────────────────────────────────
# QLIKE
# ─────────────────────────────────────────────────────────────────

def test_qlike_minimum_at_perfect_forecast():
    """QLIKE = r - log(r) - 1 is minimised at r=1 (forecast = actual)."""
    actual = np.array([0.5, 1.0, 2.0])
    result = qlike(actual, actual)
    np.testing.assert_allclose(result, 0.0, atol=1e-14)


def test_qlike_non_negative():
    """QLIKE >= 0 for all valid inputs (since r - log(r) - 1 >= 0 for r>0)."""
    actual = np.array([0.5, 1.0, 2.0])
    fc = np.array([0.3, 1.5, 1.8])
    result = qlike(actual, fc)
    assert np.all(result[~np.isnan(result)] >= 0)


def test_qlike_known_value():
    """QLIKE when actual=2, fc=1: 2/1 - log(2) - 1 = 1 - log(2)."""
    actual = np.array([2.0])
    fc = np.array([1.0])
    result = qlike(actual, fc)
    expected = 2.0 / 1.0 - np.log(2.0 / 1.0) - 1.0
    np.testing.assert_allclose(result[0], expected, rtol=1e-12)


def test_qlike_negative_forecast_is_nan():
    """Non-positive forecast → NaN (never silently clipped)."""
    actual = np.array([1.0])
    fc = np.array([-1.0])
    result = qlike(actual, fc)
    assert np.isnan(result[0])


# ─────────────────────────────────────────────────────────────────
# avg_loss
# ─────────────────────────────────────────────────────────────────

def test_avg_loss_mse():
    """avg_loss MSE = mean of element-wise MSE."""
    actual = np.array([1.0, 2.0, 3.0])
    fc = np.array([2.0, 2.0, 2.0])
    expected = np.mean([(1 - 2) ** 2, (2 - 2) ** 2, (3 - 2) ** 2])
    result = avg_loss(actual, fc, "MSE")
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_avg_loss_qlike():
    """avg_loss QLIKE is a scalar float."""
    actual = np.array([1.0, 2.0])
    fc = np.array([1.5, 1.8])
    result = avg_loss(actual, fc, "QLIKE")
    assert np.isfinite(result)
    assert isinstance(result, float)


def test_avg_loss_invalid():
    """avg_loss raises ValueError for unknown loss function."""
    with pytest.raises(ValueError):
        avg_loss(np.ones(5), np.ones(5), "RMSE")


def test_avg_loss_ignores_nan():
    """avg_loss ignores NaN pairs without raising an exception."""
    actual = np.array([1.0, np.nan, 2.0])
    fc = np.array([1.0, 1.0, 2.0])
    result = avg_loss(actual, fc, "MSE")
    expected = avg_loss(np.array([1.0, 2.0]), np.array([1.0, 2.0]), "MSE")
    np.testing.assert_allclose(result, expected, rtol=1e-12)


# ─────────────────────────────────────────────────────────────────
# loss_ratio
# ─────────────────────────────────────────────────────────────────

def test_loss_ratio_perfect_model():
    """Model that forecasts perfectly has ratio = 0."""
    actual = np.array([1.0, 2.0, 3.0])
    perfect = actual.copy()
    benchmark = np.array([2.0, 3.0, 4.0])
    ratio = loss_ratio(actual, perfect, benchmark, "MSE")
    assert ratio == 0.0


def test_loss_ratio_equal_models():
    """When model and benchmark are equal, ratio = 1."""
    actual = np.array([1.0, 2.0])
    fc = np.array([1.5, 2.5])
    ratio = loss_ratio(actual, fc, fc, "MSE")
    np.testing.assert_allclose(ratio, 1.0, rtol=1e-12)


def test_loss_ratio_below_one_when_model_better():
    """Ratio < 1 when model beats benchmark."""
    actual = np.array([1.0, 2.0, 3.0])
    model_fc = actual + 0.1     # small error
    bench_fc = actual + 1.0     # large error
    ratio = loss_ratio(actual, model_fc, bench_fc, "MSE")
    assert ratio < 1.0


# ─────────────────────────────────────────────────────────────────
# compute_all_losses
# ─────────────────────────────────────────────────────────────────

def test_compute_all_losses_keys():
    """compute_all_losses returns correct keys for each model."""
    rng = np.random.default_rng(10)
    actual = np.abs(rng.standard_normal(100)) + 0.01
    forecasts = {
        "HAR": actual + 0.1,
        "HARQ": actual + 0.05,
    }
    result = compute_all_losses(actual, forecasts, benchmark="HAR")
    for model in ["HAR", "HARQ"]:
        for key in ["MSE_avg", "QLIKE_avg", "MSE_ratio", "QLIKE_ratio"]:
            assert key in result[model], f"Missing {key} for {model}"


def test_compute_all_losses_har_ratio_is_one():
    """The benchmark model (HAR) should have loss ratios = 1."""
    rng = np.random.default_rng(11)
    actual = np.abs(rng.standard_normal(100)) + 0.01
    forecasts = {"HAR": actual + 0.2, "HARQ": actual + 0.1}
    result = compute_all_losses(actual, forecasts, "HAR")
    np.testing.assert_allclose(result["HAR"]["MSE_ratio"], 1.0, rtol=1e-12)
    np.testing.assert_allclose(result["HAR"]["QLIKE_ratio"], 1.0, rtol=1e-12)


def test_compute_all_losses_harq_ratio_lower():
    """HARQ with smaller error should produce ratio < 1 relative to HAR."""
    rng = np.random.default_rng(12)
    actual = np.abs(rng.standard_normal(100)) + 0.01
    forecasts = {"HAR": actual + 0.3, "HARQ": actual + 0.01}
    result = compute_all_losses(actual, forecasts, "HAR")
    assert result["HARQ"]["MSE_ratio"] < 1.0
