"""
Forecast evaluation loss functions.

MSE   = (RV_t - F_t)^2
QLIKE = RV_t / F_t - log(RV_t / F_t) - 1

Both require RV_t > 0 and F_t > 0. Missing values (NaN) are excluded pair-wise.
"""
from __future__ import annotations

import numpy as np


def mse(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """
    Mean Squared Error loss per observation.

    Parameters
    ----------
    actual   : realized variance series, shape (T,)
    forecast : point forecasts, shape (T,)

    Returns
    -------
    loss : shape (T,) — NaN where either input is NaN or forecast <= 0
    """
    loss = np.full(len(actual), np.nan)
    valid = np.isfinite(actual) & np.isfinite(forecast) & (forecast > 0) & (actual > 0)
    loss[valid] = (actual[valid] - forecast[valid]) ** 2
    return loss


def qlike(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """
    QLIKE loss per observation.

    QLIKE_t = RV_t / F_t - log(RV_t / F_t) - 1

    Parameters
    ----------
    actual   : realized variance series, shape (T,)
    forecast : point forecasts (must be positive), shape (T,)

    Returns
    -------
    loss : shape (T,) — NaN where either input is NaN or forecast <= 0
    """
    loss = np.full(len(actual), np.nan)
    valid = np.isfinite(actual) & np.isfinite(forecast) & (forecast > 0) & (actual > 0)
    ratio = actual[valid] / forecast[valid]
    loss[valid] = ratio - np.log(ratio) - 1.0
    return loss


def avg_loss(actual: np.ndarray, forecast: np.ndarray, loss_fn: str = "MSE") -> float:
    """
    Compute average loss, ignoring NaN pairs.

    Parameters
    ----------
    actual   : realized variance series
    forecast : point forecasts
    loss_fn  : 'MSE' or 'QLIKE'

    Returns
    -------
    float : average loss
    """
    if loss_fn == "MSE":
        losses = mse(actual, forecast)
    elif loss_fn == "QLIKE":
        losses = qlike(actual, forecast)
    else:
        raise ValueError(f"Unknown loss: {loss_fn}")
    return float(np.nanmean(losses))


def loss_ratio(
    actual: np.ndarray,
    forecast_model: np.ndarray,
    forecast_benchmark: np.ndarray,
    loss_fn: str = "MSE",
) -> float:
    """
    Compute ratio of model loss to benchmark loss.

    A ratio < 1 means model beats the benchmark.

    Parameters
    ----------
    actual             : realized variance series
    forecast_model     : model forecasts
    forecast_benchmark : benchmark (e.g., HAR) forecasts
    loss_fn            : 'MSE' or 'QLIKE'

    Returns
    -------
    float : model_loss / benchmark_loss
    """
    model_loss = avg_loss(actual, forecast_model, loss_fn)
    bench_loss = avg_loss(actual, forecast_benchmark, loss_fn)
    if bench_loss == 0:
        return np.nan
    return model_loss / bench_loss


def compute_all_losses(
    actual: np.ndarray,
    forecasts: dict[str, np.ndarray],
    benchmark: str = "HAR",
) -> dict[str, dict[str, float]]:
    """
    Compute MSE and QLIKE average losses and ratios relative to a benchmark.

    Parameters
    ----------
    actual    : realized variance
    forecasts : dict mapping model name → forecast array
    benchmark : name of the benchmark model (must be in forecasts)

    Returns
    -------
    dict: model → {'MSE_avg', 'QLIKE_avg', 'MSE_ratio', 'QLIKE_ratio'}
    """
    bench_fc = forecasts[benchmark]
    results = {}
    for name, fc in forecasts.items():
        mse_avg = avg_loss(actual, fc, "MSE")
        qlike_avg = avg_loss(actual, fc, "QLIKE")
        mse_r = loss_ratio(actual, fc, bench_fc, "MSE")
        qlike_r = loss_ratio(actual, fc, bench_fc, "QLIKE")
        results[name] = {
            "MSE_avg": mse_avg,
            "QLIKE_avg": qlike_avg,
            "MSE_ratio": mse_r,
            "QLIKE_ratio": qlike_r,
        }
    return results
