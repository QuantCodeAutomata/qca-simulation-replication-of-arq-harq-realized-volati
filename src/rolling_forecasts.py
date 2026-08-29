"""
Rolling and expanding-window one-step-ahead forecasting engine.

For each forecast origin t in the out-of-sample period:
    Rolling window (RW): estimate using the most recent `window` observations
    Increasing window (IW): estimate using all observations from start through t-1

At each step:
    1. Select estimation window ending at t-1.
    2. Drop rows with NaN regressors.
    3. Fit the model (incl. quarticity demeaning from estimation sample).
    4. Generate forecast for t using lagged regressors at t (no future info).

Returns an array of forecasts and the realized RV series aligned to them.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from src.models import fit_model, forecast_one_step


def rolling_forecast(
    df: pd.DataFrame,
    model_names: list[str],
    window: int = 1000,
    scheme: Literal["rolling", "expanding"] = "rolling",
    cov_type: str = "nonrobust",
) -> dict[str, np.ndarray]:
    """
    Generate out-of-sample forecasts for multiple models.

    Parameters
    ----------
    df          : full-sample DataFrame from build_regressors(), rows = trading days
    model_names : list of model identifiers (e.g., ['AR', 'HAR', 'HARQ'])
    window      : initial estimation window size (days); for 'rolling' = fixed size
    scheme      : 'rolling' for fixed window, 'expanding' for growing window
    cov_type    : covariance type ('nonrobust' for speed, 'HC1' for robust SE)

    Returns
    -------
    dict with keys = model_names, each value a float array of forecasts.
    Also contains 'RV_actual': the realized RV series for the forecast period.
    Positive-forecast failures are recorded via the 'neg_forecast_count' key.
    """
    # Find the first row with complete data (all lags present = row index >= 22)
    first_valid = df[["RV_lag22", "RQ_sqrt_lag22"]].dropna().index[0]
    T = len(df)

    # Out-of-sample period starts at window + first_valid
    oos_start = first_valid + window
    if oos_start >= T:
        raise ValueError(f"Not enough data: T={T}, window={window}, first_valid={first_valid}")

    n_oos = T - oos_start
    forecasts: dict[str, np.ndarray] = {m: np.full(n_oos, np.nan) for m in model_names}
    neg_counts: dict[str, int] = {m: 0 for m in model_names}

    RV_actual = df["RV"].values[oos_start:]

    for i, t in enumerate(range(oos_start, T)):
        # Estimation window
        if scheme == "rolling":
            est_start = t - window
        else:  # expanding
            est_start = first_valid

        est_df = df.iloc[est_start:t].copy()

        # Drop rows that have NaN in key regressors
        required_cols = ["RV", "RV_lag1", "RV_lag5", "RV_lag22",
                         "RQ_sqrt_lag1", "RQ_sqrt_lag5", "RQ_sqrt_lag22"]
        available_cols = [c for c in required_cols if c in est_df.columns]
        est_df = est_df.dropna(subset=available_cols)

        if len(est_df) < 30:
            # Not enough data to estimate
            continue

        forecast_row = df.iloc[t]

        for model_name in model_names:
            try:
                fit = fit_model(model_name, est_df, cov_type=cov_type)
                fcast = forecast_one_step(model_name, fit, forecast_row)
            except Exception:
                fcast = np.nan

            if np.isfinite(fcast) and fcast <= 0:
                neg_counts[model_name] += 1
                # Document the event; do not silently clip
                # Set to NaN to avoid corrupting loss statistics
                fcast = np.nan

            forecasts[model_name][i] = fcast

    result = {m: forecasts[m] for m in model_names}
    result["RV_actual"] = RV_actual
    result["neg_forecast_count"] = neg_counts
    return result


def insample_fit(
    df: pd.DataFrame,
    model_names: list[str],
    cov_type: str = "HC1",
) -> dict[str, dict]:
    """
    Estimate each model on the full sample and return in-sample fitted values.

    Parameters
    ----------
    df          : full-sample DataFrame (with NaN rows dropped externally or internally)
    model_names : list of model names
    cov_type    : robust SE type

    Returns
    -------
    dict keyed by model name, each value is a dict with:
        'fitted'     : np.ndarray of in-sample fitted values
        'residuals'  : np.ndarray
        'coefs'      : pd.Series of estimated coefficients
        'tvalues'    : pd.Series of t-statistics
        'rsquared'   : float
        'fit_dict'   : raw fit_model output
    """
    required_cols = ["RV", "RV_lag1", "RV_lag5", "RV_lag22",
                     "RQ_sqrt_lag1", "RQ_sqrt_lag5", "RQ_sqrt_lag22"]
    available_cols = [c for c in required_cols if c in df.columns]
    clean_df = df.dropna(subset=available_cols).copy()

    results = {}
    for model_name in model_names:
        fit = fit_model(model_name, clean_df, cov_type=cov_type)
        res = fit["result"]
        results[model_name] = {
            "fitted": res.fittedvalues,
            "residuals": res.resid,
            "coefs": res.params,
            "tvalues": res.tvalues,
            "rsquared": res.rsquared,
            "fit_dict": fit,
        }
    return results
