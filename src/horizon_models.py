"""
Multi-horizon direct forecast models (exp_4).

Direct projection of future average realized variance:
    Weekly  (h=5):  Y_t^(5)  = (1/5)  * sum_{j=0}^4  RV_{t+j}
    Monthly (h=22): Y_t^(22) = (1/22) * sum_{j=0}^21 RV_{t+j}

Models estimated by OLS with HAC standard errors (Newey-West).
    NW lags: 10 for weekly, 44 for monthly (from paper).

HARQ-h specifications:
    Weekly  HARQ-h: interacts weekly  quarticity with RV_{t-1|t-5}
    Monthly HARQ-h: interacts monthly quarticity with RV_{t-1|t-22}
"""
from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm


def build_future_targets(
    RV: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """
    Build direct multi-step forecast targets: future average RV.

    Y_t^(h) = (1/h) * sum_{j=0}^{h-1} RV_{t+j}

    Parameters
    ----------
    RV      : daily realized variance series, shape (T,)
    horizon : h = 5 (weekly) or h = 22 (monthly)

    Returns
    -------
    targets : shape (T,), NaN for t where the future window extends beyond sample
    """
    T = len(RV)
    targets = np.full(T, np.nan)
    for t in range(T - horizon + 1):
        targets[t] = np.mean(RV[t: t + horizon])
    return targets


def _hac_ols(
    y: np.ndarray,
    X: np.ndarray,
    nw_lags: int,
) -> Any:
    """
    Estimate OLS with Newey-West HAC standard errors.

    Parameters
    ----------
    y       : dependent variable
    X       : design matrix (without constant)
    nw_lags : Newey-West lag truncation

    Returns
    -------
    statsmodels fit result
    """
    X_const = sm.add_constant(X, has_constant="add")
    model = sm.OLS(y, X_const, missing="drop")
    return model.fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})


def fit_horizon_model(
    model_name: str,
    df: pd.DataFrame,
    horizon: int,
) -> dict[str, Any]:
    """
    Estimate a direct multi-horizon model.

    Parameters
    ----------
    model_name : 'HAR', 'HARQ', 'HARQ_F', 'HARQ_h'
    df         : DataFrame from build_regressors() with column 'target' for Y_t^(h)
    horizon    : 5 or 22

    Returns
    -------
    dict with result, demeaning constants, model_name
    """
    from src.models import (
        _har_design, _harq_design, _harqf_design
    )

    nw_lags = 10 if horizon == 5 else 44
    clean = df.dropna(subset=["target", "RV_lag1", "RV_lag5", "RV_lag22",
                               "RQ_sqrt_lag1", "RQ_sqrt_lag5", "RQ_sqrt_lag22"]).copy()

    y = clean["target"].values

    # Demeaning within estimation window
    mean1 = np.nanmean(clean["RQ_sqrt_lag1"].values)
    mean5 = np.nanmean(clean["RQ_sqrt_lag5"].values)
    mean22 = np.nanmean(clean["RQ_sqrt_lag22"].values)
    rq_dm1 = clean["RQ_sqrt_lag1"].values - mean1
    rq_dm5 = clean["RQ_sqrt_lag5"].values - mean5
    rq_dm22 = clean["RQ_sqrt_lag22"].values - mean22

    mn = model_name.upper().replace("-", "_")

    if mn == "HAR":
        X = clean[["RV_lag1", "RV_lag5", "RV_lag22"]].values
    elif mn == "HARQ":
        rv1 = clean["RV_lag1"].values
        X = np.column_stack([rv1, rq_dm1 * rv1, clean["RV_lag5"].values, clean["RV_lag22"].values])
    elif mn == "HARQ_F":
        rv1 = clean["RV_lag1"].values
        rv5 = clean["RV_lag5"].values
        rv22 = clean["RV_lag22"].values
        X = np.column_stack([rv1, rq_dm1 * rv1, rv5, rq_dm5 * rv5, rv22, rq_dm22 * rv22])
    elif mn == "HARQ_H":
        # Horizon-specific: interact the "dominant" lag for this horizon
        rv1 = clean["RV_lag1"].values
        rv5 = clean["RV_lag5"].values
        rv22 = clean["RV_lag22"].values
        if horizon == 5:
            X = np.column_stack([rv1, rv5, rq_dm5 * rv5, rv22])
        else:  # horizon == 22
            X = np.column_stack([rv1, rv5, rv22, rq_dm22 * rv22])
    else:
        raise ValueError(f"Unknown horizon model: {model_name}")

    result = _hac_ols(y, X, nw_lags)
    return {
        "result": result,
        "rq_mean1": mean1,
        "rq_mean5": mean5,
        "rq_mean22": mean22,
        "model_name": model_name,
        "horizon": horizon,
    }


def forecast_horizon_step(
    model_name: str,
    fit_dict: dict[str, Any],
    row: pd.Series,
    horizon: int,
) -> float:
    """
    Generate a direct multi-horizon forecast for one observation.

    Parameters
    ----------
    model_name : model identifier
    fit_dict   : output of fit_horizon_model
    row        : pd.Series with lagged regressors for time t
    horizon    : 5 or 22

    Returns
    -------
    float : forecast of Y_t^(h)
    """
    result = fit_dict["result"]
    rq_mean1 = fit_dict["rq_mean1"]
    rq_mean5 = fit_dict["rq_mean5"]
    rq_mean22 = fit_dict["rq_mean22"]

    rq_dm1 = float(row["RQ_sqrt_lag1"]) - rq_mean1
    rq_dm5 = float(row["RQ_sqrt_lag5"]) - rq_mean5
    rq_dm22 = float(row["RQ_sqrt_lag22"]) - rq_mean22

    rv1 = float(row["RV_lag1"])
    rv5 = float(row["RV_lag5"])
    rv22 = float(row["RV_lag22"])

    mn = model_name.upper().replace("-", "_")
    if mn == "HAR":
        X_new = np.array([1.0, rv1, rv5, rv22])
    elif mn == "HARQ":
        X_new = np.array([1.0, rv1, rq_dm1 * rv1, rv5, rv22])
    elif mn == "HARQ_F":
        X_new = np.array([1.0, rv1, rq_dm1 * rv1, rv5, rq_dm5 * rv5, rv22, rq_dm22 * rv22])
    elif mn == "HARQ_H":
        if horizon == 5:
            X_new = np.array([1.0, rv1, rv5, rq_dm5 * rv5, rv22])
        else:
            X_new = np.array([1.0, rv1, rv5, rv22, rq_dm22 * rv22])
    else:
        raise ValueError(f"Unknown model: {model_name}")

    params = np.asarray(result.params)
    if len(params) != len(X_new):
        raise ValueError(f"Dimension mismatch: params={len(params)}, X_new={len(X_new)}")
    return float(np.dot(params, X_new))
