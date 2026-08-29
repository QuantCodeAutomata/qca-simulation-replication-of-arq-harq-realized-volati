"""
Feature engineering: lag construction and quarticity interaction transforms.

Builds the regressors used in AR, HAR, ARQ, HARQ, HARQ-F models:
    RV_{t-1}        : daily lag
    RV_{t-1|t-5}    : weekly average of past 5 days
    RV_{t-1|t-22}   : monthly average of past 22 days
    RQ_{t-1}^{1/2}  : sqrt of lagged quarticity
    analogous weekly/monthly quarticity averages

Demeaning of RQ^{1/2} is performed within each estimation window only,
as required by the model specification (so beta_1 is the average slope).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def lag_averages(series: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute daily, weekly, and monthly lag averages for a daily series.

    Parameters
    ----------
    series : 1-D array of length T

    Returns
    -------
    (lag1, lag5, lag22) : each shape (T,), NaN-padded for insufficient history
        lag1  = series[t-1]
        lag5  = mean(series[t-5], ..., series[t-1])
        lag22 = mean(series[t-22], ..., series[t-1])
    """
    T = len(series)
    lag1 = np.full(T, np.nan)
    lag5 = np.full(T, np.nan)
    lag22 = np.full(T, np.nan)

    for t in range(T):
        if t >= 1:
            lag1[t] = series[t - 1]
        if t >= 5:
            lag5[t] = np.mean(series[t - 5: t])
        if t >= 22:
            lag22[t] = np.mean(series[t - 22: t])

    return lag1, lag5, lag22


def build_regressors(
    RV: np.ndarray,
    RQ: np.ndarray,
    BPV: np.ndarray | None = None,
    J: np.ndarray | None = None,
    RVp: np.ndarray | None = None,
    RVn: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Build a DataFrame of all lagged regressors from daily realized-measure series.

    Parameters
    ----------
    RV  : shape (T,), realized variance
    RQ  : shape (T,), realized quarticity
    BPV : shape (T,), bipower variation (optional, for CHAR/HAR-J)
    J   : shape (T,), jump component (optional, for HAR-J)
    RVp : shape (T,), positive semivariance (optional, for SHAR)
    RVn : shape (T,), negative semivariance (optional, for SHAR)

    Returns
    -------
    pd.DataFrame with columns:
        RV, RV_lag1, RV_lag5, RV_lag22,
        RQ, RQ_lag1, RQ_lag5, RQ_lag22,
        BPV, BPV_lag1, BPV_lag5, BPV_lag22  (if BPV supplied),
        J_lag1 (if J supplied),
        RVp_lag1, RVn_lag1 (if RVp/RVn supplied).
    """
    T = len(RV)
    rv1, rv5, rv22 = lag_averages(RV)
    rq1, rq5, rq22 = lag_averages(RQ)

    data: dict[str, np.ndarray] = {
        "RV": RV,
        "RV_lag1": rv1,
        "RV_lag5": rv5,
        "RV_lag22": rv22,
        "RQ": RQ,
        "RQ_lag1": rq1,
        "RQ_lag5": rq5,
        "RQ_lag22": rq22,
        "RQ_sqrt_lag1": np.sqrt(np.maximum(rq1, 0.0)),
        "RQ_sqrt_lag5": np.sqrt(np.maximum(rq5, 0.0)),
        "RQ_sqrt_lag22": np.sqrt(np.maximum(rq22, 0.0)),
    }

    if BPV is not None:
        bpv1, bpv5, bpv22 = lag_averages(BPV)
        data["BPV"] = BPV
        data["BPV_lag1"] = bpv1
        data["BPV_lag5"] = bpv5
        data["BPV_lag22"] = bpv22

    if J is not None:
        j1, _, _ = lag_averages(J)
        data["J_lag1"] = j1

    if RVp is not None:
        rvp1, _, _ = lag_averages(RVp)
        data["RVp_lag1"] = rvp1

    if RVn is not None:
        rvn1, _, _ = lag_averages(RVn)
        data["RVn_lag1"] = rvn1

    return pd.DataFrame(data)


def demean_quarticity(
    rq_sqrt: np.ndarray,
    estimation_mask: np.ndarray,
) -> np.ndarray:
    """
    Demean RQ^{1/2} using the mean within the estimation window only.

    The mean is computed from estimation_mask == True observations and
    subtracted from all observations. This ensures the interacted coefficient
    beta_{1Q} represents deviations from the average measurement-error level.

    Parameters
    ----------
    rq_sqrt         : full-sample RQ^{1/2} series, shape (T,)
    estimation_mask : boolean mask of shape (T,), True = in estimation window

    Returns
    -------
    demeaned_rq_sqrt : shape (T,), demeaned using estimation-window mean
    """
    window_mean = np.nanmean(rq_sqrt[estimation_mask])
    return rq_sqrt - window_mean
