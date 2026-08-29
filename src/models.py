"""
OLS estimation of AR, HAR, ARQ, HARQ, HARQ-F, HAR-J, CHAR, SHAR models.

All models predict RV_t (daily realized variance) from lagged realized measures.
Estimation is by OLS using statsmodels for easy access to robust SEs.

Key model equations:
    AR:     RV_t = b0 + b1*RV_{t-1}
    HAR:    RV_t = b0 + b1*RV_{t-1} + b2*RV_{t-1|t-5} + b3*RV_{t-1|t-22}
    ARQ:    RV_t = b0 + (b1 + b1Q*RQ~_{t-1})*RV_{t-1}
    HARQ:   HAR + (b1 + b1Q*RQ~_{t-1})*RV_{t-1} interaction
    HARQ-F: HAR with all three lags interacted with their quarticity transforms
    HAR-J:  HAR + b_J*J_{t-1}
    CHAR:   HAR using BPV instead of RV
    SHAR:   HAR with daily RV split into RV^+ and RV^-

    RQ~ denotes demeaned RQ^{1/2} (computed within estimation window only).

References:
    Bollerslev, Patton, Quaedvlieg (2016) — all five core models
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _ols_fit(
    y: np.ndarray,
    X: np.ndarray,
    cov_type: str = "HC1",
) -> Any:
    """
    Fit OLS with robust standard errors.

    Parameters
    ----------
    y        : dependent variable, shape (T,)
    X        : design matrix (without constant), shape (T, k)
    cov_type : covariance type for robust SE ('HC1', 'HAC', 'nonrobust')

    Returns
    -------
    statsmodels RegressionResultsWrapper
    """
    X_with_const = sm.add_constant(X, has_constant="add")
    model = sm.OLS(y, X_with_const, missing="drop")
    if cov_type == "nonrobust":
        return model.fit()
    return model.fit(cov_type=cov_type)


def _ols_predict(result: Any, X_new: np.ndarray) -> float:
    """
    Generate a one-step-ahead OLS forecast.

    Parameters
    ----------
    result : fitted OLS result
    X_new  : design matrix for the new observation (without constant), shape (k,)

    Returns
    -------
    float : predicted value
    """
    X_with_const = np.concatenate([[1.0], X_new])
    pred = result.predict(np.atleast_2d(X_with_const))
    return float(pred.item())


# ─────────────────────────────────────────────────────────────────
# Model design matrices
# ─────────────────────────────────────────────────────────────────

def _ar_design(df: pd.DataFrame) -> np.ndarray:
    """AR: [RV_{t-1}]"""
    return df[["RV_lag1"]].values


def _har_design(df: pd.DataFrame) -> np.ndarray:
    """HAR: [RV_{t-1}, RV_{t-1|t-5}, RV_{t-1|t-22}]"""
    return df[["RV_lag1", "RV_lag5", "RV_lag22"]].values


def _arq_design(df: pd.DataFrame, rq_sqrt_dm: np.ndarray) -> np.ndarray:
    """
    ARQ: [RV_{t-1}, RQ~_{t-1} * RV_{t-1}]
    where RQ~ is demeaned RQ^{1/2}.
    """
    rv1 = df["RV_lag1"].values
    interaction = rq_sqrt_dm * rv1
    return np.column_stack([rv1, interaction])


def _harq_design(df: pd.DataFrame, rq_sqrt_dm: np.ndarray) -> np.ndarray:
    """
    HARQ: [RV_{t-1}, RQ~_{t-1}*RV_{t-1}, RV_{t-1|t-5}, RV_{t-1|t-22}]
    """
    rv1 = df["RV_lag1"].values
    rv5 = df["RV_lag5"].values
    rv22 = df["RV_lag22"].values
    interaction = rq_sqrt_dm * rv1
    return np.column_stack([rv1, interaction, rv5, rv22])


def _harqf_design(
    df: pd.DataFrame,
    rq_sqrt_dm1: np.ndarray,
    rq_sqrt_dm5: np.ndarray,
    rq_sqrt_dm22: np.ndarray,
) -> np.ndarray:
    """
    HARQ-F: all three HAR lags interact with their demeaned quarticity transforms.
    [RV_{t-1}, RQ~1*RV1, RV5, RQ~5*RV5, RV22, RQ~22*RV22]
    """
    rv1 = df["RV_lag1"].values
    rv5 = df["RV_lag5"].values
    rv22 = df["RV_lag22"].values
    int1 = rq_sqrt_dm1 * rv1
    int5 = rq_sqrt_dm5 * rv5
    int22 = rq_sqrt_dm22 * rv22
    return np.column_stack([rv1, int1, rv5, int5, rv22, int22])


def _harj_design(df: pd.DataFrame) -> np.ndarray:
    """HAR-J: [RV_{t-1}, RV5, RV22, J_{t-1}]"""
    return df[["RV_lag1", "RV_lag5", "RV_lag22", "J_lag1"]].values


def _char_design(df: pd.DataFrame) -> np.ndarray:
    """CHAR: [BPV_{t-1}, BPV_{t-1|t-5}, BPV_{t-1|t-22}]"""
    return df[["BPV_lag1", "BPV_lag5", "BPV_lag22"]].values


def _shar_design(df: pd.DataFrame) -> np.ndarray:
    """SHAR: [RV^+_{t-1}, RV^-_{t-1}, RV_{t-1|t-5}, RV_{t-1|t-22}]"""
    return df[["RVp_lag1", "RVn_lag1", "RV_lag5", "RV_lag22"]].values


# ─────────────────────────────────────────────────────────────────
# In-sample estimation (full window)
# ─────────────────────────────────────────────────────────────────

def fit_model(
    model_name: str,
    df: pd.DataFrame,
    cov_type: str = "HC1",
) -> dict[str, Any]:
    """
    Estimate a single model on a sample DataFrame.

    All quarticity demeaning is computed from the supplied df (estimation window).

    Parameters
    ----------
    model_name : str — one of AR, HAR, ARQ, HARQ, HARQ_F, HAR_J, CHAR, SHAR
    df         : DataFrame with columns from build_regressors(), rows = estimation window
    cov_type   : robust SE type

    Returns
    -------
    dict with keys:
        'result'      : statsmodels fit object
        'rq_sqrt_dm1' : demeaned RQ^{1/2} lag1 (needed for out-of-sample)
        'rq_sqrt_dm5' : demeaned RQ^{1/2} lag5
        'rq_sqrt_dm22': demeaned RQ^{1/2} lag22
        'model_name'  : str
    """
    y = df["RV"].values
    mask = np.ones(len(df), dtype=bool)

    # Compute demeaned quarticity transforms from estimation window
    rq_sqrt1 = df["RQ_sqrt_lag1"].values
    rq_sqrt5 = df["RQ_sqrt_lag5"].values
    rq_sqrt22 = df["RQ_sqrt_lag22"].values

    mean1 = np.nanmean(rq_sqrt1)
    mean5 = np.nanmean(rq_sqrt5)
    mean22 = np.nanmean(rq_sqrt22)

    rq_dm1 = rq_sqrt1 - mean1
    rq_dm5 = rq_sqrt5 - mean5
    rq_dm22 = rq_sqrt22 - mean22

    model_name_upper = model_name.upper().replace("-", "_")

    if model_name_upper == "AR":
        X = _ar_design(df)
    elif model_name_upper == "HAR":
        X = _har_design(df)
    elif model_name_upper == "ARQ":
        X = _arq_design(df, rq_dm1)
    elif model_name_upper == "HARQ":
        X = _harq_design(df, rq_dm1)
    elif model_name_upper == "HARQ_F":
        X = _harqf_design(df, rq_dm1, rq_dm5, rq_dm22)
    elif model_name_upper == "HAR_J":
        X = _harj_design(df)
    elif model_name_upper == "CHAR":
        X = _char_design(df)
    elif model_name_upper == "SHAR":
        X = _shar_design(df)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    result = _ols_fit(y, X, cov_type=cov_type)

    return {
        "result": result,
        "rq_sqrt_dm1": rq_dm1,
        "rq_sqrt_dm5": rq_dm5,
        "rq_sqrt_dm22": rq_dm22,
        "rq_mean1": mean1,
        "rq_mean5": mean5,
        "rq_mean22": mean22,
        "model_name": model_name,
    }


def forecast_one_step(
    model_name: str,
    fit_dict: dict[str, Any],
    row: pd.Series,
) -> float:
    """
    Generate a one-step-ahead out-of-sample forecast.

    Uses the demeaning constants from the estimation window (fit_dict['rq_mean*']).

    Parameters
    ----------
    model_name : str
    fit_dict   : output of fit_model()
    row        : pd.Series with columns from build_regressors() for time t

    Returns
    -------
    float : forecast of RV_t
    """
    result = fit_dict["result"]
    rq_mean1 = fit_dict["rq_mean1"]
    rq_mean5 = fit_dict["rq_mean5"]
    rq_mean22 = fit_dict["rq_mean22"]

    # Apply estimation-window demeaning to the out-of-sample observation
    rq_dm1_oos = float(row["RQ_sqrt_lag1"]) - rq_mean1
    rq_dm5_oos = float(row["RQ_sqrt_lag5"]) - rq_mean5
    rq_dm22_oos = float(row["RQ_sqrt_lag22"]) - rq_mean22

    rv1 = float(row["RV_lag1"])
    rv5 = float(row["RV_lag5"])
    rv22 = float(row["RV_lag22"])

    model_name_upper = model_name.upper().replace("-", "_")

    if model_name_upper == "AR":
        X_new = np.array([rv1])
    elif model_name_upper == "HAR":
        X_new = np.array([rv1, rv5, rv22])
    elif model_name_upper == "ARQ":
        X_new = np.array([rv1, rq_dm1_oos * rv1])
    elif model_name_upper == "HARQ":
        X_new = np.array([rv1, rq_dm1_oos * rv1, rv5, rv22])
    elif model_name_upper == "HARQ_F":
        X_new = np.array([rv1, rq_dm1_oos * rv1, rv5, rq_dm5_oos * rv5, rv22, rq_dm22_oos * rv22])
    elif model_name_upper == "HAR_J":
        X_new = np.array([rv1, rv5, rv22, float(row["J_lag1"])])
    elif model_name_upper == "CHAR":
        X_new = np.array([float(row["BPV_lag1"]), float(row["BPV_lag5"]), float(row["BPV_lag22"])])
    elif model_name_upper == "SHAR":
        X_new = np.array([float(row["RVp_lag1"]), float(row["RVn_lag1"]), rv5, rv22])
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return _ols_predict(result, X_new)
