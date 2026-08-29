"""
Persistence and implied lag-weight diagnostics for HAR/HARQ models.

For HAR:
    Persistence = beta_1 + beta_2 + beta_3
    Implied weight on lag k (k=1,...,22):
        w_k = beta_1 * 1(k=1) + beta_2 / 5 * 1(1<=k<=5) + beta_3 / 22 * 1(1<=k<=22)
    Mean lag = sum_{k=1}^{22} k * w_k / sum(w_k)

For HARQ:
    Persistence at average measurement error (where RQ~ = 0) = beta_1 + beta_2 + beta_3
    (same as HAR since the interaction term vanishes at average quarticity)
    However, the effective daily coefficient varies over time:
        beta_1_eff(t) = beta_1 + beta_{1Q} * RQ~_{t-1}
    Average persistence = average over out-of-sample period of sum of effective coefficients.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def har_persistence(coefs: pd.Series) -> float:
    """
    Compute HAR-type persistence: sum of coefficients on RV lags.

    For HAR/HARQ, this is beta_1 + beta_2 + beta_3 at mean quarticity.

    Parameters
    ----------
    coefs : estimated coefficients from statsmodels (Series, const at position 0)

    Returns
    -------
    float : sum of all lag coefficients (excluding constant)
    """
    # Exclude 'const' term
    lag_coefs = coefs.drop("const", errors="ignore")
    return float(lag_coefs.sum())


def implied_har_weights(coefs: pd.Series, model_name: str = "HAR") -> np.ndarray:
    """
    Compute implied daily lag weights w_k for k = 1, ..., 22.

    For HAR:
        lag 1:    w_1 = beta_1 + beta_2/5 + beta_3/22
        lags 2-5: w_k = beta_2/5 + beta_3/22
        lags 6-22: w_k = beta_3/22

    For HARQ (at average quarticity, i.e., RQ~ = 0):
        Same formula as HAR because interaction term vanishes at mean.

    Parameters
    ----------
    coefs      : estimated coefficients Series
    model_name : 'HAR' or 'HARQ' (HARQ treated as HAR at mean RQ~)

    Returns
    -------
    weights : shape (22,), w[k-1] is the weight on lag k
    """
    params = coefs.to_dict()
    b1 = params.get("RV_lag1", params.get("x1", 0.0))
    b2 = params.get("RV_lag5", params.get("x3", 0.0))
    b3 = params.get("RV_lag22", params.get("x4", 0.0))

    weights = np.zeros(22)
    # Lag 1 only
    weights[0] = b1 + b2 / 5.0 + b3 / 22.0
    # Lags 2-5
    weights[1:5] = b2 / 5.0 + b3 / 22.0
    # Lags 6-22
    weights[5:22] = b3 / 22.0
    return weights


def mean_lag(weights: np.ndarray) -> float:
    """
    Compute weighted mean lag.

    Parameters
    ----------
    weights : shape (22,), w[k-1] is the weight on lag k (k=1,...,22)

    Returns
    -------
    float : sum_{k=1}^{22} k * w_k / sum(w_k)
    """
    lags = np.arange(1, 23)
    total = weights.sum()
    if total == 0:
        return np.nan
    return float(np.dot(lags, weights) / total)


def compute_harq_effective_persistence(
    coefs: pd.Series,
    rq_sqrt_dm_series: np.ndarray,
) -> float:
    """
    Compute HARQ time-averaged effective persistence.

    Effective daily coef: beta_1_eff(t) = beta_1 + beta_{1Q} * RQ~_{t-1}
    Average persistence over sample:
        mean_t(beta_1_eff(t)) + beta_2 + beta_3

    Parameters
    ----------
    coefs              : estimated HARQ coefficients
    rq_sqrt_dm_series  : demeaned RQ^{1/2} lag1 over sample, shape (T,)

    Returns
    -------
    float : average effective persistence
    """
    params = coefs.to_dict()
    b1 = params.get("RV_lag1", 0.0)
    # The interaction coef is the second column; statsmodels names it x2 or similar
    # We detect it by looking for the key containing 'interaction' or the second param
    b1q = 0.0
    for key, val in params.items():
        if "interaction" in key.lower() or ("x2" in key and key != "x2_sqrt"):
            b1q = val
            break
        # Fallback: look for the coefficient on the interaction term by position
    b2 = params.get("RV_lag5", 0.0)
    b3 = params.get("RV_lag22", 0.0)

    eff_daily = b1 + b1q * np.nanmean(rq_sqrt_dm_series)
    return float(eff_daily + b2 + b3)


def summarize_diagnostics(
    coef_dict: dict[str, pd.Series],
    rq_sqrt_dm: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Summarize persistence and mean-lag diagnostics across models.

    Parameters
    ----------
    coef_dict   : dict model_name → pd.Series of estimated coefficients
    rq_sqrt_dm  : demeaned RQ^{1/2} series for HARQ effective persistence

    Returns
    -------
    pd.DataFrame with columns: Model, Persistence, MeanLag
    """
    rows = []
    for model_name, coefs in coef_dict.items():
        persistence = har_persistence(coefs)
        if model_name.upper() in ["HAR", "HARQ", "HARQ_F"]:
            weights = implied_har_weights(coefs, model_name)
            ml = mean_lag(weights)
        else:
            weights = np.zeros(22)
            ml = np.nan
        rows.append({
            "Model": model_name,
            "Persistence": persistence,
            "MeanLag": ml,
        })
    return pd.DataFrame(rows).set_index("Model")
