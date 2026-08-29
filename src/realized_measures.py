"""
Realized-measure construction from intraday returns.

Implements:
    RV  - Realized Variance
    RQ  - Realized Quarticity (= (M/3) * sum r_i^4)
    BPV - Bipower Variation
    J   - Jump proxy (max(RV - BPV, 0))
    RVp - Positive semivariance
    RVn - Negative semivariance

For use in both simulation-based (exp_1) and empirical (exp_2-5) settings.

References:
    Barndorff-Nielsen & Shephard (2002) — BPV
    Andersen et al. (2012) — RQ definition
    Bollerslev, Patton, Quaedvlieg (2016) — paper notation
"""
from __future__ import annotations

import numpy as np
from numba import njit


MU1 = np.sqrt(2.0 / np.pi)  # E[|N(0,1)|] used in BPV normalization


@njit(cache=True)
def _sample_at_frequency(
    fine_returns: np.ndarray,
    n_intervals: int,
    M: int,
) -> np.ndarray:
    """
    Aggregate fine-grid returns to frequency M by summing within blocks.

    Parameters
    ----------
    fine_returns : 1-D array of length n_intervals (fine-grid returns for one day)
    n_intervals  : total fine-grid intervals per day
    M            : target sampling frequency (number of coarse intervals)

    Returns
    -------
    coarse_returns : 1-D array of length M
    """
    block = n_intervals // M
    coarse = np.empty(M)
    for j in range(M):
        s = 0.0
        for k in range(block):
            s += fine_returns[j * block + k]
        coarse[j] = s
    return coarse


def sample_returns_at_frequency(
    all_returns: np.ndarray,
    M: int,
    n_intervals: int = 23400,
) -> np.ndarray:
    """
    Sample a (n_days, n_intervals) fine-grid return array at frequency M.

    Parameters
    ----------
    all_returns  : shape (n_days, n_intervals)
    M            : target frequency (must divide n_intervals evenly)
    n_intervals  : fine-grid intervals per day

    Returns
    -------
    coarse_returns : shape (n_days, M)
    """
    assert n_intervals % M == 0, f"n_intervals ({n_intervals}) must be divisible by M ({M})"
    n_days = all_returns.shape[0]
    coarse = np.empty((n_days, M))
    for t in range(n_days):
        coarse[t] = _sample_at_frequency(all_returns[t], n_intervals, M)
    return coarse


def realized_variance(returns: np.ndarray) -> np.ndarray:
    """
    Compute Realized Variance: RV_t = sum_{i=1}^M r_{t,i}^2.

    Parameters
    ----------
    returns : shape (n_days, M)

    Returns
    -------
    RV : shape (n_days,)
    """
    return np.sum(returns ** 2, axis=1)


def realized_quarticity(returns: np.ndarray, M: int) -> np.ndarray:
    """
    Compute Realized Quarticity: RQ_t = (M/3) * sum_{i=1}^M r_{t,i}^4.

    Parameters
    ----------
    returns : shape (n_days, M)
    M       : sampling frequency

    Returns
    -------
    RQ : shape (n_days,)
    """
    return (M / 3.0) * np.sum(returns ** 4, axis=1)


def bipower_variation(returns: np.ndarray) -> np.ndarray:
    """
    Compute Bipower Variation:
    BPV_t = mu_1^{-2} * sum_{i=2}^M |r_{t,i-1}| * |r_{t,i}|

    where mu_1 = sqrt(2/pi) = E[|N(0,1)|].

    Parameters
    ----------
    returns : shape (n_days, M)

    Returns
    -------
    BPV : shape (n_days,)
    """
    abs_r = np.abs(returns)
    bpv = (1.0 / MU1 ** 2) * np.sum(abs_r[:, :-1] * abs_r[:, 1:], axis=1)
    return bpv


def jump_component(RV: np.ndarray, BPV: np.ndarray) -> np.ndarray:
    """
    Compute Jump proxy: J_t = max(RV_t - BPV_t, 0).

    Parameters
    ----------
    RV  : shape (n_days,)
    BPV : shape (n_days,)

    Returns
    -------
    J : shape (n_days,)
    """
    return np.maximum(RV - BPV, 0.0)


def signed_semivariance(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute positive and negative semivariance.

    RV^+_t = sum_{i} r_{t,i}^2 * 1(r_{t,i} > 0)
    RV^-_t = sum_{i} r_{t,i}^2 * 1(r_{t,i} < 0)

    Parameters
    ----------
    returns : shape (n_days, M)

    Returns
    -------
    RVp : shape (n_days,)
    RVn : shape (n_days,)
    """
    pos = returns.copy()
    pos[pos <= 0] = 0.0
    neg = returns.copy()
    neg[neg >= 0] = 0.0

    RVp = np.sum(pos ** 2, axis=1)
    RVn = np.sum(neg ** 2, axis=1)
    return RVp, RVn


def compute_all_measures(
    coarse_returns: np.ndarray,
    M: int,
) -> dict[str, np.ndarray]:
    """
    Compute all realized measures for a given set of coarse-sampled returns.

    Parameters
    ----------
    coarse_returns : shape (n_days, M)
    M              : sampling frequency

    Returns
    -------
    dict with keys: 'RV', 'RQ', 'BPV', 'J', 'RVp', 'RVn'
    """
    RV = realized_variance(coarse_returns)
    RQ = realized_quarticity(coarse_returns, M)
    BPV = bipower_variation(coarse_returns)
    J = jump_component(RV, BPV)
    RVp, RVn = signed_semivariance(coarse_returns)

    # Positivity sanity check
    assert np.all(RV >= 0), "Negative RV detected — check simulation."
    assert np.all(RQ >= 0), "Negative RQ detected — check simulation."

    return {"RV": RV, "RQ": RQ, "BPV": BPV, "J": J, "RVp": RVp, "RVn": RVn}
