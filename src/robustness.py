"""
Robustness analysis modules (exp_5).

Implements alternative realized-variance estimators and alternative
quarticity proxies for robustness checks on HARQ vs HAR.

Alternative RV estimators:
    SS-RV  : Subsampled Realized Variance (Zhang et al. 2005)
    TS-RV  : Two-Scale Realized Variance (Zhang et al. 2005)
    BPV    : Bipower Variation (Barndorff-Nielsen & Shephard 2004)

Alternative quarticity transformations:
    RQ^{1}   : standard (no transform on sqrt)
    RQ^{1/2} : square root (baseline in paper)
    log(RQ)  : log transform
    RQ^{-1/2}: inverse square root
    RQ^{-1}  : inverse quarticity

Notes:
    Realized Kernel (RK) and Pre-Averaged RV (PA-RV) require careful
    bandwidth tuning; simplified versions are included here. The paper
    verifies results are qualitatively robust; exact replication of
    these estimators requires specification of bandwidth/kernel choices.
"""
from __future__ import annotations

import numpy as np


MU1 = np.sqrt(2.0 / np.pi)


# ─────────────────────────────────────────────────────────────────
# Alternative RV estimators
# ─────────────────────────────────────────────────────────────────

def subsampled_rv(returns: np.ndarray, n_subsamples: int = 5) -> np.ndarray:
    """
    Subsampled Realized Variance (SS-RV).

    SS-RV_t = (1/K) * sum_{k=0}^{K-1} RV_t^{(k)}

    where RV_t^{(k)} is RV computed from every K-th return starting at k.

    Parameters
    ----------
    returns     : shape (n_days, M)
    n_subsamples: number of subsampling grids K

    Returns
    -------
    SS_RV : shape (n_days,)
    """
    M = returns.shape[1]
    total = np.zeros(returns.shape[0])
    count = 0
    for k in range(n_subsamples):
        subsamp = returns[:, k::n_subsamples]
        total += np.sum(subsamp ** 2, axis=1)
        count += subsamp.shape[1]
    return total / (count / M)  # rescale to original frequency scale


def two_scale_rv(returns: np.ndarray, n_subsamples: int = 5) -> np.ndarray:
    """
    Two-Scale Realized Variance (TS-RV).

    TS-RV = SS-RV - (n_slow / n_fast) * all-return RV
    Approximates IV by correcting for microstructure noise bias.

    Parameters
    ----------
    returns     : shape (n_days, M)
    n_subsamples: K, number of subsampling grids

    Returns
    -------
    TS_RV : shape (n_days,)
    """
    M = returns.shape[1]
    n_slow = M // n_subsamples

    # Full-frequency (all returns) RV — the noise proxy
    rv_all = np.sum(returns ** 2, axis=1)

    # Subsampled RV (slow scale)
    ss = subsampled_rv(returns, n_subsamples)

    # Bias correction: TS-RV = SS-RV - (n_slow/M) * RV_all
    ts_rv = ss - (n_slow / M) * rv_all
    # TS-RV can occasionally be negative due to estimation error; clip at 0
    return np.maximum(ts_rv, 0.0)


def realized_kernel(returns: np.ndarray, bandwidth: int | None = None) -> np.ndarray:
    """
    Simplified Realized Kernel (Bartlett kernel).

    RK_t = sum_{h=-H}^{H} k(h/H) * gamma_h

    where k(x) = 1 - |x| (Bartlett), H = bandwidth, gamma_h = autocovariance at lag h.

    Parameters
    ----------
    returns   : shape (n_days, M)
    bandwidth : H; if None, uses H = floor(M^{1/3})

    Returns
    -------
    RK : shape (n_days,)
    """
    n_days, M = returns.shape
    if bandwidth is None:
        bandwidth = max(int(M ** (1.0 / 3.0)), 1)

    H = bandwidth
    rk = np.empty(n_days)

    for t in range(n_days):
        r = returns[t]
        # gamma_0
        gamma0 = np.sum(r ** 2)
        total = gamma0
        for h in range(1, H + 1):
            k_h = 1.0 - h / (H + 1.0)  # Bartlett kernel
            gamma_h = np.sum(r[h:] * r[:-h])
            total += 2.0 * k_h * gamma_h
        rk[t] = max(total, 0.0)

    return rk


# ─────────────────────────────────────────────────────────────────
# Alternative quarticity estimators
# ─────────────────────────────────────────────────────────────────

def realized_quarticity(returns: np.ndarray, M: int) -> np.ndarray:
    """Standard RQ = (M/3) * sum r_i^4."""
    return (M / 3.0) * np.sum(returns ** 4, axis=1)


def tripower_quarticity(returns: np.ndarray, M: int) -> np.ndarray:
    """
    Tripower Quarticity (TPQ).

    TPQ_t = M * mu_{4/3}^{-3} * sum_{i=3}^M |r_i|^{4/3} |r_{i-1}|^{4/3} |r_{i-2}|^{4/3}

    where mu_p = 2^{p/2} * Gamma((p+1)/2) / Gamma(1/2).
    (Barndorff-Nielsen & Shephard 2004)
    """
    from scipy.special import gamma as gamma_fn
    p = 4.0 / 3.0
    mu_p = 2.0 ** (p / 2.0) * gamma_fn((p + 1.0) / 2.0) / gamma_fn(0.5)
    abs_r = np.abs(returns)
    tpq = M * (1.0 / mu_p ** 3) * np.sum(
        abs_r[:, 2:] ** p * abs_r[:, 1:-1] ** p * abs_r[:, :-2] ** p,
        axis=1,
    )
    return np.maximum(tpq, 0.0)


def median_quarticity(returns: np.ndarray, M: int) -> np.ndarray:
    """
    Median Realized Quarticity (MedRQ).

    Uses the median of local absolute-return estimates to achieve jump robustness.
    MedRQ_t = (pi * M / (6 * (2 - sqrt(3)))) * sum_{i=2}^{M-1} median(|r_i|,|r_{i-1}|,|r_{i+1}|)^4
    """
    n_days = returns.shape[0]
    scaling = np.pi * M / (6.0 * (2.0 - np.sqrt(3.0)))
    abs_r = np.abs(returns)
    med_rq = np.empty(n_days)
    for t in range(n_days):
        local_med = np.median(
            np.column_stack([abs_r[t, :-2], abs_r[t, 1:-1], abs_r[t, 2:]]),
            axis=1,
        )
        med_rq[t] = scaling * np.sum(local_med ** 4)
    return np.maximum(med_rq, 0.0)


# ─────────────────────────────────────────────────────────────────
# Alternative quarticity transformations
# ─────────────────────────────────────────────────────────────────

def transform_quarticity(
    RQ: np.ndarray,
    transform: str,
) -> np.ndarray:
    """
    Apply a monotone transformation to the realized quarticity series.

    Parameters
    ----------
    RQ        : raw realized quarticity, shape (T,)
    transform : one of 'rq', 'sqrt', 'log', 'inv_sqrt', 'inv'

    Returns
    -------
    transformed RQ, shape (T,)
    """
    eps = 1e-20
    RQ_pos = np.maximum(RQ, eps)

    if transform == "rq":
        return RQ_pos
    elif transform == "sqrt":
        return np.sqrt(RQ_pos)
    elif transform == "log":
        return np.log(RQ_pos)
    elif transform == "inv_sqrt":
        return 1.0 / np.sqrt(RQ_pos)
    elif transform == "inv":
        return 1.0 / RQ_pos
    else:
        raise ValueError(f"Unknown transform: {transform}. "
                         "Choose from: rq, sqrt, log, inv_sqrt, inv")
