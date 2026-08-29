"""
Modified White Reality Check (RC) for forecast comparison.

Tests the null hypothesis that no competing model beats HARQ in expected loss:
    H_0: min_k E[d_t^k] <= 0
    H_A: min_k E[d_t^k] > 0

where d_t^k = L_t^k - L_t^HARQ (loss differential favoring HARQ when positive).

The test statistic is T_n = min_k T * mean_t(d_t^k) / sigma_k (scaled version),
or simply T_n = min_k mean_t(d_t^k).

P-value is computed via stationary bootstrap with block length b=5.

Implementation notes:
    - Uses White (2000) RC approach with the "Reality Check" recentering
    - Stationary bootstrap: each block has geometric length with mean b
    - Bootstrap null: H_0 is the least favorable null (d~_t^k = d_t^k - mean_t(d_t^k))
    - P-value = fraction of bootstrap statistics > observed statistic

References:
    White (2000) "A Reality Check for Data Snooping", Econometrica.
    Politis & Romano (1994) — stationary bootstrap.
"""
from __future__ import annotations

import numpy as np


def stationary_bootstrap_indices(
    T: int,
    n_bootstrap: int,
    block_length: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate stationary bootstrap resample indices.

    Each bootstrap sample has the same length as the original series.
    Block lengths are geometrically distributed with mean = block_length.

    Parameters
    ----------
    T            : length of original series
    n_bootstrap  : number of bootstrap resamples
    block_length : average block length (float > 0)
    rng          : numpy random generator

    Returns
    -------
    indices : shape (n_bootstrap, T), integer indices into [0, T-1]
    """
    p = 1.0 / block_length  # P(new block starts at each step)
    indices = np.empty((n_bootstrap, T), dtype=np.int64)

    for b in range(n_bootstrap):
        idx = rng.integers(0, T)
        for t in range(T):
            indices[b, t] = idx
            # With probability p, start a new block
            if rng.random() < p:
                idx = rng.integers(0, T)
            else:
                idx = (idx + 1) % T

    return indices


def reality_check(
    loss_differentials: np.ndarray,
    n_bootstrap: int = 999,
    block_length: float = 5.0,
    seed: int = 0,
) -> dict[str, float | np.ndarray]:
    """
    White's Reality Check test for the null that no model beats HARQ.

    Parameters
    ----------
    loss_differentials : shape (T, K), where column k is d_t^k = L_t^k - L_t^HARQ
                         Positive values favor HARQ.
    n_bootstrap        : number of bootstrap resamples
    block_length       : average stationary bootstrap block length
    seed               : random seed for reproducibility

    Returns
    -------
    dict with keys:
        'stat'     : float, observed statistic = min_k mean(d_t^k)
        'p_value'  : float, bootstrap p-value
        'boot_dist': np.ndarray of shape (n_bootstrap,), bootstrap statistic distribution
        'mean_diffs': mean differential per competitor, shape (K,)
    """
    T, K = loss_differentials.shape
    assert T > 0 and K > 0, "loss_differentials must be non-empty"

    # Observed statistic: min across competitors of the mean differential
    mean_diffs = np.nanmean(loss_differentials, axis=0)
    stat_obs = float(np.min(mean_diffs))

    # Recentering: subtract the observed mean from each series (null-centering)
    # d~_t^k = d_t^k - mean(d_t^k)   [so bootstrap mean ≈ 0 under null]
    recentered = loss_differentials - mean_diffs[np.newaxis, :]

    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(T, n_bootstrap, block_length, rng)

    boot_stats = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        boot_sample = recentered[idx[b], :]
        boot_mean = np.nanmean(boot_sample, axis=0)
        boot_stats[b] = float(np.min(boot_mean))

    # P-value: fraction of bootstrap statistics that exceed the observed statistic
    p_value = float(np.mean(boot_stats >= stat_obs))

    return {
        "stat": stat_obs,
        "p_value": p_value,
        "boot_dist": boot_stats,
        "mean_diffs": mean_diffs,
    }


def stratified_loss_ratios(
    actual: np.ndarray,
    forecast_harq: np.ndarray,
    forecast_har: np.ndarray,
    rq_lag1: np.ndarray,
    top_pct: float = 0.05,
    loss_fn: str = "MSE",
) -> dict[str, float]:
    """
    Compute HARQ/HAR loss ratios for high-RQ vs low-RQ subsets.

    The high-RQ subset is defined as days where lagged RQ exceeds the
    (1 - top_pct) quantile of the empirical distribution.

    Parameters
    ----------
    actual          : realized variance, shape (T,)
    forecast_harq   : HARQ forecasts, shape (T,)
    forecast_har    : HAR forecasts, shape (T,)
    rq_lag1         : lagged realized quarticity, shape (T,)
    top_pct         : top fraction to classify as "high RQ" (default 5%)
    loss_fn         : 'MSE' or 'QLIKE'

    Returns
    -------
    dict with keys: 'ratio_high_rq', 'ratio_low_rq', 'threshold_rq'
    """
    from src.metrics import avg_loss

    threshold = np.nanquantile(rq_lag1, 1.0 - top_pct)
    high_mask = rq_lag1 >= threshold
    low_mask = ~high_mask & np.isfinite(rq_lag1)

    def _ratio(mask: np.ndarray) -> float:
        a = actual[mask]
        harq_fc = forecast_harq[mask]
        har_fc = forecast_har[mask]
        harq_loss = avg_loss(a, harq_fc, loss_fn)
        har_loss = avg_loss(a, har_fc, loss_fn)
        if har_loss == 0 or not np.isfinite(har_loss):
            return np.nan
        return harq_loss / har_loss

    return {
        "ratio_high_rq": _ratio(high_mask),
        "ratio_low_rq": _ratio(low_mask),
        "threshold_rq": float(threshold),
        "n_high_rq": int(high_mask.sum()),
        "n_low_rq": int(low_mask.sum()),
    }
