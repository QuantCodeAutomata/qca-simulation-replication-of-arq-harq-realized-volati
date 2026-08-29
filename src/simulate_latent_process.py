"""
Simulate the latent two-factor stochastic volatility process (Appendix A).

Model specification (BPQ 2016, Appendix A):
    log-variance:  h_t(tau) = beta_0 + x1_t(tau) + x2_t(tau)
    spot variance: V_t(tau) = exp(h_t(tau))

    Persistent factor x1 (slow OU, daily AR phi_1 = exp(alpha_1) ≈ 0.9986):
        dx1 = alpha_1 * x1 * dt + beta_1 * dB1
        alpha_1 = -0.00137  (per day)
        unconditional: x1 ~ N(0, beta_1^2 / (2|alpha_1|))

    Transient factor x2 (fast OU, daily AR phi_2 = exp(alpha_2) ≈ 0.25):
        dx2 = alpha_2 * x2 * dt + beta_2 * dB2
        alpha_2 = -1.386   (per day)
        initialized at 0

    Return process (with leverage and diurnal component):
        r(tau) = sqrt(V * d(tau) * dt) * (rho1*Z1 + rho2*Z2 + sqrt_rho*Z3)
                 + nu(tau)   [microstructure noise]
        nu ~ N(0, xi^2 * V * d(tau) * dt)

    Diurnal component:
        d(tau) = C + A*exp(-a*tau) + B*exp(-b*(1-tau)), tau in [0,1]

References:
    Bollerslev, Patton, Quaedvlieg (2016), "Exploiting the Errors: A Simple Approach
    for Improved Volatility Forecasting", Journal of Econometrics.
    Appendix A two-factor SV simulation.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from src.config import (
    ALPHA_1, ALPHA_2, BETA_0, BETA_1, BETA_2,
    DIURNAL, RHO_1, RHO_2, XI,
)


def build_diurnal_pattern(n_intervals: int) -> np.ndarray:
    """
    Build the intraday diurnal variance pattern for n_intervals per day.

    d(tau) = C + A * exp(-a * tau) + B * exp(-b * (1 - tau))
    Values are normalized so their average equals 1.

    Parameters
    ----------
    n_intervals : int
        Number of intraday intervals (e.g., 23400).

    Returns
    -------
    np.ndarray of shape (n_intervals,)
        Diurnal scaling factors, average = 1.
    """
    A = DIURNAL["A"]
    B = DIURNAL["B"]
    C = DIURNAL["C"]
    a = DIURNAL["a"]
    b = DIURNAL["b"]

    tau = (np.arange(n_intervals) + 0.5) / n_intervals
    d = C + A * np.exp(-a * tau) + B * np.exp(-b * (1.0 - tau))
    # Normalize so average equals 1 (ensures daily IV is interpretable)
    d = d / d.mean()
    return d


@njit(parallel=False, cache=True)
def _simulate_one_replication(
    n_days: int,
    n_intervals: int,
    diurnal: np.ndarray,
    beta_0: float,
    alpha1: float,
    beta_1: float,
    alpha2: float,
    beta_2: float,
    rho1: float,
    rho2: float,
    xi: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate one Monte Carlo replication of the two-factor SV process.

    Uses Euler-Maruyama discretization at n_intervals steps per day.

    Persistent factor x1: dx1 = alpha1 * x1 * dt + beta_1 * dB1
        alpha1 = -0.00137 → daily AR ≈ 0.9986, highly persistent.
        Initialized from unconditional N(0, beta_1^2/(2|alpha1|)).

    Transient factor x2: dx2 = alpha2 * x2 * dt + beta_2 * dB2
        alpha2 = -1.386 → daily AR ≈ 0.25, fast mean-reverting.
        Initialized at 0.

    Parameters
    ----------
    n_days, n_intervals : int
        Simulation dimensions.
    diurnal : 1-D array of length n_intervals
        Pre-computed diurnal scaling (average = 1).
    beta_0, alpha1, beta_1, alpha2, beta_2, rho1, rho2, xi : float
        Model parameters; see config.py.
    seed : int
        Random seed for this replication.

    Returns
    -------
    (x1_daily, x2_daily, all_returns)
        x1_daily, x2_daily: end-of-day factor values, shape (n_days,).
        all_returns: fine-grid intraday returns, shape (n_days, n_intervals).
    """
    np.random.seed(seed)
    dt = 1.0 / n_intervals  # time step (fraction of a trading day)

    # Leverage / correlation: dW = rho1*dB1 + rho2*dB2 + sqrt_rho*dZ
    sqrt_rho = np.sqrt(max(1.0 - rho1 ** 2 - rho2 ** 2, 1e-12))

    # x1 initialized from unconditional distribution N(0, sigma_x1^2)
    # var(x1) = beta_1^2 / (2|alpha1|)  [OU unconditional variance]
    uncond_var_x1 = beta_1 ** 2 / (2.0 * abs(alpha1))
    x1 = np.random.normal(0.0, np.sqrt(uncond_var_x1))
    x2 = 0.0  # transient factor: initialized at 0 per paper

    x1_daily = np.empty(n_days)
    x2_daily = np.empty(n_days)
    all_returns = np.empty((n_days, n_intervals))

    for t in range(n_days):
        for i in range(n_intervals):
            h = beta_0 + x1 + x2
            V = np.exp(h)
            d_i = diurnal[i]

            # Standard normals for Brownian increments
            Z1 = np.random.standard_normal()  # drives persistent factor x1
            Z2 = np.random.standard_normal()  # drives transient factor x2
            Z3 = np.random.standard_normal()  # idiosyncratic return noise

            sqrt_dt = np.sqrt(dt)

            # Correlated return innovation: leverage with both factors
            dW = (rho1 * Z1 + rho2 * Z2 + sqrt_rho * Z3) * sqrt_dt

            # Intraday log-return: r = sqrt(V * d_i) * dW + nu
            sigma_i = np.sqrt(max(V * d_i, 1e-20))
            r_signal = sigma_i * dW

            # Microstructure noise: nu ~ N(0, xi^2 * V * d_i * dt)
            noise_std = xi * np.sqrt(V * d_i * dt)
            nu = noise_std * np.random.standard_normal()

            all_returns[t, i] = r_signal + nu

            # Euler-Maruyama update of latent factors
            # Persistent OU:  dx1 = alpha1 * x1 * dt + beta_1 * dB1
            x1 = x1 + alpha1 * x1 * dt + beta_1 * Z1 * sqrt_dt
            # Transient OU:   dx2 = alpha2 * x2 * dt + beta_2 * dB2
            x2 = x2 + alpha2 * x2 * dt + beta_2 * Z2 * sqrt_dt

        x1_daily[t] = x1
        x2_daily[t] = x2

    return x1_daily, x2_daily, all_returns


def simulate_replication(
    n_days: int = 2000,
    n_intervals: int = 23400,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """
    Run a single Monte Carlo replication of the two-factor SV model.

    Parameters
    ----------
    n_days : int
        Number of trading days to simulate.
    n_intervals : int
        Number of Euler intervals per day (23400 = 1-second for a 6.5h session).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict with keys:
        'x1_daily'   : persistent factor, shape (n_days,)
        'x2_daily'   : transient factor, shape (n_days,)
        'all_returns': fine-grid returns, shape (n_days, n_intervals)
        'diurnal'    : diurnal pattern, shape (n_intervals,)
    """
    diurnal = build_diurnal_pattern(n_intervals)
    x1, x2, returns = _simulate_one_replication(
        n_days=n_days,
        n_intervals=n_intervals,
        diurnal=diurnal,
        beta_0=BETA_0,
        alpha1=ALPHA_1,
        beta_1=BETA_1,
        alpha2=ALPHA_2,
        beta_2=BETA_2,
        rho1=RHO_1,
        rho2=RHO_2,
        xi=XI,
        seed=seed,
    )
    return {"x1_daily": x1, "x2_daily": x2, "all_returns": returns, "diurnal": diurnal}
