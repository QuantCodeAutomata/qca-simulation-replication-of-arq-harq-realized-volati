"""
Configuration and parameters for ARQ/HARQ simulation replication.

Parameters from Appendix A of the paper:
    "Realized Volatility Forecasting with Time-Varying Measurement Error"
    Bollerslev, Patton, Quaedvlieg (2016), Journal of Econometrics.

OCR-ambiguous parameters are flagged with a VERIFIED or ASSUMED note.

Two-factor stochastic volatility model (Appendix A):
    log-variance:  h_t = beta_0 + x1_t + x2_t
    spot variance: V_t = exp(h_t)

    Persistent factor x1 (slow OU):
        dx1 = alpha_1 * x1 * dt + beta_1 * dB1
        alpha_1 = -0.00137 → daily AR phi_1 = exp(-0.00137) ≈ 0.9986 (highly persistent)
        unconditional var(x1) = beta_1^2 / (2|alpha_1|) ≈ 0.584

    Transient factor x2 (fast OU):
        dx2 = alpha_2 * x2 * dt + beta_2 * dB2
        alpha_2 = -1.386 → daily AR phi_2 = exp(-1.386) ≈ 0.25 (fast mean-reverting)
        unconditional var(x2) = beta_2^2 / (2|alpha_2|) ≈ 0.812; initialized at 0.

    Return process:
        r(tau) = sqrt(V * d(tau) * dt) * (rho1*dB1 + rho2*dB2 + sqrt_rho*dZ) + nu

    Diurnal component:
        d(tau) = C + A*exp(-a*tau) + B*exp(-b*(1-tau)), tau in [0,1]

    Microstructure noise:
        nu ~ N(0, xi^2 * V * d(tau) * dt)
"""

# -------------------------------------------------------------------
# Simulation design
# -------------------------------------------------------------------
SIMULATION = {
    "n_days": 2000,           # trading days per replication
    "n_intraday": 23400,      # Euler discretization intervals per day (paper uses 23400)
    "n_replications": 1000,   # Monte Carlo replications (paper)
    "frequencies": [39, 78, 390],  # sampling frequencies M
    "window_est": 1000,       # rolling estimation window (days)
    "window_oos": 1000,       # out-of-sample evaluation period (days)
    "seed_base": 42,          # base random seed; per-replication seed = seed_base + rep_idx
}

# -------------------------------------------------------------------
# Two-factor SV model parameters (Appendix A of BPQ 2016)
# -------------------------------------------------------------------

# Log-variance level intercept
# VERIFIED from paper: beta_0 = -1.2
BETA_0 = -1.2

# Persistent factor x1 (slow mean-reverting OU)
# VERIFIED: alpha_1 = -0.00137 → daily AR phi_1 = exp(-0.00137) ≈ 0.9986
ALPHA_1 = -0.00137   # mean-reversion speed of PERSISTENT factor x1 (per day)

# VERIFIED: beta_1 = 0.04 (vol-of-vol of x1)
BETA_1 = 0.04        # diffusion coefficient of persistent log-variance factor

# Transient factor x2 (fast mean-reverting OU)
# VERIFIED: alpha_2 = -1.386 → daily AR phi_2 = exp(-1.386) ≈ 0.25  (phi ≈ 0.25 in paper)
ALPHA_2 = -1.386     # mean-reversion speed of TRANSIENT factor x2 (per day)

# VERIFIED: beta_2 = 1.5 (vol-of-vol of x2)
BETA_2 = 1.5         # diffusion coefficient of transient log-variance factor

# Leverage (return-volatility correlations)
# VERIFIED: rho_1 = rho_2 = -0.3
RHO_1 = -0.3         # corr(dW_return, dB1_persistent)
RHO_2 = -0.3         # corr(dW_return, dB2_transient)

# Diurnal intraday variance pattern
# VERIFIED from paper: A=0.75, B=0.25, C=0.88929198, a=b=10
DIURNAL = {
    "A": 0.75,
    "B": 0.25,
    "C": 0.88929198,
    "a": 10.0,
    "b": 10.0,
}

# Microstructure noise scaling
# ASSUMED (OCR-ambiguous, paper reports "0.03"): xi is the noise-to-signal ratio.
# Interpretated as xi = 0.03 — makes noise ~3% of intraday signal std.
XI = 0.03  # ASSUMED: noise-to-signal scaling; verify from original PDF

# -------------------------------------------------------------------
# OLS model settings
# -------------------------------------------------------------------
MODELS = ["AR", "HAR", "ARQ", "HARQ", "HARQ_F"]

# -------------------------------------------------------------------
# Forecast evaluation loss functions
# -------------------------------------------------------------------
LOSS_FUNCTIONS = ["MSE", "QLIKE"]
