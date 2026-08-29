"""
Experiment 5: Robustness Analysis.

Panel A — Alternative RV estimators.
    Standard_RV (M=78), SS-RV (M=390), TS-RV (M=390), RK (M=390).
    Uses standard RQ at M=78 in all HARQ specifications.

Panel B — Alternative quarticity estimators.
    RQ (standard), TPQ (tripower), MedRQ (median).
    Uses standard RV at M=78.

Panel C — Alternative quarticity transformations.
    rq (no transform), sqrt (paper baseline), log, inv_sqrt, inv.
    Implements an ad-hoc HARQ substituting the chosen transform for the
    standard RQ^{1/2} interaction term; estimation via rolling OLS.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.simulate_latent_process import simulate_replication
from src.realized_measures import sample_returns_at_frequency, compute_all_measures
from src.robustness import (
    subsampled_rv, two_scale_rv, realized_kernel,
    realized_quarticity, tripower_quarticity, median_quarticity,
    transform_quarticity,
)
from src.feature_engineering import build_regressors, lag_averages
from src.models import fit_model, forecast_one_step
from src.metrics import avg_loss, loss_ratio


WINDOW = 1000
M_STANDARD = 78
M_FINE = 390


# ─────────────────────────────────────────────────────────────────────────────
# Data generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_returns(seed: int = 4000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate fine-grid returns and sample at M=78 and M=390.

    Returns
    -------
    (all_returns, returns_M78, returns_M390)
        all_returns  : shape (3150, 23400)
        returns_M78  : shape (3150, 78)   — 5-minute
        returns_M390 : shape (3150, 390)  — 1-minute
    """
    print("Simulating fine-grid returns (n_days=3150, n_intervals=390, seed=4000)...")
    sim = simulate_replication(n_days=3150, n_intervals=390, seed=seed)
    all_returns = sim["all_returns"]
    returns_M78 = sample_returns_at_frequency(all_returns, M_STANDARD, 23400)
    returns_M390 = sample_returns_at_frequency(all_returns, M_FINE, 23400)
    print(f"  all_returns  : {all_returns.shape}")
    print(f"  returns_M78  : {returns_M78.shape}")
    print(f"  returns_M390 : {returns_M390.shape}")
    return all_returns, returns_M78, returns_M390


# ─────────────────────────────────────────────────────────────────────────────
# Shared rolling-forecast helpers
# ─────────────────────────────────────────────────────────────────────────────

def _rolling_har_harq(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run rolling OOS forecasts for HAR and HARQ on a features DataFrame.

    Parameters
    ----------
    df : features DataFrame from build_regressors(), reset_index applied

    Returns
    -------
    (rv_actual, har_forecasts, harq_forecasts)  each shape (n_oos,)
    """
    required = [
        "RV", "RV_lag1", "RV_lag5", "RV_lag22",
        "RQ_sqrt_lag1", "RQ_sqrt_lag5", "RQ_sqrt_lag22",
    ]
    first_valid = df.dropna(subset=required).index[0]
    oos_start = first_valid + WINDOW
    T = len(df)
    if oos_start >= T:
        empty = np.full(0, np.nan)
        return np.empty(0), empty, empty
    n_oos = T - oos_start

    har_fc = np.full(n_oos, np.nan)
    harq_fc = np.full(n_oos, np.nan)
    rv_actual = df["RV"].values[oos_start:]

    for i, t in enumerate(range(oos_start, T)):
        est_df = df.iloc[t - WINDOW:t].dropna(subset=required).copy()
        if len(est_df) < 50:
            continue
        row = df.iloc[t]
        for model_name, arr in [("HAR", har_fc), ("HARQ", harq_fc)]:
            try:
                fit = fit_model(model_name, est_df, cov_type="nonrobust")
                fcast = forecast_one_step(model_name, fit, row)
            except Exception:
                fcast = np.nan
            if np.isfinite(fcast) and fcast <= 0:
                fcast = np.nan
            arr[i] = fcast

    return rv_actual, har_fc, harq_fc


def _build_clean_df(
    RV: np.ndarray,
    RQ: np.ndarray,
) -> pd.DataFrame:
    """Build regressors, drop NaN rows, reset index."""
    df = build_regressors(RV=RV, RQ=RQ)
    return df.dropna(subset=["RV_lag22", "RQ_sqrt_lag22"]).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Panel A: Alternative RV estimators
# ─────────────────────────────────────────────────────────────────────────────

def run_panel_a(
    returns_M78: np.ndarray,
    returns_M390: np.ndarray,
) -> pd.DataFrame:
    """
    Panel A: HAR and HARQ with alternative daily RV estimators.

    All specifications use standard RQ at M=78 for the HARQ interaction.
    Alternative RV estimators change how the dependent variable and its
    lags are constructed.

    RV estimators
    -------------
    Standard_RV : sum(r_i^2) at M=78
    SS_RV       : subsampled RV from M=390 returns (K=5 subsamples)
    TS_RV       : two-scale RV from M=390 returns
    RK          : realized kernel (Bartlett) from M=390 returns
    """
    print("\nPanel A: Alternative RV estimators")

    measures_78 = compute_all_measures(returns_M78, M_STANDARD)
    std_RQ = measures_78["RQ"]

    estimators: dict[str, np.ndarray] = {
        "Standard_RV": measures_78["RV"],
        "SS_RV": subsampled_rv(returns_M390, n_subsamples=5),
        "TS_RV": two_scale_rv(returns_M390),
        "RK": realized_kernel(returns_M390),
    }

    rows = []
    for name, alt_RV in estimators.items():
        print(f"  {name} ...")
        df = _build_clean_df(RV=alt_RV, RQ=std_RQ)
        rv_actual, har_fc, harq_fc = _rolling_har_harq(df)
        mse_r = loss_ratio(rv_actual, harq_fc, har_fc, "MSE")
        qlike_r = loss_ratio(rv_actual, harq_fc, har_fc, "QLIKE")
        print(f"    HARQ/HAR  MSE: {mse_r:.4f}   QLIKE: {qlike_r:.4f}")
        rows.append({
            "RV_Estimator": name,
            "HARQ_HAR_MSE": mse_r,
            "HARQ_HAR_QLIKE": qlike_r,
        })

    return pd.DataFrame(rows).set_index("RV_Estimator")


# ─────────────────────────────────────────────────────────────────────────────
# Panel B: Alternative quarticity estimators
# ─────────────────────────────────────────────────────────────────────────────

def run_panel_b(returns_M78: np.ndarray) -> pd.DataFrame:
    """
    Panel B: HAR and HARQ with alternative quarticity proxies.

    Uses standard RV at M=78 throughout; only the quarticity series differs.

    Quarticity proxies
    ------------------
    RQ    : standard realized quarticity = (M/3) * sum r_i^4
    TPQ   : tripower quarticity (jump-robust)
    MedRQ : median realized quarticity (jump-robust)
    """
    print("\nPanel B: Alternative quarticity estimators")

    measures_78 = compute_all_measures(returns_M78, M_STANDARD)
    std_RV = measures_78["RV"]

    quarticity_proxies: dict[str, np.ndarray] = {
        "RQ": realized_quarticity(returns_M78, M_STANDARD),
        "TPQ": tripower_quarticity(returns_M78, M_STANDARD),
        "MedRQ": median_quarticity(returns_M78, M_STANDARD),
    }

    rows = []
    for name, alt_RQ in quarticity_proxies.items():
        print(f"  {name} ...")
        df = _build_clean_df(RV=std_RV, RQ=alt_RQ)
        rv_actual, har_fc, harq_fc = _rolling_har_harq(df)
        mse_r = loss_ratio(rv_actual, harq_fc, har_fc, "MSE")
        qlike_r = loss_ratio(rv_actual, harq_fc, har_fc, "QLIKE")
        print(f"    HARQ/HAR  MSE: {mse_r:.4f}   QLIKE: {qlike_r:.4f}")
        rows.append({
            "Quarticity_Proxy": name,
            "HARQ_HAR_MSE": mse_r,
            "HARQ_HAR_QLIKE": qlike_r,
        })

    return pd.DataFrame(rows).set_index("Quarticity_Proxy")


# ─────────────────────────────────────────────────────────────────────────────
# Panel C: Alternative quarticity transformations
# ─────────────────────────────────────────────────────────────────────────────

def _rolling_harq_transform(
    df: pd.DataFrame,
    transformed_rq_lag1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rolling OOS ad-hoc HARQ with a custom transformed quarticity interaction.

    At each window [t-WINDOW, t):
      1. Compute in-window mean of transformed_rq_lag1.
      2. Demean: rq_dm = transformed_rq_lag1[win] - mean.
      3. Estimate OLS: RV ~ const + RV_lag1 + rq_dm*RV_lag1 + RV_lag5 + RV_lag22.
      4. Forecast for t using estimation-window mean for demeaning.

    Parameters
    ----------
    df                    : features DataFrame (reset_index, no NaN in lag cols)
    transformed_rq_lag1   : positionally aligned transformed RQ lag-1, shape (T,)

    Returns
    -------
    (rv_actual, harq_transform_forecasts)  each shape (n_oos,)
    """
    required = ["RV", "RV_lag1", "RV_lag5", "RV_lag22"]
    first_valid = df.dropna(subset=required).index[0]
    oos_start = first_valid + WINDOW
    T = len(df)
    if oos_start >= T:
        return np.empty(0), np.full(0, np.nan)
    n_oos = T - oos_start

    harq_fc = np.full(n_oos, np.nan)
    rv_actual = df["RV"].values[oos_start:]

    for i, t in enumerate(range(oos_start, T)):
        est_start = t - WINDOW

        # Estimation window data
        est_df = df.iloc[est_start:t].copy()
        rq_win = transformed_rq_lag1[est_start:t]

        # Require at least 50 finite observations
        finite_mask = np.isfinite(rq_win) & est_df["RV"].notna().values
        if finite_mask.sum() < 50:
            continue

        rq_win_valid = rq_win[finite_mask]
        est_df_valid = est_df.iloc[finite_mask]

        rq_mean = np.mean(rq_win_valid)
        rq_dm_win = rq_win_valid - rq_mean

        y_est = est_df_valid["RV"].values
        rv1_est = est_df_valid["RV_lag1"].values
        rv5_est = est_df_valid["RV_lag5"].values
        rv22_est = est_df_valid["RV_lag22"].values
        interaction_est = rq_dm_win * rv1_est

        X_est = np.column_stack([rv1_est, interaction_est, rv5_est, rv22_est])
        X_const = sm.add_constant(X_est, has_constant="add")
        try:
            result = sm.OLS(y_est, X_const, missing="drop").fit()
        except Exception:
            continue

        # Forecast for observation t
        rq_t = transformed_rq_lag1[t]
        if not np.isfinite(rq_t):
            continue
        row = df.iloc[t]
        rv1_t = float(row["RV_lag1"])
        rv5_t = float(row["RV_lag5"])
        rv22_t = float(row["RV_lag22"])
        if not (np.isfinite(rv1_t) and np.isfinite(rv5_t) and np.isfinite(rv22_t)):
            continue

        rq_dm_t = rq_t - rq_mean
        X_new = np.array([1.0, rv1_t, rq_dm_t * rv1_t, rv5_t, rv22_t])
        try:
            fcast = float(np.dot(np.asarray(result.params), X_new))
        except Exception:
            fcast = np.nan
        if np.isfinite(fcast) and fcast <= 0:
            fcast = np.nan
        harq_fc[i] = fcast

    return rv_actual, harq_fc


def run_panel_c(returns_M78: np.ndarray) -> pd.DataFrame:
    """
    Panel C: HARQ with alternative quarticity transformations.

    Uses standard RV and RQ at M=78. For each transform, the lag-1 quarticity
    is transformed before demeaning and forming the interaction term with RV_lag1.

    Transforms
    ----------
    rq       : identity (no transform)  — RQ itself
    sqrt     : square root              — paper baseline (= standard HARQ)
    log      : natural log
    inv_sqrt : inverse square root
    inv      : inverse
    """
    print("\nPanel C: Alternative quarticity transformations")

    measures_78 = compute_all_measures(returns_M78, M_STANDARD)
    std_RV = measures_78["RV"]
    std_RQ = measures_78["RQ"]

    # Build the cleaned DataFrame once; all transforms share it
    df_std = _build_clean_df(RV=std_RV, RQ=std_RQ)

    # HAR baseline: computed once, reused for all transforms
    print("  Computing HAR baseline ...")
    rv_actual_har, har_fc, _ = _rolling_har_harq(df_std)

    # RQ_lag1 from the cleaned DataFrame (positionally aligned)
    rq_lag1_vals = df_std["RQ_lag1"].values

    transforms = ["rq", "sqrt", "log", "inv_sqrt", "inv"]
    rows = []
    for transform in transforms:
        print(f"  transform={transform} ...")
        transformed_rq_lag1 = transform_quarticity(
            np.maximum(rq_lag1_vals, 1e-20), transform
        )
        rv_actual_c, harq_fc_c = _rolling_harq_transform(df_std, transformed_rq_lag1)

        # Both OOS windows start at the same offset, so arrays are co-aligned
        min_len = min(len(rv_actual_c), len(har_fc))
        rv_use = rv_actual_c[:min_len]
        har_use = har_fc[:min_len]
        harq_use = harq_fc_c[:min_len]

        mse_r = loss_ratio(rv_use, harq_use, har_use, "MSE")
        qlike_r = loss_ratio(rv_use, harq_use, har_use, "QLIKE")
        print(f"    HARQ_{transform}/HAR  MSE: {mse_r:.4f}   QLIKE: {qlike_r:.4f}")
        rows.append({
            "Transform": transform,
            "HARQ_HAR_MSE": mse_r,
            "HARQ_HAR_QLIKE": qlike_r,
        })

    return pd.DataFrame(rows).set_index("Transform")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Run the three-panel robustness analysis."""
    os.makedirs("results", exist_ok=True)

    print("Exp 5: Robustness Analysis")
    print("-" * 60)

    all_returns, returns_M78, returns_M390 = generate_returns(seed=4000)

    panel_a = run_panel_a(returns_M78, returns_M390)
    panel_b = run_panel_b(returns_M78)
    panel_c = run_panel_c(returns_M78)

    # ── Print results ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PANEL A: Alternative RV Estimators  (HARQ/HAR ratios)")
    print("=" * 60)
    print(panel_a.round(4).to_string())

    print("\n" + "=" * 60)
    print("PANEL B: Alternative Quarticity Estimators  (HARQ/HAR ratios)")
    print("=" * 60)
    print(panel_b.round(4).to_string())

    print("\n" + "=" * 60)
    print("PANEL C: Alternative Quarticity Transforms  (HARQ_transform/HAR ratios)")
    print("=" * 60)
    print(panel_c.round(4).to_string())

    # ── Save ─────────────────────────────────────────────────────────────────
    panel_a.to_csv("results/exp5_alt_rv.csv")
    panel_b.to_csv("results/exp5_alt_quarticity.csv")
    panel_c.to_csv("results/exp5_alt_transform.csv")
    print("\nSaved results/exp5_alt_rv.csv")
    print("Saved results/exp5_alt_quarticity.csv")
    print("Saved results/exp5_alt_transform.csv")

    _plot_results(panel_a, panel_b, panel_c)


def _plot_results(
    panel_a: pd.DataFrame,
    panel_b: pd.DataFrame,
    panel_c: pd.DataFrame,
) -> None:
    """Three-panel figure showing HARQ/HAR loss ratios for each robustness check."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    w = 0.3

    panels = [
        (axes[0], panel_a, "Panel A: Alt. RV Estimators"),
        (axes[1], panel_b, "Panel B: Alt. Quarticity Proxies"),
        (axes[2], panel_c, "Panel C: Alt. RQ Transforms"),
    ]

    for ax, panel, title in panels:
        x = np.arange(len(panel))
        mse_vals = panel["HARQ_HAR_MSE"].values
        qlike_vals = panel["HARQ_HAR_QLIKE"].values
        ax.bar(x - w / 2, mse_vals, width=w, label="MSE ratio",
               color="steelblue", edgecolor="white")
        ax.bar(x + w / 2, qlike_vals, width=w, label="QLIKE ratio",
               color="darkorange", edgecolor="white")
        ax.axhline(1.0, color="red", lw=1.2, linestyle="--", label="HAR = 1")
        ax.set_xticks(x)
        ax.set_xticklabels(panel.index.tolist(), rotation=25, ha="right")
        ax.set_title(f"{title}\n(HARQ/HAR ratio, < 1 ⟹ HARQ wins)")
        ax.set_ylabel("Loss ratio")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Exp 5: Robustness Analysis — HARQ vs HAR Loss Ratios")
    plt.tight_layout()
    plt.savefig("results/exp5_robustness.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved results/exp5_robustness.png")


if __name__ == "__main__":
    main()
