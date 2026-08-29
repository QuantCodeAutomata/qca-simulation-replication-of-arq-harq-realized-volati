"""
Experiment 3: Reality Check and Stratified Analysis.

Tests whether HARQ significantly beats all competitors simultaneously
using White's (2000) Reality Check bootstrap test (stationary bootstrap,
block length b=5). Stratified analysis checks whether gains are
concentrated in high measurement-error days (top 5% of lagged RQ).

Paper reference:
    SP500 RC p-value (MSE)   ≈ 0.063
    SP500 RC p-value (QLIKE) ≈ 0.871
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.simulate_latent_process import simulate_replication
from src.realized_measures import sample_returns_at_frequency, compute_all_measures
from src.feature_engineering import build_regressors
from src.models import fit_model, forecast_one_step
from src.metrics import mse as mse_fn, qlike as qlike_fn, avg_loss
from src.rc_test import reality_check, stratified_loss_ratios


ALL_MODELS = ["AR", "HAR", "ARQ", "HARQ", "HARQ_F", "HAR_J", "CHAR", "SHAR"]
COMPETITORS = [m for m in ALL_MODELS if m != "HARQ"]
WINDOW = 1000


def generate_proxy_daily_data(n_days: int = 3096, seed: int = 2000) -> pd.DataFrame:
    """
    Generate simulated daily realized measures as a proxy for S&P 500 data.

    Parameters
    ----------
    n_days : target number of output rows
    seed   : random seed

    Returns
    -------
    pd.DataFrame with RV, RQ, BPV, J, RVp, RVn and all lagged columns
    """
    M = 78
    sim = simulate_replication(n_days=3150, n_intervals=390, seed=seed)
    all_returns = sim["all_returns"]
    coarse = sample_returns_at_frequency(all_returns, M, 23400)
    measures = compute_all_measures(coarse, M)
    df = build_regressors(
        RV=measures["RV"],
        RQ=measures["RQ"],
        BPV=measures["BPV"],
        J=measures["J"],
        RVp=measures["RVp"],
        RVn=measures["RVn"],
    )
    valid = df.dropna(subset=["RV_lag22", "RQ_sqrt_lag22", "BPV_lag22"])
    return valid.tail(n_days).reset_index(drop=True)


def run_rolling_forecasts(
    df: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Run rolling OOS forecasts for all 8 models.

    Returns
    -------
    (forecasts, rv_actual, rq_lag1_oos)
        forecasts   : dict model -> forecast array, length n_oos
        rv_actual   : realized variance for the OOS period
        rq_lag1_oos : lagged RQ for OOS period (for stratification)
    """
    needed = [
        "RV", "RV_lag1", "RV_lag5", "RV_lag22",
        "RQ_sqrt_lag1", "RQ_sqrt_lag5", "RQ_sqrt_lag22",
        "BPV_lag1", "BPV_lag5", "BPV_lag22",
        "J_lag1", "RVp_lag1", "RVn_lag1",
    ]
    available = [c for c in needed if c in df.columns]
    first_valid = df.dropna(subset=available).index[0]
    oos_start = first_valid + WINDOW
    T = len(df)
    n_oos = T - oos_start

    forecasts: dict[str, np.ndarray] = {m: np.full(n_oos, np.nan) for m in ALL_MODELS}
    rv_actual = df["RV"].values[oos_start:]
    rq_lag1_oos = df["RQ_lag1"].values[oos_start:]

    for i, t in enumerate(range(oos_start, T)):
        est_start = t - WINDOW
        est_df = df.iloc[est_start:t].dropna(subset=available).copy()
        if len(est_df) < 50:
            continue
        row = df.iloc[t]
        for model_name in ALL_MODELS:
            try:
                fit = fit_model(model_name, est_df, cov_type="nonrobust")
                fcast = forecast_one_step(model_name, fit, row)
            except Exception:
                fcast = np.nan
            if np.isfinite(fcast) and fcast <= 0:
                fcast = np.nan
            forecasts[model_name][i] = fcast

    return forecasts, rv_actual, rq_lag1_oos


def build_loss_differentials(
    forecasts: dict[str, np.ndarray],
    rv_actual: np.ndarray,
    loss_fn: str,
) -> np.ndarray:
    """
    Build daily loss differential matrix vs HARQ.

    d_t^k = L_t^k - L_t^HARQ  (positive = competitor is worse = favors HARQ)

    Returns
    -------
    shape (T, K) where K = len(COMPETITORS)
    """
    harq_fc = forecasts["HARQ"]
    harq_losses = mse_fn(rv_actual, harq_fc) if loss_fn == "MSE" else qlike_fn(rv_actual, harq_fc)

    cols = []
    for m in COMPETITORS:
        fc = forecasts[m]
        comp_losses = mse_fn(rv_actual, fc) if loss_fn == "MSE" else qlike_fn(rv_actual, fc)
        cols.append(comp_losses - harq_losses)

    return np.column_stack(cols)


def main() -> None:
    """Run Reality Check and Stratified Analysis."""
    os.makedirs("results", exist_ok=True)

    print("Exp 3: Reality Check + Stratified Analysis")
    print("Paper reference: SP500 RC p-value ~0.063 (MSE), ~0.871 (QLIKE)")
    print("-" * 60)

    print("Generating proxy daily data (3096 days, seed=2000)...")
    df = generate_proxy_daily_data(n_days=3096, seed=2000)
    print(f"  Data shape: {df.shape}")

    print("Running rolling OOS forecasts for all 8 models (window=1000)...")
    forecasts, rv_actual, rq_lag1_oos = run_rolling_forecasts(df)

    # ── Reality Check ────────────────────────────────────────────────────────
    rc_results: dict[str, dict] = {}
    for loss_fn in ["MSE", "QLIKE"]:
        diff_matrix = build_loss_differentials(forecasts, rv_actual, loss_fn)
        # Keep only rows where every competitor differential is finite
        valid_rows = np.all(np.isfinite(diff_matrix), axis=1)
        diff_clean = diff_matrix[valid_rows]
        rc = reality_check(diff_clean, n_bootstrap=999, block_length=5.0, seed=42)
        rc_results[loss_fn] = rc

        print(f"\nReality Check ({loss_fn}):")
        print(f"  Observed stat (min mean diff): {rc['stat']:.6f}")
        print(f"  Bootstrap p-value:             {rc['p_value']:.4f}")
        print(f"  Mean differentials per competitor:")
        for k, m in enumerate(COMPETITORS):
            print(f"    {m:8s}: {rc['mean_diffs'][k]:+.6f}")

    # Save RC results
    rc_rows = []
    for loss_fn, rc in rc_results.items():
        for k, m in enumerate(COMPETITORS):
            rc_rows.append({
                "Loss": loss_fn,
                "Competitor": m,
                "Mean_Differential": rc["mean_diffs"][k],
            })
        rc_rows.append({"Loss": loss_fn, "Competitor": "RC_stat",
                        "Mean_Differential": rc["stat"]})
        rc_rows.append({"Loss": loss_fn, "Competitor": "RC_p_value",
                        "Mean_Differential": rc["p_value"]})
    pd.DataFrame(rc_rows).to_csv("results/exp3_rc_results.csv", index=False)
    print("\nSaved results/exp3_rc_results.csv")

    # ── Stratified Analysis ──────────────────────────────────────────────────
    har_fc = forecasts["HAR"]
    harq_fc = forecasts["HARQ"]
    strat_rows = []

    for loss_fn in ["MSE", "QLIKE"]:
        strat = stratified_loss_ratios(
            actual=rv_actual,
            forecast_harq=harq_fc,
            forecast_har=har_fc,
            rq_lag1=rq_lag1_oos,
            top_pct=0.05,
            loss_fn=loss_fn,
        )
        strat["Loss"] = loss_fn
        strat_rows.append(strat)
        print(f"\nStratified Loss Ratios ({loss_fn}, top 5% RQ days):")
        print(f"  High-RQ  HARQ/HAR ratio : {strat['ratio_high_rq']:.4f}  "
              f"(n={strat['n_high_rq']})")
        print(f"  Low-RQ   HARQ/HAR ratio : {strat['ratio_low_rq']:.4f}  "
              f"(n={strat['n_low_rq']})")
        print(f"  RQ threshold            : {strat['threshold_rq']:.6f}")

    pd.DataFrame(strat_rows).to_csv("results/exp3_stratified.csv", index=False)
    print("\nSaved results/exp3_stratified.csv")

    _plot_results(rc_results, strat_rows)


def _plot_results(
    rc_results: dict[str, dict],
    strat_rows: list[dict],
) -> None:
    """Generate and save RC bar chart and stratified bar chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ── Bar chart: mean differentials by competitor ──────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(COMPETITORS))
    for ax, loss_fn in zip(axes, ["MSE", "QLIKE"]):
        rc = rc_results[loss_fn]
        bars = rc["mean_diffs"]
        colors = ["steelblue" if v >= 0 else "tomato" for v in bars]
        ax.bar(x, bars, color=colors, width=0.6, edgecolor="white")
        ax.axhline(0, color="black", lw=1, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(COMPETITORS, rotation=30, ha="right")
        ax.set_title(
            f"Mean Loss Differential vs HARQ ({loss_fn})\n"
            f"RC p-value = {rc['p_value']:.4f}"
        )
        ax.set_ylabel("E[L_competitor − L_HARQ]  (positive ⟹ HARQ wins)")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Exp 3: Reality Check — Mean Differentials by Competitor\n"
        "Positive bars indicate competitor is worse than HARQ"
    )
    plt.tight_layout()
    plt.savefig("results/exp3_rc_pvalues.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved results/exp3_rc_pvalues.png")

    # ── Stratified bar chart: high vs low RQ loss ratios ─────────────────────
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    loss_labels = [s["Loss"] for s in strat_rows]
    high_ratios = [s["ratio_high_rq"] for s in strat_rows]
    low_ratios = [s["ratio_low_rq"] for s in strat_rows]
    xpos = np.arange(len(loss_labels))
    w = 0.3
    ax2.bar(xpos - w / 2, high_ratios, width=w, label="High RQ (top 5%)",
            color="firebrick", edgecolor="white")
    ax2.bar(xpos + w / 2, low_ratios, width=w, label="Low RQ (bottom 95%)",
            color="steelblue", edgecolor="white")
    ax2.axhline(1.0, color="black", lw=1.2, linestyle="--", label="HAR baseline")
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(loss_labels)
    ax2.set_ylabel("HARQ / HAR Loss Ratio  (< 1 ⟹ HARQ wins)")
    ax2.set_title("Exp 3: Stratified Loss Ratios (HARQ vs HAR)\nby RQ Regime")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/exp3_stratified.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved results/exp3_stratified.png")


if __name__ == "__main__":
    main()
