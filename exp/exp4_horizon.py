"""
Experiment 4: Weekly and Monthly Direct-Forecast (Multi-Horizon).

Direct projection of future average realized variance:
    Y_t^(h) = (1/h) * sum_{j=0}^{h-1} RV_{t+j}

Compares HAR, HARQ, HARQ-F, HARQ-h at horizons h=5 (weekly) and
h=22 (monthly) using both rolling (window=1000) and expanding schemes.
Loss ratios are reported relative to the HAR benchmark.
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
from src.horizon_models import build_future_targets, fit_horizon_model, forecast_horizon_step
from src.metrics import avg_loss, loss_ratio


HORIZON_MODELS = ["HAR", "HARQ", "HARQ_F", "HARQ_H"]
WINDOW = 1000


def generate_proxy_daily_data(n_days: int = 3096, seed: int = 3000) -> pd.DataFrame:
    """
    Generate simulated daily realized measures.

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


def run_horizon_forecasts(
    df: pd.DataFrame,
    RV: np.ndarray,
    horizon: int,
    scheme: str,
) -> dict[str, np.ndarray]:
    """
    Generate out-of-sample direct multi-horizon forecasts for all models.

    At each forecast origin t, estimates on the window [t-window, t) (rolling)
    or [0, t) (expanding), then forecasts Y_t^(h) via fit_horizon_model and
    forecast_horizon_step.

    Parameters
    ----------
    df      : features DataFrame (reset_index, lag columns present)
    RV      : daily RV series aligned with df rows
    horizon : h = 5 (weekly) or h = 22 (monthly)
    scheme  : 'rolling' or 'expanding'

    Returns
    -------
    dict: model -> forecast array; also 'target_actual' for evaluation
    """
    targets = build_future_targets(RV, horizon)
    df_h = df.copy()
    df_h["target"] = targets

    required = [
        "RV_lag1", "RV_lag5", "RV_lag22",
        "RQ_sqrt_lag1", "RQ_sqrt_lag5", "RQ_sqrt_lag22",
    ]
    first_valid = df_h.dropna(subset=required + ["target"]).index[0]
    oos_start = first_valid + WINDOW
    T = len(df_h)

    # target[t] is valid only for t in [0, T-horizon]; stop before last h-1 rows
    oos_end = T - horizon + 1
    if oos_start >= oos_end:
        raise ValueError(
            f"Insufficient data for horizon={horizon}, scheme={scheme}: "
            f"oos_start={oos_start}, oos_end={oos_end}"
        )

    n_oos = oos_end - oos_start
    forecasts: dict[str, np.ndarray] = {m: np.full(n_oos, np.nan) for m in HORIZON_MODELS}
    target_actual = targets[oos_start:oos_end]

    for i, t in enumerate(range(oos_start, oos_end)):
        est_start = (t - WINDOW) if scheme == "rolling" else first_valid
        est_df = df_h.iloc[est_start:t].dropna(subset=required + ["target"]).copy()
        if len(est_df) < 50:
            continue

        row = df_h.iloc[t]
        for model_name in HORIZON_MODELS:
            try:
                fit = fit_horizon_model(model_name, est_df, horizon=horizon)
                fcast = forecast_horizon_step(model_name, fit, row, horizon=horizon)
            except Exception:
                fcast = np.nan
            if np.isfinite(fcast) and fcast <= 0:
                fcast = np.nan
            forecasts[model_name][i] = fcast

    forecasts["target_actual"] = target_actual
    return forecasts


def compute_horizon_table(
    forecasts: dict[str, np.ndarray],
    horizon: int,
    scheme: str,
) -> pd.DataFrame:
    """Build results DataFrame with MSE and QLIKE ratios vs HAR."""
    actual = forecasts["target_actual"]
    har_fc = forecasts["HAR"]
    rows = []
    for model in HORIZON_MODELS:
        fc = forecasts[model]
        mse_avg = avg_loss(actual, fc, "MSE")
        qlike_avg = avg_loss(actual, fc, "QLIKE")
        mse_r = loss_ratio(actual, fc, har_fc, "MSE")
        qlike_r = loss_ratio(actual, fc, har_fc, "QLIKE")
        rows.append({
            "Model": model,
            "Horizon": horizon,
            "Scheme": scheme,
            "MSE_avg": mse_avg,
            "QLIKE_avg": qlike_avg,
            "MSE_ratio_vs_HAR": mse_r,
            "QLIKE_ratio_vs_HAR": qlike_r,
        })
    return pd.DataFrame(rows).set_index("Model")


def main() -> None:
    """Run multi-horizon direct-forecast experiment."""
    os.makedirs("results", exist_ok=True)

    print("Exp 4: Weekly and Monthly Direct-Forecast (Multi-Horizon)")
    print("-" * 60)

    print("Generating proxy daily data (3096 days, seed=3000)...")
    df = generate_proxy_daily_data(n_days=3096, seed=3000)
    RV = df["RV"].values
    print(f"  Data shape: {df.shape}")

    all_tables: list[pd.DataFrame] = []
    results_by_horizon: dict[int, dict[str, pd.DataFrame]] = {5: {}, 22: {}}

    for horizon in [5, 22]:
        h_label = "weekly (h=5)" if horizon == 5 else "monthly (h=22)"
        print(f"\n--- Horizon {h_label} ---")
        for scheme in ["rolling", "expanding"]:
            print(f"  Scheme: {scheme}")
            try:
                forecasts = run_horizon_forecasts(df, RV, horizon=horizon, scheme=scheme)
            except Exception as e:
                print(f"    Skipped — {e}")
                continue

            table = compute_horizon_table(forecasts, horizon=horizon, scheme=scheme)
            results_by_horizon[horizon][scheme] = table
            all_tables.append(table.reset_index())

            ratio_cols = ["MSE_ratio_vs_HAR", "QLIKE_ratio_vs_HAR"]
            print(table[ratio_cols].round(4).to_string())

    # ── Save ─────────────────────────────────────────────────────────────────
    weekly_rows = [t for t in all_tables if t["Horizon"].iloc[0] == 5]
    monthly_rows = [t for t in all_tables if t["Horizon"].iloc[0] == 22]

    if weekly_rows:
        pd.concat(weekly_rows, ignore_index=True).to_csv("results/exp4_weekly.csv", index=False)
        print("\nSaved results/exp4_weekly.csv")
    if monthly_rows:
        pd.concat(monthly_rows, ignore_index=True).to_csv(
            "results/exp4_monthly.csv", index=False
        )
        print("Saved results/exp4_monthly.csv")

    _plot_results(results_by_horizon)


def _plot_results(results_by_horizon: dict[int, dict[str, pd.DataFrame]]) -> None:
    """Bar plots comparing model loss ratios at h=5 and h=22."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models_plot = [m for m in HORIZON_MODELS if m != "HAR"]
    x = np.arange(len(models_plot))
    w = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for row_idx, horizon in enumerate([5, 22]):
        h_label = "Weekly (h=5)" if horizon == 5 else "Monthly (h=22)"
        for col_idx, scheme in enumerate(["rolling", "expanding"]):
            ax = axes[row_idx, col_idx]
            table = results_by_horizon.get(horizon, {}).get(scheme)
            if table is None or table.empty:
                ax.set_visible(False)
                continue

            mse_r = [
                table.loc[m, "MSE_ratio_vs_HAR"] if m in table.index else np.nan
                for m in models_plot
            ]
            qlike_r = [
                table.loc[m, "QLIKE_ratio_vs_HAR"] if m in table.index else np.nan
                for m in models_plot
            ]
            ax.bar(x - w / 2, mse_r, width=w, label="MSE ratio", color="steelblue",
                   edgecolor="white")
            ax.bar(x + w / 2, qlike_r, width=w, label="QLIKE ratio", color="darkorange",
                   edgecolor="white")
            ax.axhline(1.0, color="red", lw=1.2, linestyle="--", label="HAR = 1")
            ax.set_xticks(x)
            ax.set_xticklabels(models_plot, rotation=20, ha="right")
            ax.set_title(f"{h_label} | {scheme}")
            ax.set_ylabel("Loss ratio vs HAR")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Exp 4: Multi-Horizon Loss Ratios vs HAR\n(Simulated proxy data, < 1 ⟹ model wins)"
    )
    plt.tight_layout()
    plt.savefig("results/exp4_horizon_ratios.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved results/exp4_horizon_ratios.png")


if __name__ == "__main__":
    main()
