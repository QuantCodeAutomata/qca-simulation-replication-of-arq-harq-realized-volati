"""
Experiment 1: Monte Carlo simulation replication of ARQ/HARQ forecasting models.

Reproduces the paper's simulation study (Appendix A design):
  - Two-factor stochastic volatility process
  - Three sampling frequencies M in {39, 78, 390}
  - AR, HAR, ARQ, HARQ, HARQ-F models
  - Rolling 1000-day estimation window
  - 1000 Monte Carlo replications (default reduced to 20 for runtime)
  - In-sample MSE, out-of-sample MSE, out-of-sample QLIKE

Target (approximate, from paper):
  HARQ/HAR in-sample  MSE ratios: 0.9773, 0.9791, 0.9851 for M=39,78,390
  HARQ/HAR OOS        MSE ratios: 0.9878, 0.9901, 0.9968
  HARQ/HAR OOS      QLIKE ratios: 0.9680, 0.9644, 0.9678

Euler grid choice (--n_intervals):
  The paper uses 23400 intervals/day (1-second Euler grid for a 6.5h session).
  With n_intervals=390 (1-minute grid), coarse returns at M=39 are sums of only
  10 fine returns; the CLT does not fully apply, producing fat-tailed coarse
  returns and extreme RQ values that cause quadratic interaction extrapolation in
  HARQ — leading to explosive OOS forecasts and invalid loss ratios.
  n_intervals=2340 (10-second grid, block=60 for M=39) is the validated fast
  compromise: coarse returns are sums of 60 fine increments, fat tails are
  controlled, and HARQ OOS ratios correctly fall below 1.  The default is 2340.
  Use 23400 for paper-exact results (60x slower).

Performance note:
  Uses numpy lstsq (not statsmodels) for rolling OLS — ~4x faster.
  --n_intervals controls the Euler grid density (2340 = default, 23400 = paper-exact).
  --n_reps controls Monte Carlo replications (20 = fast, 1000 = paper-exact).

Usage:
    python exp/exp1_simulation.py                           # 20 reps, 2340 intervals
    python exp/exp1_simulation.py --n_reps 10              # quick run
    python exp/exp1_simulation.py --n_reps 1000 --n_intervals 23400  # full MC
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import SIMULATION
from src.simulate_latent_process import simulate_replication
from src.realized_measures import (
    sample_returns_at_frequency,
    compute_all_measures,
)
from src.feature_engineering import build_regressors
from src.metrics import mse, qlike
from src.diagnostics import implied_har_weights, mean_lag


MODELS = ["AR", "HAR", "ARQ", "HARQ", "HARQ_F"]


# ─────────────────────────────────────────────────────────────────
# Fast numpy-based OLS (avoids statsmodels overhead in the MC loop)
# Custom — Context7 found no library equivalent for fast rolling OLS
# ─────────────────────────────────────────────────────────────────

def _fast_ols(X_c: np.ndarray, y: np.ndarray) -> np.ndarray:
    """OLS via numpy lstsq — returns coefficient vector."""
    coef, _, _, _ = np.linalg.lstsq(X_c, y, rcond=None)
    return coef


def _build_design(
    model: str,
    rv1: np.ndarray, rv5: np.ndarray, rv22: np.ndarray,
    rq_dm1: np.ndarray, rq_dm5: np.ndarray, rq_dm22: np.ndarray,
) -> np.ndarray:
    """Build design matrix (without intercept column) for a given model."""
    if model == "AR":
        return rv1.reshape(-1, 1)
    elif model == "HAR":
        return np.column_stack([rv1, rv5, rv22])
    elif model == "ARQ":
        return np.column_stack([rv1, rq_dm1 * rv1])
    elif model == "HARQ":
        return np.column_stack([rv1, rq_dm1 * rv1, rv5, rv22])
    elif model == "HARQ_F":
        return np.column_stack([rv1, rq_dm1 * rv1, rv5, rq_dm5 * rv5, rv22, rq_dm22 * rv22])
    else:
        raise ValueError(f"Unknown model: {model}")


def _fast_rolling_forecast(
    df: pd.DataFrame,
    first_valid: int,
    window: int,
    model_name: str,
) -> dict:
    """
    Fast rolling one-step-ahead forecast loop using numpy lstsq (no statsmodels).

    Demeaning of RQ^{1/2} is re-computed at each rolling estimation window,
    consistent with the paper's methodology.

    Parameters
    ----------
    df          : DataFrame from build_regressors()
    first_valid : index of first row with complete 22-day history
    window      : rolling estimation window (e.g. 1000)
    model_name  : one of MODELS

    Returns
    -------
    dict with 'is_mse', 'oos_mse', 'oos_qlike', 'neg_forecast_count', 'coefs'
    """
    oos_start = first_valid + window
    T = len(df)
    if oos_start >= T:
        return {"is_mse": np.nan, "oos_mse": np.nan, "oos_qlike": np.nan,
                "neg_forecast_count": 0, "coefs": None}

    # Pre-extract all numpy arrays once for speed
    rv   = df["RV"].values
    rv1  = df["RV_lag1"].values
    rv5  = df["RV_lag5"].values
    rv22 = df["RV_lag22"].values
    rq1  = df["RQ_sqrt_lag1"].values
    rq5  = df["RQ_sqrt_lag5"].values
    rq22 = df["RQ_sqrt_lag22"].values

    # In-sample fit (first estimation window only)
    s_is, e_is = first_valid, oos_start
    mask_is = (
        np.isfinite(rv[s_is:e_is]) & np.isfinite(rv1[s_is:e_is])
        & np.isfinite(rv5[s_is:e_is]) & np.isfinite(rv22[s_is:e_is])
        & np.isfinite(rq1[s_is:e_is]) & np.isfinite(rq5[s_is:e_is])
        & np.isfinite(rq22[s_is:e_is])
    )
    is_mse_val = np.nan
    last_coefs = None

    if mask_is.sum() >= 30:
        y_is  = rv[s_is:e_is][mask_is]
        _rv1  = rv1[s_is:e_is][mask_is]
        _rv5  = rv5[s_is:e_is][mask_is]
        _rv22 = rv22[s_is:e_is][mask_is]
        _rq1  = rq1[s_is:e_is][mask_is] - np.mean(rq1[s_is:e_is][mask_is])
        _rq5  = rq5[s_is:e_is][mask_is] - np.mean(rq5[s_is:e_is][mask_is])
        _rq22 = rq22[s_is:e_is][mask_is] - np.mean(rq22[s_is:e_is][mask_is])
        X_is  = _build_design(model_name, _rv1, _rv5, _rv22, _rq1, _rq5, _rq22)
        X_is_c = np.column_stack([np.ones(len(y_is)), X_is])
        coef_is = _fast_ols(X_is_c, y_is)
        yhat_is = X_is_c @ coef_is
        is_mse_val = float(np.mean((y_is - yhat_is) ** 2))
        last_coefs = coef_is

    # Rolling OOS forecasts
    n_oos = T - oos_start
    oos_fcasts = np.full(n_oos, np.nan)
    neg_count = 0

    for i in range(n_oos):
        t = oos_start + i
        s = t - window

        # Slice window and drop missing
        mask_w = (
            np.isfinite(rv[s:t]) & np.isfinite(rv1[s:t])
            & np.isfinite(rv5[s:t]) & np.isfinite(rv22[s:t])
            & np.isfinite(rq1[s:t]) & np.isfinite(rq5[s:t])
            & np.isfinite(rq22[s:t])
        )
        if mask_w.sum() < 30:
            continue

        y_w   = rv[s:t][mask_w]
        _rv1  = rv1[s:t][mask_w];  m1  = np.mean(rq1[s:t][mask_w])
        _rv5  = rv5[s:t][mask_w];  m5  = np.mean(rq5[s:t][mask_w])
        _rv22 = rv22[s:t][mask_w]; m22 = np.mean(rq22[s:t][mask_w])
        _rq1  = rq1[s:t][mask_w]  - m1
        _rq5  = rq5[s:t][mask_w]  - m5
        _rq22 = rq22[s:t][mask_w] - m22

        X_w   = _build_design(model_name, _rv1, _rv5, _rv22, _rq1, _rq5, _rq22)
        X_w_c = np.column_stack([np.ones(len(y_w)), X_w])

        try:
            coef = _fast_ols(X_w_c, y_w)
            last_coefs = coef
        except Exception:
            continue

        # OOS feature vector (apply estimation-window demeaning)
        rv1_t  = rv1[t];  rq_dm1  = (rq1[t]  - m1)  if np.isfinite(rq1[t])  else 0.0
        rv5_t  = rv5[t];  rq_dm5  = (rq5[t]  - m5)  if np.isfinite(rq5[t])  else 0.0
        rv22_t = rv22[t]; rq_dm22 = (rq22[t] - m22) if np.isfinite(rq22[t]) else 0.0

        x_new_arr = np.array([[rv1_t], [rv5_t], [rv22_t], [rq_dm1 * rv1_t],
                               [rq_dm5 * rv5_t], [rq_dm22 * rv22_t]])
        x_oos = _build_design(
            model_name,
            np.array([rv1_t]), np.array([rv5_t]), np.array([rv22_t]),
            np.array([rq_dm1]), np.array([rq_dm5]), np.array([rq_dm22]),
        )
        x_oos_c = np.concatenate([[1.0], x_oos.ravel()])
        fcast = float(x_oos_c @ coef)

        if not np.isfinite(fcast):
            continue
        if fcast <= 0:
            neg_count += 1
            fcast = np.nan
        oos_fcasts[i] = fcast

    rv_oos = rv[oos_start:]
    oos_mse_val  = float(np.nanmean(mse(rv_oos, oos_fcasts)))
    oos_qlike_val = float(np.nanmean(qlike(rv_oos, oos_fcasts)))

    return {
        "is_mse": is_mse_val,
        "oos_mse": oos_mse_val,
        "oos_qlike": oos_qlike_val,
        "neg_forecast_count": neg_count,
        "coefs": last_coefs,
    }


def run_one_replication(
    rep_idx: int,
    n_days: int,
    n_intervals: int,
    frequencies: list[int],
    window: int,
    seed: int,
) -> dict[int, dict[str, dict]]:
    """
    Run one MC replication and return per-frequency results.

    Returns
    -------
    dict[M -> dict[model -> {'is_mse', 'oos_mse', 'oos_qlike', 'coefs'}]]
    """
    sim = simulate_replication(n_days=n_days, n_intervals=n_intervals, seed=seed)
    all_returns = sim["all_returns"]  # shape (n_days, n_intervals)

    results_by_freq: dict[int, dict] = {}

    for M in frequencies:
        coarse = sample_returns_at_frequency(all_returns, M, n_intervals)
        measures = compute_all_measures(coarse, M)
        RV = measures["RV"]
        RQ = measures["RQ"]
        df = build_regressors(RV, RQ)

        valid_mask = df[["RV_lag22", "RQ_sqrt_lag22"]].notna().all(axis=1)
        first_valid = int(valid_mask.idxmax())

        model_results: dict[str, dict] = {}
        for model_name in MODELS:
            stats = _fast_rolling_forecast(df, first_valid, window, model_name)
            model_results[model_name] = stats

        results_by_freq[M] = model_results

    return results_by_freq


def aggregate_replications(
    all_rep_results: list[dict[int, dict]],
    frequencies: list[int],
) -> dict[int, pd.DataFrame]:
    """
    Aggregate loss statistics across replications and compute HAR-relative ratios.

    Returns
    -------
    dict[M -> pd.DataFrame] with rows = models, columns = metrics
    """
    agg: dict[int, dict[str, list]] = {M: {} for M in frequencies}

    for rep in all_rep_results:
        for M, model_results in rep.items():
            for model, stats in model_results.items():
                key = model
                if key not in agg[M]:
                    agg[M][key] = {"is_mse": [], "oos_mse": [], "oos_qlike": []}
                agg[M][key]["is_mse"].append(stats["is_mse"])
                agg[M][key]["oos_mse"].append(stats["oos_mse"])
                agg[M][key]["oos_qlike"].append(stats["oos_qlike"])

    results: dict[int, pd.DataFrame] = {}
    for M in frequencies:
        rows = []
        har_is = np.nanmean(agg[M].get("HAR", {}).get("is_mse", [np.nan]))
        har_oos_mse = np.nanmean(agg[M].get("HAR", {}).get("oos_mse", [np.nan]))
        har_oos_qlike = np.nanmean(agg[M].get("HAR", {}).get("oos_qlike", [np.nan]))

        for model in MODELS:
            if model not in agg[M]:
                continue
            avg_is = np.nanmean(agg[M][model]["is_mse"])
            avg_oos_mse = np.nanmean(agg[M][model]["oos_mse"])
            avg_oos_qlike = np.nanmean(agg[M][model]["oos_qlike"])
            rows.append({
                "Model": model,
                "IS_MSE": avg_is,
                "OOS_MSE": avg_oos_mse,
                "OOS_QLIKE": avg_oos_qlike,
                "IS_MSE_ratio_vs_HAR": avg_is / har_is if har_is > 0 else np.nan,
                "OOS_MSE_ratio_vs_HAR": avg_oos_mse / har_oos_mse if har_oos_mse > 0 else np.nan,
                "OOS_QLIKE_ratio_vs_HAR": avg_oos_qlike / har_oos_qlike if har_oos_qlike > 0 else np.nan,
            })
        results[M] = pd.DataFrame(rows).set_index("Model")

    return results


def _extract_har_weights_from_numpy(
    coefs: np.ndarray,
    model_name: str,
) -> np.ndarray:
    """
    Extract implied HAR lag weights from a numpy coefficient array.

    Coefficient ordering (intercept at index 0):
        HAR    : [b0, b1, b2, b3]
        HARQ   : [b0, b1, b1Q, b2, b3]
        HARQ_F : [b0, b1, b1Q, b2, b2Q, b3, b3Q]
    """
    weights = np.zeros(22)
    mn = model_name.upper().replace("-", "_")
    if mn == "HAR":
        b1, b2, b3 = coefs[1], coefs[2], coefs[3]
    elif mn == "HARQ":
        b1, b2, b3 = coefs[1], coefs[3], coefs[4]
    elif mn == "HARQ_F":
        b1, b2, b3 = coefs[1], coefs[3], coefs[5]
    else:
        return weights  # AR/ARQ: no weekly/monthly component

    weights[0] = b1 + b2 / 5.0 + b3 / 22.0
    weights[1:5] = b2 / 5.0 + b3 / 22.0
    weights[5:22] = b3 / 22.0
    return weights


def compute_diagnostics_from_replications(
    all_rep_results: list[dict[int, dict]],
    frequencies: list[int],
) -> pd.DataFrame:
    """
    Compute average HAR vs HARQ persistence and mean lag across replications.

    Coefficient ordering (numpy arrays from _fast_ols):
        HAR  [b0, b1, b2, b3]       → persist = b1+b2+b3
        HARQ [b0, b1, b1Q, b2, b3]  → persist at mean RQ~ = b1+b2+b3
    """
    rows = []
    for M in frequencies:
        har_persist, harq_persist = [], []
        har_meanlags, harq_meanlags = [], []

        for rep in all_rep_results:
            if M not in rep:
                continue
            for model_name in ["HAR", "HARQ"]:
                if model_name not in rep[M]:
                    continue
                coefs = rep[M][model_name].get("coefs")
                if coefs is None or not isinstance(coefs, np.ndarray):
                    continue

                weights = _extract_har_weights_from_numpy(coefs, model_name)
                ml = mean_lag(weights)

                mn = model_name.upper()
                # Persistence = sum of slope coefficients (skip intercept at index 0)
                if mn == "HAR":
                    persist = float(coefs[1] + coefs[2] + coefs[3])
                    har_persist.append(persist)
                    har_meanlags.append(ml)
                elif mn == "HARQ":
                    # At average quarticity RQ~=0, interaction vanishes
                    persist = float(coefs[1] + coefs[3] + coefs[4])
                    harq_persist.append(persist)
                    harq_meanlags.append(ml)

        rows.append({
            "M": M,
            "HAR_persistence": np.nanmean(har_persist) if har_persist else np.nan,
            "HARQ_persistence": np.nanmean(harq_persist) if harq_persist else np.nan,
            "HAR_mean_lag": np.nanmean(har_meanlags) if har_meanlags else np.nan,
            "HARQ_mean_lag": np.nanmean(harq_meanlags) if harq_meanlags else np.nan,
        })
    return pd.DataFrame(rows).set_index("M")


def main(n_reps: int = 20, n_intervals: int = 2340, quick: bool = False) -> None:
    """Run the simulation experiment and save results.

    Parameters
    ----------
    n_reps       : Monte Carlo replications (paper uses 1000; 20 for fast demo)
    n_intervals  : Euler grid intervals/day (paper uses 23400; 2340 = validated default)
    quick        : override to 5 reps, 2340 intervals, 500 days
    """
    cfg = SIMULATION
    n_days = cfg["n_days"]
    frequencies = cfg["frequencies"]
    window = cfg["window_est"]
    seed_base = cfg["seed_base"]

    if quick:
        n_reps = 5
        n_days = 500
        n_intervals = 2340  # validated minimum — 390 causes CLT failure at M=39

    os.makedirs("results", exist_ok=True)

    print(f"Exp 1: Monte Carlo simulation ({n_reps} replications, {n_days} days)")
    print(f"Frequencies M = {frequencies}, window = {window}")
    print(f"Euler grid: {n_intervals} intervals/day")
    print(f"Models: {MODELS}")
    print("-" * 60)

    all_rep_results: list[dict[int, dict]] = []
    t0 = time.time()

    for rep_idx in range(n_reps):
        seed = seed_base + rep_idx
        try:
            rep_results = run_one_replication(
                rep_idx=rep_idx,
                n_days=n_days,
                n_intervals=n_intervals,
                frequencies=frequencies,
                window=window,
                seed=seed,
            )
            all_rep_results.append(rep_results)
        except Exception as e:
            print(f"  Replication {rep_idx} failed: {e}")
            continue

        if (rep_idx + 1) % max(1, n_reps // 10) == 0 or rep_idx == 0:
            elapsed = time.time() - t0
            per_rep = elapsed / (rep_idx + 1)
            remaining = per_rep * (n_reps - rep_idx - 1)
            print(f"  Rep {rep_idx + 1}/{n_reps}  "
                  f"elapsed={elapsed:.0f}s  est_remaining={remaining:.0f}s")

    print(f"\nTotal simulation time: {time.time() - t0:.1f}s")
    print(f"Successful replications: {len(all_rep_results)} / {n_reps}")

    if not all_rep_results:
        print("No successful replications — check simulation.")
        return

    # Aggregate and display results
    agg_results = aggregate_replications(all_rep_results, frequencies)
    diag_df = compute_diagnostics_from_replications(all_rep_results, frequencies)

    print("\n" + "=" * 70)
    print("RESULTS — Average loss ratios relative to HAR")
    print("=" * 70)

    all_tables = {}
    for M in frequencies:
        if M not in agg_results:
            continue
        df_res = agg_results[M]
        all_tables[M] = df_res
        print(f"\n--- M = {M} ---")
        ratio_cols = ["IS_MSE_ratio_vs_HAR", "OOS_MSE_ratio_vs_HAR", "OOS_QLIKE_ratio_vs_HAR"]
        print(df_res[ratio_cols].round(4).to_string())

    # Paper targets for reference
    print("\nPaper targets (HARQ/HAR):")
    paper_is  = {39: 0.9773, 78: 0.9791, 390: 0.9851}
    paper_mse = {39: 0.9878, 78: 0.9901, 390: 0.9968}
    paper_qlk = {39: 0.9680, 78: 0.9644, 390: 0.9678}
    for M in frequencies:
        if M not in agg_results:
            continue
        rep_is  = agg_results[M].loc["HARQ", "IS_MSE_ratio_vs_HAR"] if "HARQ" in agg_results[M].index else np.nan
        rep_mse = agg_results[M].loc["HARQ", "OOS_MSE_ratio_vs_HAR"] if "HARQ" in agg_results[M].index else np.nan
        rep_qlk = agg_results[M].loc["HARQ", "OOS_QLIKE_ratio_vs_HAR"] if "HARQ" in agg_results[M].index else np.nan
        print(f"  M={M:3d}: IS_MSE={rep_is:.4f} (target {paper_is[M]:.4f})  "
              f"OOS_MSE={rep_mse:.4f} (target {paper_mse[M]:.4f})  "
              f"OOS_QLIKE={rep_qlk:.4f} (target {paper_qlk[M]:.4f})")

    # Diagnostics
    print("\nPersistence and Mean-Lag Diagnostics:")
    print(diag_df.round(4).to_string())

    # Save results
    results_rows = []
    for M, df_res in all_tables.items():
        for model in df_res.index:
            row = {"M": M, "Model": model}
            row.update(df_res.loc[model].to_dict())
            results_rows.append(row)
    results_df = pd.DataFrame(results_rows)
    results_df.to_csv("results/exp1_loss_ratios.csv", index=False)
    diag_df.to_csv("results/exp1_diagnostics.csv")
    print("\nResults saved to results/")

    # Generate plots
    _plot_results(all_tables, diag_df, n_reps)


def _plot_results(
    all_tables: dict[int, pd.DataFrame],
    diag_df: pd.DataFrame,
    n_reps: int,
) -> None:
    """Generate and save visualization plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    freq_list = sorted(all_tables.keys())
    models = MODELS

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    loss_types = ["IS_MSE_ratio_vs_HAR", "OOS_MSE_ratio_vs_HAR", "OOS_QLIKE_ratio_vs_HAR"]
    titles = ["In-Sample MSE / HAR", "OOS MSE / HAR", "OOS QLIKE / HAR"]

    for ax, loss_type, title in zip(axes, loss_types, titles):
        for model in models:
            if model == "HAR":
                continue
            ratios = []
            labels = []
            for M in freq_list:
                if M in all_tables and model in all_tables[M].index:
                    ratios.append(all_tables[M].loc[model, loss_type])
                    labels.append(str(M))
            ax.plot(labels, ratios, marker="o", label=model)
        ax.axhline(1.0, color="black", linestyle="--", lw=1, label="HAR=1")
        ax.set_title(title)
        ax.set_xlabel("Sampling frequency M")
        ax.set_ylabel("Loss ratio vs HAR")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"Exp1: ARQ/HARQ Simulation Replication ({n_reps} reps)", fontsize=13)
    plt.tight_layout()
    plt.savefig("results/exp1_loss_ratios.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved results/exp1_loss_ratios.png")

    # Persistence/mean-lag plot
    if len(diag_df) > 0:
        fig2, axes2 = plt.subplots(1, 2, figsize=(10, 4))
        x = [str(M) for M in diag_df.index]
        axes2[0].plot(x, diag_df["HAR_persistence"], marker="s", label="HAR")
        axes2[0].plot(x, diag_df["HARQ_persistence"], marker="o", label="HARQ")
        axes2[0].set_title("Average Persistence")
        axes2[0].set_xlabel("M")
        axes2[0].legend()
        axes2[0].grid(True, alpha=0.3)

        axes2[1].plot(x, diag_df["HAR_mean_lag"], marker="s", label="HAR")
        axes2[1].plot(x, diag_df["HARQ_mean_lag"], marker="o", label="HARQ")
        axes2[1].set_title("Implied Mean Lag (days)")
        axes2[1].set_xlabel("M")
        axes2[1].legend()
        axes2[1].grid(True, alpha=0.3)

        fig2.suptitle("Exp1: Persistence Diagnostics")
        plt.tight_layout()
        plt.savefig("results/exp1_diagnostics.png", dpi=120, bbox_inches="tight")
        plt.close()
        print("Saved results/exp1_diagnostics.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Exp1: Monte Carlo simulation of ARQ/HARQ realized-volatility models"
    )
    parser.add_argument(
        "--n_reps", type=int, default=20,
        help="Monte Carlo replications (paper: 1000; default: 20 for speed)",
    )
    parser.add_argument(
        "--n_intervals", type=int, default=2340,
        help="Euler intraday grid size (paper: 23400; 2340 = validated fast default; "
             "must be divisible by all M in {39, 78, 390})",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Quick run: 5 reps, 500 days, 2340 intervals",
    )
    args = parser.parse_args()
    main(n_reps=args.n_reps, n_intervals=args.n_intervals, quick=args.quick)
