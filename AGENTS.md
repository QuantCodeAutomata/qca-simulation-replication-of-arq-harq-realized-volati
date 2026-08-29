# AGENTS.md — Project Knowledge Base

## Project Overview
Replication of Bollerslev, Patton & Quaedvlieg (2016) "Exploiting the Errors:
A Simple Approach for Improved Volatility Forecasting" (Journal of Econometrics).

## Repository Layout
```
src/          — shared modules (never import from exp/ into src/)
exp/          — experiment scripts (exp1–exp5)
results/      — CSV and PNG outputs written by experiments
data/         — empirical data placeholder (not committed)
```

## src Module APIs (Key Signatures)

### simulate_latent_process
- `simulate_replication(n_days, n_intervals, seed)` → dict with `all_returns` (n_days, n_intervals)

### realized_measures
- `sample_returns_at_frequency(all_returns, M, n_intervals)` → (n_days, M)
- `compute_all_measures(coarse_returns, M)` → dict {RV, RQ, BPV, J, RVp, RVn}

### feature_engineering
- `build_regressors(RV, RQ, BPV=None, J=None, RVp=None, RVn=None)` → pd.DataFrame
  - Columns: RV, RV_lag{1,5,22}, RQ, RQ_lag{1,5,22}, RQ_sqrt_lag{1,5,22}, BPV_lag{1,5,22}, J_lag1, RVp_lag1, RVn_lag1
- `lag_averages(series)` → (lag1, lag5, lag22) each shape (T,)

### models
- `fit_model(model_name, df, cov_type='HC1')` → dict {result, rq_mean1/5/22, rq_sqrt_dm1/5/22, model_name}
  - model_name: AR | HAR | ARQ | HARQ | HARQ_F | HAR_J | CHAR | SHAR
- `forecast_one_step(model_name, fit_dict, row)` → float

### horizon_models
- `build_future_targets(RV, horizon)` → array shape (T,), NaN for t > T-horizon
- `fit_horizon_model(model_name, df, horizon)` → dict {result, rq_mean1/5/22, ...}
  - model_name: HAR | HARQ | HARQ_F | HARQ_H; df must have 'target' column
- `forecast_horizon_step(model_name, fit_dict, row, horizon)` → float

### metrics
- `mse(actual, forecast)` → per-obs loss array
- `qlike(actual, forecast)` → per-obs loss array
- `avg_loss(actual, forecast, loss_fn)` → float
- `loss_ratio(actual, forecast_model, forecast_benchmark, loss_fn)` → float

### rc_test
- `reality_check(loss_differentials, n_bootstrap=999, block_length=5.0, seed=0)` → dict
  - loss_differentials: shape (T, K); column k = L_t^competitor_k − L_t^HARQ
  - Returns: stat, p_value, boot_dist, mean_diffs
- `stratified_loss_ratios(actual, forecast_harq, forecast_har, rq_lag1, top_pct, loss_fn)` → dict

### robustness
- `subsampled_rv(returns, n_subsamples=5)` → (n_days,)
- `two_scale_rv(returns, n_subsamples=5)` → (n_days,)
- `realized_kernel(returns, bandwidth=None)` → (n_days,)
- `realized_quarticity(returns, M)` → (n_days,)
- `tripower_quarticity(returns, M)` → (n_days,)
- `median_quarticity(returns, M)` → (n_days,)
- `transform_quarticity(RQ, transform)` → (n_days,); transform ∈ {rq, sqrt, log, inv_sqrt, inv}

## Experiment Scripts

| File | Seed | n_days (simulated) | Purpose |
|------|------|--------------------|---------|
| exp1 | base | configurable        | MC simulation |
| exp2 | 1000 | 3150                | Empirical daily HARQ vs benchmarks |
| exp3 | 2000 | 3150                | Reality Check + Stratified Analysis |
| exp4 | 3000 | 3150                | Multi-Horizon (h=5, h=22) |
| exp5 | 4000 | 3150                | Robustness (alt RV, alt quarticity, alt transforms) |

All experiments use M=78 (5-minute) as the primary sampling frequency.
exp5 additionally samples at M=390 (1-minute) for Panel A alt-RV estimators.

## Boilerplate Required for Every exp Script
```python
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# src imports follow here
```

## Known Issues Fixed
- `src/horizon_models.py` line ~191: `result.params.values` → `np.asarray(result.params)`
  because statsmodels returns a numpy array (not pandas Series) when inputs are ndarrays.

## Rolling-Window Pattern (exp3–exp5)
```python
first_valid = df.dropna(subset=required).index[0]
oos_start = first_valid + WINDOW   # WINDOW = 1000
for i, t in enumerate(range(oos_start, T)):
    est_df = df.iloc[t - WINDOW : t].dropna(subset=required).copy()
    if len(est_df) < 50: continue
    row = df.iloc[t]
    fit = fit_model(model_name, est_df, cov_type="nonrobust")
    fcast = forecast_one_step(model_name, fit, row)
```

## Panel C (exp5) Ad-Hoc HARQ with Custom Transform
Direct OLS (not via fit_model) at each window:
```python
trq_win = transform_quarticity(np.maximum(rq_lag1[win], 1e-20), transform)
rq_mean = trq_win.mean()
rq_dm   = trq_win - rq_mean
X_est   = [rv1, rq_dm*rv1, rv5, rv22]
result  = sm.OLS(y, sm.add_constant(X_est)).fit()
# forecast:
X_new   = [1, rv1_t, (trq_t - rq_mean)*rv1_t, rv5_t, rv22_t]
fcast   = float(np.dot(np.asarray(result.params), X_new))
```
