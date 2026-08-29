# ARQ/HARQ Realized-Volatility Forecasting — Replication

Replication study of **Bollerslev, Patton & Quaedvlieg (2016)** — *"Exploiting the Errors:
A Simple Approach for Improved Volatility Forecasting"*, Journal of Econometrics.

The paper introduces **HARQ** and **ARQ** models that explicitly account for time-varying
measurement error in realized variance by interacting lagged realized quarticity with
the HAR/AR realized-variance predictors.

---

## Repository Layout

```
src/          — shared library modules (simulation, measures, models, metrics, …)
exp/          — runnable experiment scripts (exp1–exp5)
tests/        — pytest unit and integration tests for all src modules
results/      — computed outputs: tables (CSV), figures (PNG), RESULTS.md summary
data/         — empirical data placeholder (raw market data is never committed)
requirements.txt
```

---

## Experiments

| Script | ID | Description |
|--------|-----|-------------|
| `exp/exp1_simulation.py` | exp_1 | Monte Carlo simulation: AR/HAR/ARQ/HARQ/HARQ-F on 2-factor SV model |
| `exp/exp2_empirical_daily.py` | exp_2 | Empirical daily forecasting: S&P 500 & 27 DJIA stocks |
| `exp/exp3_rc_stratified.py` | exp_3 | Modified White Reality Check + stratified quarticity analysis |
| `exp/exp4_horizon.py` | exp_4 | Weekly (h=5) and monthly (h=22) direct-horizon forecasting |
| `exp/exp5_robustness.py` | exp_5 | Robustness: alternative RV estimators, quarticity proxies, transforms |

---

## Key src Modules

| Module | Role |
|--------|------|
| `simulate_latent_process.py` | Two-factor continuous-time SV diffusion (Appendix A) |
| `realized_measures.py` | RV, RQ, BPV, Jump, RV⁺, RV⁻ from intraday returns |
| `feature_engineering.py` | Lag averages (daily/weekly/monthly) for all realized measures |
| `models.py` | OLS estimation of AR, HAR, ARQ, HARQ, HARQ-F, HAR-J, CHAR, SHAR |
| `horizon_models.py` | HAR, HARQ, HARQ-F, HARQ-h at horizons h = 5 and h = 22 |
| `rolling_forecasts.py` | Rolling-window and expanding-window OOS forecast engine |
| `metrics.py` | MSE, QLIKE, average loss, and loss-ratio functions |
| `diagnostics.py` | Persistence, implied HAR lag weights, mean lag |
| `rc_test.py` | Stationary-bootstrap Reality Check + stratified loss-ratio analysis |
| `robustness.py` | SS-RV, TS-RV, RK, PA-RV; TPQ, MedRQ; quarticity transforms |
| `config.py` | Centralised simulation parameters (Appendix A) |

---

## Quick Start

```bash
pip install -r requirements.txt

# Run all tests
pytest tests/ -v

# Run the main simulation experiment (exp_1)
python exp/exp1_simulation.py

# Run empirical daily experiment (exp_2)
python exp/exp2_empirical_daily.py

# Run remaining experiments
python exp/exp3_rc_stratified.py
python exp/exp4_horizon.py
python exp/exp5_robustness.py
```

Results (CSV tables, PNG figures, and a summary) are written to `results/`.

---

## Simulation Parameters (Appendix A)

| Symbol | Value | Description |
|--------|-------|-------------|
| β₀ | −1.2 | Intercept of persistent factor drift |
| β₁ | 0.04 | Slope in persistent factor |
| β₂ | 1.5 | Scale in transient factor |
| α₁ | −0.00137 | Persistent factor mean-reversion |
| α₂ | −1.386 | Transient factor mean-reversion |
| ρ₁, ρ₂ | −0.3 | Leverage correlations |
| φ | ≈ 0.25 | Proportion of persistent variance |
| A, B | 0.75, 0.25 | Diurnal amplitude parameters |
| C | 0.88929198 | Diurnal normalisation |
| a, b | 10, 10 | Diurnal shape parameters |
| n_days | 2 000 | Trading days per replication |
| n_intervals | 23 400 | Euler steps per day |
| M | {39, 78, 390} | Sparse sampling frequencies |

---

## Key Results (exp_1 — 20 replications, M = 39)

| Model | IS-MSE | OOS-MSE | OOS-QLIKE | OOS-MSE/HAR |
|-------|--------|---------|-----------|-------------|
| HAR   | ref    | 0.550   | ref       | 1.000 |
| HARQ  | —      | 0.546   | —         | **0.969** |
| ARQ   | —      | 0.554   | —         | 1.006 |
| AR    | —      | 0.576   | —         | 1.046 |

Full results: see [`results/RESULTS.md`](results/RESULTS.md).

---

## Data Note

Experiments exp_2 – exp_5 require proprietary high-frequency intraday data (TAQ / Tick Data)
that are not included in this repository. The experiment scripts accept a pre-built daily
measures CSV (columns: `date, RV, RQ, BPV, J, RVp, RVn`) placed in `data/`.
When no empirical data are present the scripts fall back to a simulated proxy so that the
entire codebase remains testable end-to-end without a data licence.

---

## References

Bollerslev, T., Patton, A. J., & Quaedvlieg, R. (2016). Exploiting the errors: A simple
approach for improved volatility forecasting. *Journal of Econometrics*, 192(1), 1–18.
