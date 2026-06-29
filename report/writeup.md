# European Power Fair Value: Forecasting German Day-Ahead and Translating to Prompt Curve Views

**Jinhan Wu** · wujinhanjohn@gmail.com · June 2026
**Market:** Germany–Luxembourg (DE_LU) · **Source:** ENTSO-E Transparency Platform

A fundamentals-grounded prototype that forecasts next-day hourly Day-Ahead (DA) prices for DE_LU, aggregates them into baseload and peak block fair values with calibrated uncertainty bands, and converts those into a disciplined prompt-curve trading signal. A gradient-boosting model cuts hourly MAE by **49%** versus the best baseline on a 60-day walk-forward, and conformal calibration makes the prediction bands deliver their stated coverage — the prerequisite for sizing positions by band width.

---

## 1. Data and quality

All inputs are pulled from the ENTSO-E Transparency Platform REST API (via `entsoe-py`), hourly, for DE_LU:

- **Day-Ahead prices** (€/MWh) — the forecast target and the source of price-history features.
- **Day-ahead load forecast** (MW) — TSO-published expected demand.
- **Day-ahead wind & solar generation forecast** (MW) — TSO-published expected renewable supply.

Load, wind, and solar are taken as **day-ahead forecasts**, not actuals, because they are published before the noon D-1 auction gate and are therefore the only fundamentals knowable at the moment the price is set. From them I derive **residual load = load − wind − solar**, the demand that must be met by dispatchable (price-setting) plant.

**Timezone / DST.** Series are kept timezone-aware and reconciled in UTC. The pipeline asserts 24 rows per normal day, 23 on the spring transition and 25 on the autumn transition, and reports any violation rather than silently reindexing. **Data QA** covers missingness, duplicate timestamps, coverage by field, and outlier flags (implausible price, negative load, renewables outside plausible bounds); flagged rows are reported, not dropped. Coverage spans roughly two years of history feeding a 60-day out-of-sample test.

## 2. Method

**Target (Option A).** Forecast next-day hourly DA prices, then aggregate into delivery-period block averages. Hourly resolution is chosen because it preserves the intraday shape (the solar-driven midday trough and evening peak) that drives the peak/baseload relationship the desk trades; block averages fall out of the hourly forecast by construction.

**Features.** Residual load; day-ahead load, wind and solar forecasts; calendar terms (hour, day-of-week, month, German public-holiday flag); and **leakage-safe price lags** — same-hour values from D-1 and D-7 plus rolling statistics built only from those lagged values. No feature uses information dated after the noon D-1 gate.

**Models.** Two baselines — seasonal naive (price = same hour, 7 days prior) and a linear model on calendar + residual load — plus a **LightGBM** gradient-boosting model. Quantile LightGBMs at the 0.1/0.5/0.9 levels provide the prediction distribution used downstream.

**Validation.** Expanding-window walk-forward with daily refit: train on all data up to day D, predict D+1's 24 hours, roll forward across the test set. No random k-fold; any scaling/encoding is fit only inside each training window. This mirrors live operation and removes look-ahead.

## 3. Results

60-day test set (2026-04-30 → 06-28; 1,440 hours, 136 negative-price hours):

| Model | MAE | RMSE | Neg-price sign acc. |
|---|---|---|---|
| Seasonal naive | 36.40 | 64.73 | 0.581 |
| Linear baseline | 31.28 | 48.89 | 0.853 |
| **LightGBM (point)** | **15.91** | **30.85** | 0.787 |
| LightGBM q50 | 14.17 | 33.87 | 0.860 |

LightGBM cuts MAE by **49.1%** and RMSE by **36.9%** versus the best baseline. The median model (q50) has the lowest MAE and the best negative-price sign accuracy — a more robust objective under the asymmetric spikes — while the point model has the lowest RMSE. **`submission.csv` uses the RMSE-optimal point forecast** (stated in the file header); q50 is the choice if MAE/robustness is preferred.

**Drivers.** Feature importance ranks **residual load first**, then price lags/rolling stats, then wind forecast; calendar terms are minor because the lags already encode the daily/weekly shape. Per-hour MAE shows LightGBM below both baselines at every delivery hour, with the largest edge at solar-driven midday (h11–16) and the evening peak (h19–21).

**Band calibration.** Raw LightGBM quantiles were over-confident — the nominal 80% band covered only **61%**, with actuals piercing q90 on spike days. I applied **conformalized quantile regression (CQR)** over a rolling recent calibration window. Comparing variants:

| Band | 80% coverage | Pinball@0.1 | Pinball@0.9 |
|---|---|---|---|
| Raw quantiles | 0.609 | 3.62 | 4.20 |
| Symmetric CQR | 0.790 | 3.99 | 3.42 |
| **Asymmetric CQR (chosen)** | **0.838** | **3.62** | **3.22** |

Asymmetric (per-side) CQR concentrates all widening on the upper tail (≈ +8.4 €/MWh) and leaves the lower edge alone (≈ 0), recovering the lower-tail pinball that symmetric calibration had degraded. This matches the physics: power prices have a floored, renewables-driven downside and an explosive, scarcity-driven upside, so the tails are genuinely asymmetric and symmetric bands waste width on the wrong side.

## 4. Prompt curve translation

Hourly forecasts are aggregated into **baseload** (mean of all 24 hours) and **peak** (mean of 08:00–20:00), rolled forward to next-week and next-month delivery, with the calibrated bands attached as a fair-value range (example output, €/MWh):

| Block | Fair low | Fair value | Fair high | Band width |
|---|---|---|---|---|
| Next-week baseload | 92.27 | 113.64 | 155.63 | 63.36 |
| Next-week peak | 58.49 | 80.29 | 111.74 | 53.25 |
| Next-month baseload | 74.98 | 94.03 | 121.75 | 46.76 |
| Next-month peak | 54.44 | 75.65 | 98.58 | 44.14 |

The **peak–baseload spread is negative** (−33.35 next-week, −18.38 next-month). This is a genuine fundamentals signal, not an artefact: German summer solar craters weekday midday prices while evenings spike, so the peak window averages below baseload — the solar "duck curve," captured directly from residual load.

**Signal.** Compare a forward quote to the fair-value band. Forward above `fair_high` → lean short; below `fair_low` → lean long; inside the band → stand aside. Position size = (distance beyond the band) / (band width), clipped to [0, 1] — **inverse-band-width sizing**, so a tighter (more confident) band yields a larger position for the same overshoot. Worked example: next-month baseload band [75, 122]; a forward at 151.75 sits 30.0 beyond the band → short, size 0.64; the same +20 overshoot on next-month peak (narrower band, width 44.1) → size 0.45. At an illustrative +5% risk-premium forward, all four blocks are NEUTRAL — the forward sits inside the band — which is the correct discipline.

**Invalidation** is data-driven: when recent-7-day MAE divided by full-period MAE exceeds 1.50, the bands are flagged as understating risk and signals are suppressed. It is **currently triggered** (ratio 1.79) — last week's spike regime pushed realized baseload (137.1) above the model's fair value, and the logic correctly stands the desk down. Other invalidators: large wind/load forecast revisions, gas/carbon (EUA) price shocks the fundamentals don't capture, and major plant or interconnector outages.

## 5. AI-accelerated workflow

The data-QA layer is generated programmatically by an LLM (Anthropic API, `claude-sonnet-4-6`). Given the table schema, ~20 sample rows, and summary statistics, the model returns a **JSON list of validation rules** (`{name, column, type, params, severity}`); the pipeline parses and executes them. This replaces hand-authoring the rule set and is built to be auditable and safe:

- **Sandboxed execution:** custom rules run through `pandas.eval` (column arithmetic only) — the LLM's output can never execute arbitrary code.
- **Provenance:** every QA section records whether its rules came from the model (`llm`) or the deterministic fallback (`fallback:<reason>`), so the report is honest about its source.
- **Logging:** each call is written to `logs/llm/<timestamp>.json` (prompt, raw response, parsed rules, errors).
- **Failure modes handled:** malformed/non-JSON output retries once, then falls back to a hard-coded default rule set; API and empty-response errors are caught — the pipeline never crashes on LLM misbehaviour.
- **Secrets:** API keys are read from environment variables only; `.env` is git-ignored.

## 6. Limitations

- The price forecast inherits the TSO input-forecast error: if tomorrow's published wind or load forecast is wrong, the price prediction inherits that error. A desk would build proprietary weather-driven forecasts to beat the public numbers.
- CQR delivers *marginal* coverage; extreme spike hours can still be under-covered. Tail risk in power is genuinely hard, and the invalidation flag is the safeguard.
- A forward is not equal to expected spot — it carries a **risk premium**. The model is the expected-spot anchor; a forward's deviation from it mixes premium and genuine mispricing, and the trade is a view on which dominates.
- Scope is a single market with public fundamentals only; cross-border flows, fuel (gas) and carbon (EUA) features are natural extensions.

## 7. Reproducibility

The repository ships with a README (setup + run), `requirements.txt`, environment-variable configuration, the data-QA report, four figures, the AI component (prompts + code + logged outputs), and `submission.csv` (out-of-sample predictions over the stated walk-forward window: 2026-04-29 22:00 → 2026-06-28 21:00 UTC). The walk-forward is deterministic given the cached ENTSO-E pulls.
