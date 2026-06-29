# European Power Fair Value — Germany (DE_LU)

A prototype that produces a **daily fair-value view for the German power market**,
grounded in fundamentals (load, wind, solar → residual load), and translates a
next-day **hourly Day-Ahead** price forecast into a **prompt forward curve** view
(baseload / peak) with a tradable signal and explicit invalidation logic.

> Recruitment case study. Graded on correctness, rigor, trading relevance,
> engineering quality, and programmatic use of AI. See `CLAUDE.md` for the full spec.

## Status

- [x] ENTSO-E ingestion (`src/ingest.py`) — DA prices + load/wind/solar **forecasts**
- [x] Deterministic QA + DST assertions (`src/qa.py`)
- [x] LLM-proposed QA rules (`src/ai/qa_rules.py`)
- [x] Features (`src/features.py`) — residual load is the headline feature
- [x] Baselines + GBM + quantile model (`src/models.py`)
- [x] Walk-forward validation + metrics (`src/validate.py`)
- [x] Conformal band calibration / CQR (`src/conformal.py`)
- [x] Curve translation + signal + `submission.csv` (`src/curve.py`)
- [x] Write-up (`report/writeup.md`)

## Setup

```bash
python3 -m venv .venv          # macOS ships only `python3`; the venv provides `python`
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# then edit .env and paste your tokens:
#   ENTSOE_API_KEY=...      (from transparency.entsoe.eu — see below)
#   ANTHROPIC_API_KEY=...   (for the AI QA component)
```

### Getting an ENTSO-E API token

1. Register a free account at <https://transparency.entsoe.eu/>.
2. Confirm your email, then email **transparency@entsoe.eu** with subject
   *"Restful API access"* from your registered address to request API access.
   Activation can take up to a few business days — **do this first.**
3. Once granted, log in → hover your account name (top right) → **Account Settings**
   → **Web Api Security Token** → **Generate a new token**.
4. Paste it into `.env` as `ENTSOE_API_KEY=...` (do not commit `.env`; it is git-ignored).

## Data sources

All data is pulled from the **ENTSO-E Transparency Platform** REST API, hourly, for
bidding zone **DE_LU** (`10Y1001A1001A82H`), via the `entsoe-py` client.

- Platform: <https://transparency.entsoe.eu/>
- API documentation: <https://transparency.entsoe.eu/content/static_content/Static%20content/web%20api/Guide.html>

| Series | `entsoe-py` call | ENTSO-E doc type |
|---|---|---|
| Day-Ahead prices (€/MWh) — forecast target | `query_day_ahead_prices` | A44 |
| Day-ahead **load forecast** (MW) | `query_load_forecast` | A65 |
| Day-ahead **wind & solar forecast** (MW) | `query_wind_and_solar_forecast` | A69 |

Load, wind and solar are taken as **day-ahead forecasts** (published before the noon
D-1 auction gate), never realized actuals — using actuals would leak post-auction
information into the price model. `residual_load = load − wind − solar` is derived from
these and is the headline feature.

## Run

Run the stages in order (each writes its artifacts and prints a summary). The first
`ingest` call hits the ENTSO-E API (~2 years, a few minutes) and caches to
`data/cache/`; subsequent runs reuse the cache.

```bash
python -m src.ingest        # DA prices + load/wind/solar forecasts -> data/raw/dataset.pkl (cached)
python -m src.qa            # deterministic QA + DST assertions      -> outputs/qa_report.md
python -m src.ai.qa_rules   # LLM proposes QA rules, code runs them   -> appends to qa_report.md, logs/llm/
python -m src.features      # residual load + calendar + leakage-safe lags -> data/raw/features.pkl
python -m src.validate      # expanding-window walk-forward (~9 min)  -> outputs/metrics.md, 4 figures
python -m src.conformal     # CQR band calibration                    -> data/raw/calibrated_preds.pkl, figure
python -m src.curve         # baseload/peak fair value + signal       -> outputs/submission.csv
```

Notes:
- `src.validate` retrains the models for each test day; it exits non-zero if the GBM
  fails to beat the baselines. For a quick check use `--test-days 5`.
- `src.conformal` reuses a cached 90-day walk-forward; pass `--refresh` to regenerate it.
- `python -m src.ingest --mock` runs the whole pipeline on synthetic data with **no API
  token** (development only — not used for the submitted results).

## Key correctness guardrails

1. **No leakage** — the DA auction clears ~noon D-1, so we only use day-ahead
   **forecasts** of load/wind/solar, never realized/actual values.
2. **DST / timezone** — series are kept tz-aware; the spring DST day has 23 hours,
   autumn 25. Ingestion asserts row counts per day and reports transition days.
3. **Validation** — expanding-window walk-forward (no random k-fold); scalers fit
   only on the training window inside each fold. (Added later.)

## Repo layout

```
config/ingestion.yaml   # pull window, cache paths, timezones
src/ingest.py           # ENTSO-E pulls, cached to disk, joined hourly
src/qa.py               # deterministic QA + DST assertions
src/features.py         # feature engineering (residual load etc.)
src/models.py           # baselines + GBM + quantile models
src/validate.py         # walk-forward CV + metrics + figures
src/conformal.py        # CQR band calibration (asymmetric, time-ordered)
src/curve.py            # DA -> baseload/peak, bands, signal, submission.csv
src/ai/qa_rules.py      # LLM proposes QA rules; runner executes
src/ai/commentary.py    # (stretch) drivers commentary from computed numbers
outputs/                # figures, qa_report.md, metrics.md, submission.csv
logs/llm/               # logged LLM prompts/outputs (sample committed; rest git-ignored)
report/writeup.md       # 1-3 page deliverable
```
