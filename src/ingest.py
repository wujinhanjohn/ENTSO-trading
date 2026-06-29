"""ENTSO-E ingestion for the German power market (DE_LU).

Pulls, at hourly granularity, the three day-ahead series the model is built on:

  * Day-Ahead prices           -> target `y`            (query_day_ahead_prices)
  * Day-ahead load forecast    -> driver `load_forecast`(query_load_forecast)
  * Day-ahead wind & solar     -> drivers `wind_forecast`, `solar_forecast`
                                  (query_wind_and_solar_forecast)

Design notes / correctness guardrails (see CLAUDE.md):

  * NO LEAKAGE. We pull day-ahead *forecasts* of load/wind/solar, never the
    realized/actual series. The DA auction clears ~noon D-1, so these forecasts
    are the only fundamentals available at decision time.
  * TIMEZONE / DST. entsoe-py returns Europe/Brussels-localized (tz-aware)
    indexes. We keep them tz-aware, resample to hourly, convert to UTC for the
    internal join, and store the joined frame with a UTC index. The DST sanity
    check converts back to Europe/Brussels to verify 23 hours on the spring
    transition day and 25 on the autumn one.
  * CACHING. Every raw pull is cached to disk (data/cache/*.pkl) so re-runs and
    downstream work don't re-hit the API.

Residual load (= load_forecast - wind_forecast - solar_forecast) is the headline
feature but is derived later in features.py, to keep ingestion to raw joined data.

Run:
    python -m src.ingest            # real ENTSO-E pull (needs ENTSOE_API_KEY)
    python -m src.ingest --mock     # synthetic data, no API/token needed
    python -m src.ingest --no-cache # force fresh pulls
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "ingestion.yaml"
MARKET_TZ = "Europe/Brussels"  # entsoe-py native tz for DE_LU
JOIN_TZ = "UTC"


# --------------------------------------------------------------------------- #
# Config & client
# --------------------------------------------------------------------------- #
def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_window(cfg: dict, start=None, end=None):
    """Return (start, end) as tz-aware Timestamps in the market timezone."""
    if end is None:
        end = cfg.get("end")
    if start is None:
        start = cfg.get("start")

    end_ts = pd.Timestamp(end, tz=MARKET_TZ) if end else pd.Timestamp.now(tz=MARKET_TZ).normalize()
    if start:
        start_ts = pd.Timestamp(start, tz=MARKET_TZ)
    else:
        years = int(cfg.get("years", 2))
        start_ts = (end_ts - pd.DateOffset(years=years)).normalize()
    return start_ts, end_ts


def get_client():
    """Build an EntsoePandasClient from ENTSOE_API_KEY (loaded from .env)."""
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("ENTSOE_API_KEY")
    if not api_key or api_key == "your_entsoe_token_here":
        raise RuntimeError(
            "ENTSOE_API_KEY is not set. Copy .env.example to .env and paste your "
            "token, or run with --mock to use synthetic data."
        )
    from entsoe import EntsoePandasClient  # imported lazily so --mock needs no install

    return EntsoePandasClient(api_key=api_key)


# --------------------------------------------------------------------------- #
# Caching
# --------------------------------------------------------------------------- #
def _cache_path(cfg: dict, name: str, country: str, start: pd.Timestamp, end: pd.Timestamp) -> Path:
    cache_dir = ROOT / cfg.get("cache_dir", "data/cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{name}_{country}_{start.date()}_{end.date()}"
    return cache_dir / f"{tag}.pkl"


def _cached(cfg, name, country, start, end, fetch_fn, use_cache=True):
    """Return a cached pull if present, else fetch, cache, and return it."""
    path = _cache_path(cfg, name, country, start, end)
    if use_cache and path.exists():
        print(f"  [cache] {name}: loaded {path.name}")
        return pd.read_pickle(path)
    print(f"  [api]   {name}: fetching {start.date()} -> {end.date()} ...")
    obj = fetch_fn()
    obj.to_pickle(path)
    print(f"  [cache] {name}: wrote {path.name}")
    return obj


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _to_hourly(obj, agg="mean"):
    """Resample a tz-aware Series/DataFrame to hourly. DE_LU day-ahead series can
    arrive at 15-min resolution; resampling to 'h' is DST-safe on tz-aware data."""
    if obj.index.tz is None:
        obj = obj.tz_localize(MARKET_TZ)
    return getattr(obj.resample("h"), agg)()


def _pick_column(df: pd.DataFrame, *candidates) -> pd.Series:
    """Case-insensitive column pick from an entsoe-py DataFrame."""
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return df[lower[cand.lower()]]
    raise KeyError(f"None of {candidates} found in columns {list(df.columns)}")


# --------------------------------------------------------------------------- #
# Individual pulls (each returns an hourly, tz-aware, market-tz object)
# --------------------------------------------------------------------------- #
def pull_day_ahead_prices(client, country, start, end) -> pd.Series:
    s = client.query_day_ahead_prices(country, start=start, end=end)
    s = _to_hourly(pd.Series(s))
    return s.rename("price")


def pull_load_forecast(client, country, start, end) -> pd.Series:
    df = client.query_load_forecast(country, start=start, end=end)
    s = _pick_column(df, "Forecasted Load") if isinstance(df, pd.DataFrame) else pd.Series(df)
    return _to_hourly(s).rename("load_forecast")


def pull_wind_solar_forecast(client, country, start, end) -> pd.DataFrame:
    df = client.query_wind_and_solar_forecast(country, start=start, end=end)
    df = _to_hourly(df)
    # Sum the wind components (onshore + offshore where present); keep solar separate.
    wind_cols = [c for c in df.columns if "wind" in c.lower()]
    solar_cols = [c for c in df.columns if "solar" in c.lower()]
    out = pd.DataFrame(index=df.index)
    out["wind_forecast"] = df[wind_cols].sum(axis=1) if wind_cols else 0.0
    out["solar_forecast"] = df[solar_cols].sum(axis=1) if solar_cols else 0.0
    return out


# --------------------------------------------------------------------------- #
# Mock data (for building/testing without an API token)
# --------------------------------------------------------------------------- #
def generate_mock_data(start: pd.Timestamp, end: pd.Timestamp, seed: int = 42):
    """Synthetic DE_LU-shaped day-ahead series on a real Europe/Brussels hourly
    index. pandas date_range with a tz-aware range yields 23 hours on the spring
    DST day and 25 on the autumn one, so this exercises the same DST paths as the
    live data. Values are plausible but NOT real."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, end=end, freq="h", tz=MARKET_TZ, inclusive="left")

    hour = idx.hour.to_numpy()
    dow = idx.dayofweek.to_numpy()
    doy = idx.dayofyear.to_numpy()

    # Solar: bell around midday, zero at night, seasonal amplitude (summer peak).
    seasonal_solar = 0.5 + 0.5 * np.cos((doy - 172) / 365.25 * 2 * np.pi)  # ~1 at summer
    daylight = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None)
    solar = 30000 * seasonal_solar * daylight * (0.8 + 0.4 * rng.random(len(idx)))

    # Wind: higher in winter, smooth random walk for persistence.
    seasonal_wind = 0.6 + 0.4 * np.cos((doy - 15) / 365.25 * 2 * np.pi)  # ~1 in winter
    walk = np.cumsum(rng.normal(0, 0.05, len(idx)))
    walk = (walk - walk.min()) / (np.ptp(walk) + 1e-9)
    wind = 40000 * seasonal_wind * (0.2 + 0.6 * walk)

    # Load: weekday + daily double-peak shape, lower on weekends, winter heating.
    daily = 0.75 + 0.25 * np.sin((hour - 7) / 24 * 2 * np.pi) + 0.15 * (
        (hour >= 18) & (hour <= 21)
    )
    weekend = np.where(dow >= 5, 0.85, 1.0)
    seasonal_load = 1.0 + 0.1 * np.cos((doy - 15) / 365.25 * 2 * np.pi)
    load = 60000 * daily * weekend * seasonal_load * (0.97 + 0.06 * rng.random(len(idx)))

    # Price driven by residual load (merit order) + noise, with spikes & negatives.
    residual = load - wind - solar
    price = 0.0015 * (residual - 20000) + 10 * np.sin((hour - 8) / 24 * 2 * np.pi)
    price += rng.normal(0, 8, len(idx))
    spike = rng.random(len(idx)) < 0.004
    price += spike * rng.uniform(100, 400, len(idx))  # occasional scarcity spikes

    prices = pd.Series(price, index=idx, name="price")
    load_fc = pd.Series(load, index=idx, name="load_forecast")
    ws = pd.DataFrame(
        {"wind_forecast": wind, "solar_forecast": solar}, index=idx
    )
    return prices, load_fc, ws


# --------------------------------------------------------------------------- #
# Build / join
# --------------------------------------------------------------------------- #
def build_dataset(cfg, start, end, country="DE_LU", mock=False, use_cache=True) -> pd.DataFrame:
    """Pull the three series and join them onto the hourly DA price index (UTC)."""
    if mock:
        print("Generating MOCK data (no API call).")
        prices, load_fc, ws = generate_mock_data(start, end)
    else:
        client = get_client()
        print(f"Pulling DE_LU ({country}) from ENTSO-E: {start.date()} -> {end.date()}")
        prices = _cached(cfg, "da_prices", country, start, end,
                         lambda: pull_day_ahead_prices(client, country, start, end), use_cache)
        load_fc = _cached(cfg, "load_forecast", country, start, end,
                          lambda: pull_load_forecast(client, country, start, end), use_cache)
        ws = _cached(cfg, "wind_solar_forecast", country, start, end,
                     lambda: pull_wind_solar_forecast(client, country, start, end), use_cache)

    # Convert each to UTC and join on the price index (the auction grid is `y`).
    prices = prices.tz_convert(JOIN_TZ)
    load_fc = load_fc.tz_convert(JOIN_TZ)
    ws = ws.tz_convert(JOIN_TZ)

    df = pd.DataFrame(prices).join([load_fc, ws], how="left")
    df = df.sort_index()

    # End is EXCLUSIVE. entsoe-py includes the `end` boundary instant, which adds a
    # lone 00:00 row for the end date and creates a 1-row "day" that (correctly)
    # trips the DST assertion. Dropping it mirrors the mock path's inclusive="left"
    # and keeps every calendar day whole (interior DST 23/25 days are untouched).
    df = df[df.index < end.tz_convert(JOIN_TZ)]
    return df


# --------------------------------------------------------------------------- #
# Sanity / DST check (step 4)
# --------------------------------------------------------------------------- #
def dst_transition_days(df: pd.DataFrame, market_tz=MARKET_TZ) -> pd.Series:
    """Rows-per-calendar-day in the *market* timezone. Normal days = 24,
    spring-forward day = 23, autumn fall-back day = 25."""
    local_dates = df.index.tz_convert(market_tz).date
    return pd.Series(local_dates).value_counts().sort_index()

def sanity_check(df: pd.DataFrame, market_tz=MARKET_TZ) -> None:
    print("\n" + "=" * 64)
    print("INGESTION SANITY CHECK")
    print("=" * 64)

    local_idx = df.index.tz_convert(market_tz)
    print(f"Columns           : {list(df.columns)}")
    print(f"Index timezone    : {df.index.tz}  (stored)  /  {market_tz} (market)")
    print(f"Date range (mkt)  : {local_idx.min()}  ->  {local_idx.max()}")
    print(f"Total rows        : {len(df):,}")
    print(f"Duplicated index  : {int(df.index.duplicated().sum())}")
    print(f"Monotonic index   : {df.index.is_monotonic_increasing}")

    # Missingness per column
    print("\nMissing values per column:")
    for col in df.columns:
        n = int(df[col].isna().sum())
        print(f"  {col:<16}: {n:,} ({100 * n / len(df):.2f}%)")

    # Per-day row counts -> isolate DST transition days
    counts = dst_transition_days(df, market_tz)
    abnormal = counts[counts != 24]
    spring = abnormal[abnormal == 23]
    autumn = abnormal[abnormal == 25]

    print(f"\nDays in sample            : {len(counts)}")
    print(f"Normal 24-hour days       : {int((counts == 24).sum())}")
    print(f"Spring DST days (23 rows) : {len(spring)}")
    print(f"Autumn DST days (25 rows) : {len(autumn)}")

    if len(abnormal):
        print("\nDST transition days (market tz, date -> rows):")
        for d, c in abnormal.items():
            kind = "spring-forward (23)" if c == 23 else "autumn fall-back (25)" if c == 25 else "UNEXPECTED"
            print(f"  {d}  -> {c:>2} rows   [{kind}]")

    # Assertions: every day must be 24, or a valid 23/25 DST transition.
    unexpected = abnormal[~abnormal.isin([23, 25])]
    assert unexpected.empty, (
        f"Unexpected per-day row counts (not 24/23/25): "
        f"{unexpected.to_dict()} — timezone handling is wrong."
    )
    print("\nOK: every day has 24 rows, or 23/25 on a DST transition day.")
    print("=" * 64)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Ingest DE_LU day-ahead data from ENTSO-E.")
    ap.add_argument("--mock", action="store_true", help="Use synthetic data (no token needed).")
    ap.add_argument("--no-cache", action="store_true", help="Force fresh API pulls.")
    ap.add_argument("--start", default=None, help="Start date YYYY-MM-DD (market tz).")
    ap.add_argument("--end", default=None, help="End date YYYY-MM-DD (market tz).")
    ap.add_argument("--out", default="data/raw/dataset.pkl", help="Where to write joined dataset.")
    args = ap.parse_args()

    cfg = load_config()
    start, end = resolve_window(cfg, args.start, args.end)

    df = build_dataset(cfg, start, end, mock=args.mock, use_cache=not args.no_cache)
    sanity_check(df)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out_path)
    print(f"\nJoined dataset written to {out_path.relative_to(ROOT)}  shape={df.shape}")
    print("\nHead:")
    print(df.head())


if __name__ == "__main__":
    main()
