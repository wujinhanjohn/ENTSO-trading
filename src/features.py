"""Feature engineering for the DE_LU day-ahead price model.

Headline feature: **residual load = load_forecast - wind_forecast - solar_forecast**
— the single most predictive fundamental for power price (it's what thermal plants
must cover, so it sets the marginal unit in the merit order).

NO-LEAKAGE CONTRACT (see CLAUDE.md trap #1). The DA auction clears ~noon D-1, so a
feature for delivery hour h may only use information available before that auction:
  * load/wind/solar are DAY-AHEAD FORECASTS (already leakage-safe by construction).
  * price-derived features use only PAST prices — lag-1d / lag-7d same-hour, and
    rolling stats computed on a shifted series so the current (unknown) price is
    never included.
  * calendar features are deterministic.

TIMEZONE (trap #2). The index is tz-aware UTC and continuous hourly, so shifting by
24 / 168 rows is DST-safe (no missing/duplicated steps in UTC). Calendar features,
however, are derived from the *market* local time (Europe/Brussels) because price
patterns follow local clock time — hour 8 CET behaves the same in summer and winter.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MARKET_TZ = "Europe/Brussels"

# Feature groups assembled by build_features (target `price` is kept separate).
FUNDAMENTAL_COLS = ["load_forecast", "wind_forecast", "solar_forecast",
                    "renewable_forecast", "residual_load"]
CALENDAR_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
                 "is_weekend", "is_holiday"]
LAG_COLS = ["price_lag_1d", "price_lag_7d", "price_roll_24h_mean", "price_roll_24h_std",
            "residual_load_lag_1d"]
FEATURE_COLS = FUNDAMENTAL_COLS + CALENDAR_COLS + LAG_COLS
TARGET = "price"


def add_fundamentals(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["renewable_forecast"] = out["wind_forecast"] + out["solar_forecast"]
    out["residual_load"] = out["load_forecast"] - out["renewable_forecast"]
    return out


def add_calendar(df: pd.DataFrame, market_tz: str = MARKET_TZ) -> pd.DataFrame:
    out = df.copy()
    local = out.index.tz_convert(market_tz)
    hour = local.hour.to_numpy()
    dow = local.dayofweek.to_numpy()
    month = local.month.to_numpy()

    # Cyclical encodings keep hour-23 adjacent to hour-0 for the linear model.
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    out["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    out["is_weekend"] = (dow >= 5).astype(int)

    try:
        import holidays
        de = holidays.country_holidays("DE", years=range(local.year.min(), local.year.max() + 1))
        out["is_holiday"] = pd.Series(local.date, index=out.index).isin(de).astype(int)
    except Exception:
        # holidays lib optional — degrade gracefully rather than break the pipeline.
        out["is_holiday"] = 0
    return out


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Price/residual lag and rolling features. All use only PAST values."""
    out = df.copy()
    out["price_lag_1d"] = out[TARGET].shift(24)    # same hour, 1 day ago
    out["price_lag_7d"] = out[TARGET].shift(168)   # same hour, 7 days ago (weekly cycle)

    # Rolling stats over the prior 24h. shift(1) excludes the current hour so the
    # label price never leaks into its own feature.
    past = out[TARGET].shift(1)
    out["price_roll_24h_mean"] = past.rolling(24, min_periods=24).mean()
    out["price_roll_24h_std"] = past.rolling(24, min_periods=24).std()

    out["residual_load_lag_1d"] = out["residual_load"].shift(24)
    return out


def build_features(df: pd.DataFrame, dropna: bool = True) -> pd.DataFrame:
    """Return a frame with TARGET + FEATURE_COLS. With dropna, the lag/rolling
    warm-up rows (first 7 days) are removed so every returned row is fully featured."""
    out = add_fundamentals(df)
    out = add_calendar(out)
    out = add_lags(out)
    cols = [TARGET] + FEATURE_COLS
    out = out[cols]
    if dropna:
        out = out.dropna()
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Build features for the DE_LU dataset.")
    ap.add_argument("--in", dest="inp", default=str(ROOT / "data" / "raw" / "dataset.pkl"))
    ap.add_argument("--out", dest="out", default=str(ROOT / "data" / "raw" / "features.pkl"))
    args = ap.parse_args()

    df = pd.read_pickle(args.inp)
    feats = build_features(df)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    feats.to_pickle(args.out)

    print(f"Built features: {feats.shape[0]:,} rows x {feats.shape[1]} cols "
          f"({len(FEATURE_COLS)} features + target)")
    print(f"  Feature columns: {FEATURE_COLS}")
    print(f"  Rows dropped to warm up lags: {len(df) - len(feats):,}")
    print(f"  Range: {feats.index.min()} -> {feats.index.max()}")
    print(f"\nResidual load (headline feature) stats [MW]:")
    print(feats["residual_load"].describe().round(0).to_string())
    print(f"\nWritten to {Path(args.out).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
