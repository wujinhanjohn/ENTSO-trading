"""Prompt-curve translation: hourly fair value -> tradable block view.

This is the trading-relevance layer. It turns the hourly day-ahead forecast
distribution (calibrated by CQR in conformal.py) into the products a power desk
actually quotes and positions in:

  * BASELOAD  — average price over every hour of the delivery period.
  * PEAK      — average over EEX peak hours (business days, 08:00-20:00 CET); the
                high-demand block that trades at a premium to baseload.

aggregated to NEXT-WEEK and NEXT-MONTH delivery blocks, each carrying a calibrated
uncertainty band (so a fair value is a range, not a point).

Tradable view (CLAUDE.md "prompt curve translation"):
  * The model's fair value is the EXPECTED-SPOT anchor. A prompt forward is NOT a pure
    spot expectation — it carries a risk premium — so we never expect them to match.
  * Signal rule: if the forward trades ABOVE fair value + the upper (q90) band, lean
    SHORT; if BELOW fair value - the lower (q10) band, lean LONG; inside the band,
    stand aside. Size by confidence = INVERSE band width (a tight band = a confident
    fair value = a bigger clip for the same mispricing).
  * Invalidation: explicit conditions under which we stand down (large wind/load
    forecast revisions, gas/carbon shocks, major outages, residual-regime change). The
    residual-regime trigger is computed from the data; the rest are operational checks.

Aggregating the band to a block: we take the block fair-value range as the mean of the
hourly calibrated edges (mean q10_cal, mean q90_cal). That is the COMONOTONIC
assumption — hourly forecast errors move together because a fundamentals miss (wind,
demand) hits many hours at once. It is deliberately conservative (wider than assuming
independent hourly errors), which is the prudent side for risk sizing.

No forward market data is used or required — forward quotes here are ILLUSTRATIVE,
constructed as fair value + a stated risk premium, purely to demonstrate the mechanics.

Run:
    python -m src.curve
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .models import mae

ROOT = Path(__file__).resolve().parents[1]
MARKET_TZ = "Europe/Brussels"
CALIB_PATH = ROOT / "data" / "raw" / "calibrated_preds.pkl"
SUBMISSION_PATH = ROOT / "outputs" / "submission.csv"

PEAK_START, PEAK_END = 8, 20          # EEX peak window: local hours [08:00, 20:00)
ILLUSTRATIVE_PREMIUM = 0.05           # forward = fair mid * (1 + premium); see module docstring
# y_pred for the submission: the headline point model (best RMSE). q50 is also available
# (lower MAE) — we state the choice explicitly in the file header and the console.
SUBMISSION_SOURCE = "LightGBM"        # point forecast, NOT the calibrated q50


# --------------------------------------------------------------------------- #
# Block aggregation
# --------------------------------------------------------------------------- #
def _peak_mask(idx: pd.DatetimeIndex) -> np.ndarray:
    """EEX peak = business days (Mon-Fri), local hour in [08:00, 20:00)."""
    local = idx.tz_convert(MARKET_TZ)
    return (local.dayofweek < 5) & (local.hour >= PEAK_START) & (local.hour < PEAK_END)


def aggregate_block(df: pd.DataFrame, product: str) -> dict:
    """Mean fair value + calibrated band over a product (baseload/peak) of `df`.
    Uses q50 for the central value and the mean of q10_cal / q90_cal for the band."""
    if product == "peak":
        df = df[_peak_mask(df.index)]
    mid = float(df["q50"].mean())
    lo = float(df["q10_cal"].mean())
    hi = float(df["q90_cal"].mean())
    return {
        "product": product,
        "n_hours": int(len(df)),
        "fair_mid": mid,
        "fair_lo": lo,
        "fair_hi": hi,
        "band_width": hi - lo,
        "realized": float(df["actual"].mean()),  # for backtest sanity only
    }


def build_blocks(calib: pd.DataFrame) -> dict:
    """Aggregate the trailing OOS forecasts into next-week and next-month blocks.

    The delivery block is PROXIED by the most recent N days of out-of-sample hourly
    forecasts (7 for next-week, 28 for next-month — a whole number of weeks so the
    weekday/weekend mix is balanced). In production you point the same aggregation at
    the actual upcoming delivery dates' fundamentals."""
    end = calib.index.max()
    blocks = {}
    for label, days in [("next-week", 7), ("next-month", 28)]:
        window = calib[calib.index > end - pd.Timedelta(days=days)]
        span = (str(window.index.tz_convert(MARKET_TZ).min().date()),
                str(window.index.tz_convert(MARKET_TZ).max().date()))
        blocks[label] = {
            "span": span,
            "baseload": aggregate_block(window, "baseload"),
            "peak": aggregate_block(window, "peak"),
        }
    return blocks


# --------------------------------------------------------------------------- #
# Signal
# --------------------------------------------------------------------------- #
def make_signal(block: dict, forward: float) -> dict:
    """Compare an (illustrative) forward to the fair-value band and size the lean.

    size = how far the forward sits BEYOND the band, expressed in band-widths:
        size = max(0, beyond_band) / band_width
    This is the 'inverse band width' confidence: for the same EUR mispricing, a tighter
    band yields a larger size. Clipped to [0, 1] as a fraction of the max clip."""
    mid, lo, hi, w = block["fair_mid"], block["fair_lo"], block["fair_hi"], block["band_width"]
    if forward > hi:
        direction, beyond = "SHORT", forward - hi
    elif forward < lo:
        direction, beyond = "LONG", lo - forward
    else:
        direction, beyond = "NEUTRAL", 0.0
    size = float(np.clip(beyond / w, 0.0, 1.0)) if w > 0 else 0.0
    return {
        "forward": forward,
        "fair_mid": mid,
        "edge_vs_mid": forward - mid,
        "band": (lo, hi),
        "band_width": w,
        "direction": direction,
        "beyond_band": beyond,
        "size_frac": size,        # fraction of max position
        "confidence_inv_width": (1.0 / w if w > 0 else float("nan")),
    }


def illustrative_forward(block: dict, premium: float = ILLUSTRATIVE_PREMIUM) -> float:
    """A stand-in prompt forward: fair-value mid lifted by a positive risk premium
    (power forwards usually sit above expected spot). Rounded to a clean tick."""
    return round(block["fair_mid"] * (1 + premium) / 0.05) * 0.05


# --------------------------------------------------------------------------- #
# Invalidation
# --------------------------------------------------------------------------- #
def residual_regime_check(calib: pd.DataFrame, recent_days: int = 7) -> dict:
    """Data-driven invalidation trigger: compare the point model's error over the most
    recent `recent_days` against the full test window. A sharp rise => the residual
    distribution has shifted (regime change) and the fair value is less trustworthy."""
    end = calib.index.max()
    recent = calib[calib.index > end - pd.Timedelta(days=recent_days)]
    full_mae = mae(calib["actual"], calib["LightGBM"])
    recent_mae = mae(recent["actual"], recent["LightGBM"])
    ratio = recent_mae / full_mae if full_mae else float("nan")
    return {
        "full_mae": full_mae,
        "recent_mae": recent_mae,
        "ratio": ratio,
        "flag": bool(ratio > 1.5),
    }


def invalidation_section(regime: dict) -> str:
    flag = ("⚠️ TRIGGERED" if regime["flag"] else "ok")
    return (
        "INVALIDATION — stand down / re-underwrite the view if:\n"
        "  1. Large wind/load forecast revisions. The fair value is built on the D-1\n"
        "     forecasts; a big intraday revision (e.g. wind forecast moves > ~5 GW vs the\n"
        "     run we priced on) invalidates the residual-load signal — re-run the model.\n"
        "  2. Gas / carbon (EUA) shocks. Our fundamentals are load/wind/solar only; they\n"
        "     do NOT carry the marginal fuel cost. A jump in TTF gas or EUA reprices the\n"
        "     thermal stack and shifts the whole curve our model can't see.\n"
        "  3. Major plant / interconnector outages. An unplanned nuclear/CCGT trip or a\n"
        "     cross-border line outage breaks the merit-order assumption behind residual\n"
        "     load. Watch ENTSO-E outage feeds.\n"
        "  4. Regime change in residuals (data-driven). Recent-7d MAE / full-window MAE = "
        f"{regime['ratio']:.2f} [{flag}]. Trigger if > 1.50: the error distribution the\n"
        "     bands were calibrated on no longer holds, so the bands understate risk."
    )


# --------------------------------------------------------------------------- #
# Submission
# --------------------------------------------------------------------------- #
def write_submission(calib: pd.DataFrame, source: str = SUBMISSION_SOURCE,
                     path: Path = SUBMISSION_PATH) -> pd.DataFrame:
    """OOS predictions for the 60-day walk-forward test window.
    id = UTC ISO-8601 hour timestamp; y_pred = the LightGBM point forecast."""
    out = pd.DataFrame({
        "id": calib.index.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "y_pred": calib[source].round(2).to_numpy(),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_report(blocks: dict, regime: dict) -> None:
    print("=" * 78)
    print("PROMPT-CURVE FAIR VALUE — DE_LU (calibrated 80% bands, EUR/MWh)")
    print("=" * 78)
    print("Forward quotes are ILLUSTRATIVE (fair mid + 5% risk premium); no market data used.\n")

    header = f"{'Block / product':<24}{'fair_lo':>9}{'fair_mid':>10}{'fair_hi':>9}{'width':>8}"
    for label, blk in blocks.items():
        print(f"{label}  (delivery proxy: {blk['span'][0]} -> {blk['span'][1]})")
        print(header)
        print("-" * 60)
        for prod in ("baseload", "peak"):
            b = blk[prod]
            print(f"  {prod:<22}{b['fair_lo']:>9.2f}{b['fair_mid']:>10.2f}"
                  f"{b['fair_hi']:>9.2f}{b['band_width']:>8.2f}")
        spread = blk["peak"]["fair_mid"] - blk["baseload"]["fair_mid"]
        print(f"  peak-baseload spread (shape): {spread:>+7.2f}\n")

    print("=" * 78)
    print("TRADABLE VIEW  (illustrative forward vs fair-value band)")
    print("=" * 78)
    print(f"{'Block / product':<22}{'forward':>9}{'fair_mid':>10}{'band [lo,hi]':>18}"
          f"{'signal':>9}{'size':>7}")
    print("-" * 75)
    for label, blk in blocks.items():
        for prod in ("baseload", "peak"):
            b = blk[prod]
            fwd = illustrative_forward(b)
            s = make_signal(b, fwd)
            band = f"[{s['band'][0]:.0f},{s['band'][1]:.0f}]"
            print(f"{label+' '+prod:<22}{fwd:>9.2f}{s['fair_mid']:>10.2f}{band:>18}"
                  f"{s['direction']:>9}{s['size_frac']:>7.2f}")
    print("\nRule: forward > fair_hi => SHORT; forward < fair_lo => LONG; else stand aside.")
    print("Size = (distance beyond band) / (band width), clipped to [0,1] = fraction of")
    print("max clip. At the +5% illustrative premium every forward sits INSIDE the 80%")
    print("band -> stand aside (correct discipline: the forward is within fair-value")
    print("uncertainty). The scenarios below show the rule firing and the sizing.\n")

    print_sizing_scenarios(blocks)

    print("=" * 78)
    print(invalidation_section(regime))
    print("=" * 78)


def print_sizing_scenarios(blocks: dict) -> None:
    """Demonstrate the signal firing + the inverse-band-width sizing, since the
    illustrative-premium forwards all land inside the (wide) bands."""
    print("Signal sizing scenarios (illustrative forwards placed beyond the band):")
    nm_base = blocks["next-month"]["baseload"]
    print(f"  next-month baseload  band=[{nm_base['fair_lo']:.0f},{nm_base['fair_hi']:.0f}]  "
          f"width={nm_base['band_width']:.1f}")
    for fwd in [nm_base["fair_hi"] + 10, nm_base["fair_hi"] + 30, nm_base["fair_lo"] - 15]:
        s = make_signal(nm_base, fwd)
        print(f"    forward {fwd:7.2f} -> {s['direction']:>7}  "
              f"beyond band {s['beyond_band']:5.1f}  size {s['size_frac']:.2f}")

    # Same EUR mispricing (+20 beyond band), two different band widths -> inverse-width.
    print("  Inverse-band-width (same +20 EUR beyond the band, different widths):")
    for label, prod in [("next-week", "baseload"), ("next-month", "peak")]:
        b = blocks[label][prod]
        s = make_signal(b, b["fair_hi"] + 20)
        print(f"    {label+' '+prod:<20} width {b['band_width']:5.1f} -> "
              f"size {s['size_frac']:.2f}  (tighter band = bigger clip)")
    print()


def main():
    ap = argparse.ArgumentParser(description="Prompt-curve fair value + signal for DE_LU.")
    ap.add_argument("--in", dest="inp", default=str(CALIB_PATH))
    args = ap.parse_args()

    calib = pd.read_pickle(args.inp)
    blocks = build_blocks(calib)
    regime = residual_regime_check(calib)
    print_report(blocks, regime)

    sub = write_submission(calib)
    print(f"\nsubmission.csv -> {SUBMISSION_PATH.relative_to(ROOT)}  "
          f"({len(sub):,} rows, y_pred = {SUBMISSION_SOURCE} point forecast)")
    print(f"  OOS window (UTC): {sub['id'].iloc[0]} -> {sub['id'].iloc[-1]}")
    print("\nsubmission.csv head:")
    print(sub.head().to_string(index=False))


if __name__ == "__main__":
    main()
