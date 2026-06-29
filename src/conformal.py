"""Conformalized Quantile Regression (CQR) for the DE_LU band quantiles.

The raw LightGBM 0.1/0.9 quantiles under-cover (empirical ~0.61 vs nominal 0.80):
they are too narrow in the upper tail and miss price spikes. CQR (Romano, Patterson &
Candès, 2019) fixes this with a finite-sample, distribution-free correction — widen
the band by the empirical quantile of its own conformity scores on a calibration set.

Time-series-correct version (no random splits, CLAUDE.md trap #3):

  * We first run the expanding walk-forward over TEST_DAYS + CAL_WINDOW_DAYS trailing
    days, so every official test day has CAL_WINDOW_DAYS of *out-of-sample* band
    predictions immediately preceding it.
  * For each test day D, the calibration set is the most recent CAL_WINDOW_DAYS of OOS
    predictions strictly before D (a rolling, online window — never future data).
  * Conformity score per calibration hour:  E = max(q10 - y, y - q90)
      - E > 0  when y falls outside [q10, q90] (band too narrow there)
      - E < 0  when y is comfortably inside (band has slack)
  * Widen by q_hat = the (1-alpha)(1+1/n) empirical quantile of E (finite-sample
    correction), giving the calibrated band [q10 - q_hat, q90 + q_hat]. With
    alpha = 0.2 this targets 80% coverage.

Only the band edges (q10/q90) are calibrated; q50 (the median forecast) is untouched.

Run:
    python -m src.conformal                 # uses cached 90-day walk-forward if present
    python -m src.conformal --refresh       # force re-run the walk-forward
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .features import build_features
from .models import interval_coverage, pinball_loss
from .validate import MARKET_TZ, walk_forward

ROOT = Path(__file__).resolve().parents[1]
TEST_DAYS = 60
CAL_WINDOW_DAYS = 30
ALPHA = 0.20  # total miscoverage -> 80% central band

WF90_PATH = ROOT / "data" / "raw" / "walkforward_preds_90d.pkl"
CALIB_PATH = ROOT / "data" / "raw" / "calibrated_preds.pkl"
FIG_DIR = ROOT / "outputs" / "figures"


# --------------------------------------------------------------------------- #
# CQR core
# --------------------------------------------------------------------------- #
def _conformal_quantile(E: np.ndarray, cov_level: float) -> float:
    """Finite-sample conformal quantile of scores E at coverage `cov_level`.
    Uses the standard (1+1/n) split-conformal inflation; clamps the level to 1."""
    n = len(E)
    level = min(1.0, np.ceil((n + 1) * cov_level) / n)
    return float(np.quantile(E, level, method="higher"))


def symmetric_qhats(cal: pd.DataFrame, alpha: float) -> tuple[float, float]:
    """Symmetric CQR: one q_hat from the two-sided score E = max(q10-y, y-q90),
    added to BOTH edges. Coverage = P(E <= q_hat) = 1-alpha exactly."""
    y = cal["actual"].to_numpy()
    lo, hi = cal["q10"].to_numpy(), cal["q90"].to_numpy()
    E = np.maximum(lo - y, y - hi)
    qhat = _conformal_quantile(E, 1 - alpha)
    return qhat, qhat


def asymmetric_qhats(cal: pd.DataFrame, alpha: float, split: bool) -> tuple[float, float]:
    """Asymmetric CQR: separate one-sided scores per edge,
        E_low  = max(q10 - y, 0)   -> widens the lower edge
        E_high = max(y - q90, 0)   -> widens the upper edge
    Each calibrated at its own coverage level.

    The per-side level is the crux:
      * split=True  -> 1 - alpha/2 per side. The miscoverage budget alpha is split
        evenly, so total central coverage stays ~1-alpha. THIS is what recovers the
        lower-edge slack while holding coverage.
      * split=False -> 1 - alpha per side (the literal "(1-alpha) quantile of each").
        Each edge is allowed alpha miscoverage, so total miscoverage ~2*alpha and
        coverage collapses toward 1-2*alpha (~0.60-0.70). Kept only to demonstrate
        why the budget must be split.
    """
    y = cal["actual"].to_numpy()
    lo, hi = cal["q10"].to_numpy(), cal["q90"].to_numpy()
    e_low = np.clip(lo - y, 0, None)
    e_high = np.clip(y - hi, 0, None)
    side_cov = (1 - alpha / 2) if split else (1 - alpha)
    return _conformal_quantile(e_low, side_cov), _conformal_quantile(e_high, side_cov)


def apply_cqr(preds_all: pd.DataFrame, mode: str = "asym_split",
              test_days: int = TEST_DAYS, cal_window_days: int = CAL_WINDOW_DAYS,
              alpha: float = ALPHA) -> pd.DataFrame:
    """Online CQR over the official test days. `mode` selects the calibration scheme:
    'symmetric', 'asym_literal' (1-alpha per side), or 'asym_split' (1-alpha/2 per side).

    Returns the test-day rows with the raw band (q10/q90), the calibrated band
    (q10_cal/q90_cal), and the per-day q_hat_low / q_hat_high actually applied."""
    local_date = pd.Series(preds_all.index.tz_convert(MARKET_TZ).date, index=preds_all.index)
    all_days = sorted(pd.unique(local_date))
    test_day_list = all_days[-test_days:]

    frames = []
    for d in test_day_list:
        prior_days = [x for x in all_days if x < d][-cal_window_days:]
        cal = preds_all[local_date.isin(prior_days).to_numpy()]
        if mode == "symmetric":
            qhl, qhh = symmetric_qhats(cal, alpha)
        elif mode == "asym_literal":
            qhl, qhh = asymmetric_qhats(cal, alpha, split=False)
        elif mode == "asym_split":
            qhl, qhh = asymmetric_qhats(cal, alpha, split=True)
        else:
            raise ValueError(f"unknown CQR mode '{mode}'")

        day = preds_all[(local_date == d).to_numpy()].copy()
        day["q_hat_low"] = qhl
        day["q_hat_high"] = qhh
        day["q10_cal"] = day["q10"] - qhl
        day["q90_cal"] = day["q90"] + qhh
        frames.append(day)

    return pd.concat(frames).sort_index()


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def variant_metrics(calib: pd.DataFrame) -> dict:
    y = calib["actual"].to_numpy()
    return {
        "coverage": interval_coverage(y, calib["q10_cal"], calib["q90_cal"]),
        "mean_width": float((calib["q90_cal"] - calib["q10_cal"]).mean()),
        "pinball10": pinball_loss(y, calib["q10_cal"], 0.1),
        "pinball90": pinball_loss(y, calib["q90_cal"], 0.9),
        "qhat_low": float(calib["q_hat_low"].mean()),
        "qhat_high": float(calib["q_hat_high"].mean()),
    }


def raw_metrics(preds: pd.DataFrame, test_days: int = TEST_DAYS) -> dict:
    local_date = pd.Series(preds.index.tz_convert(MARKET_TZ).date, index=preds.index)
    test_day_list = sorted(pd.unique(local_date))[-test_days:]
    sub = preds[local_date.isin(test_day_list).to_numpy()]
    y = sub["actual"].to_numpy()
    return {
        "coverage": interval_coverage(y, sub["q10"], sub["q90"]),
        "mean_width": float((sub["q90"] - sub["q10"]).mean()),
        "pinball10": pinball_loss(y, sub["q10"], 0.1),
        "pinball90": pinball_loss(y, sub["q90"], 0.9),
        "qhat_low": 0.0, "qhat_high": 0.0,
    }


def print_comparison(rows: dict, nominal: float, n_obs: int) -> None:
    print("\n" + "=" * 84)
    print("CQR CALIBRATION — 80% band on the 60-day test set (1,440 hours)")
    print("=" * 84)
    print(f"Nominal coverage {nominal:.2f} | rolling {CAL_WINDOW_DAYS}-day calibration "
          f"window (time-ordered)\n")
    print(f"{'Variant':<26}{'Coverage':>10}{'Width':>9}{'Pinball@.1':>12}"
          f"{'Pinball@.9':>12}{'qhat_lo':>9}{'qhat_hi':>9}")
    print("-" * 84)
    for name, m in rows.items():
        print(f"{name:<26}{m['coverage']:>10.3f}{m['mean_width']:>9.2f}"
              f"{m['pinball10']:>12.3f}{m['pinball90']:>12.3f}"
              f"{m['qhat_low']:>9.2f}{m['qhat_high']:>9.2f}")
    print("=" * 84)


def make_figure(calib: pd.DataFrame, fig_dir: Path = FIG_DIR) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    c = calib.copy()
    c.index = c.index.tz_convert(MARKET_TZ)
    last7 = c[c.index >= c.index.max() - pd.Timedelta(days=7)]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(last7.index, last7["q10_cal"], last7["q90_cal"],
                    color="tab:blue", alpha=0.22, label="Calibrated q10–q90 (CQR)")
    ax.plot(last7.index, last7["q10"], color="tab:red", lw=0.9, ls="--", label="Raw q10")
    ax.plot(last7.index, last7["q90"], color="tab:red", lw=0.9, ls="--", label="Raw q90")
    ax.plot(last7.index, last7["q50"], color="tab:blue", lw=1.2, label="q50 (median)")
    ax.plot(last7.index, last7["actual"], color="black", lw=1.6, label="Actual")
    ax.set_title("Calibrated (CQR) vs raw quantile bands — last 7 test days, DE_LU")
    ax.set_ylabel("EUR/MWh")
    ax.legend(ncol=3, fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.tight_layout()
    out = fig_dir / "quantile_bands_calibrated.png"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def get_wf90(refresh: bool = False) -> pd.DataFrame:
    """Walk-forward OOS predictions over TEST_DAYS + CAL_WINDOW_DAYS trailing days.
    Cached so CQR re-runs are instant."""
    if WF90_PATH.exists() and not refresh:
        print(f"Loading cached walk-forward predictions: {WF90_PATH.name}")
        return pd.read_pickle(WF90_PATH)

    total = TEST_DAYS + CAL_WINDOW_DAYS
    print(f"Running expanding walk-forward over {total} days "
          f"({TEST_DAYS} test + {CAL_WINDOW_DAYS} calibration buffer)...")
    feats = build_features(pd.read_pickle(ROOT / "data" / "raw" / "dataset.pkl"))
    preds, _ = walk_forward(feats, test_days=total, refit_every=1)
    WF90_PATH.parent.mkdir(parents=True, exist_ok=True)
    preds.to_pickle(WF90_PATH)
    return preds


PRODUCTION_MODE = "asym_split"  # the variant written to disk for the curve slice


def main():
    ap = argparse.ArgumentParser(description="CQR calibration of the DE_LU band quantiles.")
    ap.add_argument("--refresh", action="store_true", help="Force re-run the walk-forward.")
    args = ap.parse_args()

    preds_all = get_wf90(refresh=args.refresh)

    # Compare all calibration schemes on the same 60-day test set.
    variants = {
        "raw (no calibration)": raw_metrics(preds_all),
        "symmetric": variant_metrics(apply_cqr(preds_all, mode="symmetric")),
        "asym_literal (1-a/side)": variant_metrics(apply_cqr(preds_all, mode="asym_literal")),
        "asym_split (1-a/2/side)": variant_metrics(apply_cqr(preds_all, mode="asym_split")),
    }
    n_obs = len(apply_cqr(preds_all, mode=PRODUCTION_MODE))
    print_comparison(variants, nominal=1 - ALPHA, n_obs=n_obs)

    chosen = variants[f"asym_split (1-a/2/side)"]
    print(f"\nProduction band -> mode='{PRODUCTION_MODE}': coverage {chosen['coverage']:.3f}, "
          f"pinball@.1 {chosen['pinball10']:.3f}, pinball@.9 {chosen['pinball90']:.3f}.")
    print(f"Lower edge widened by {chosen['qhat_low']:.2f}, upper edge by "
          f"{chosen['qhat_high']:.2f} EUR/MWh (asymmetric — upper tail does the work).")

    # Persist the production (asymmetric-split) calibrated bands for the curve slice.
    calib = apply_cqr(preds_all, mode=PRODUCTION_MODE)
    CALIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    calib.to_pickle(CALIB_PATH)
    fig = make_figure(calib)
    print(f"\nCalibrated predictions -> {CALIB_PATH.relative_to(ROOT)}  ({len(calib):,} hours)")
    print(f"Figure                 -> {fig.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
