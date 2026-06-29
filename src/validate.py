"""Expanding-window walk-forward validation for the DE_LU day-ahead price models.

This is the GRADED evaluation (CLAUDE.md trap #3). The protocol mirrors how the model
would actually be used in production:

  * Walk forward one *local calendar day* at a time over the test period.
  * For test day D, TRAIN on every row strictly before D's first delivery hour, then
    PREDICT all 24 (or 23/25 on a DST day) hours of D in one shot. Roll forward.
  * Every model — including the linear baseline's StandardScaler and all LightGBM
    models — is re-fit inside each fold on the training window only. No statistic from
    the test day ever touches a fit. No random k-fold, ever.

The engineered features are leakage-safe by construction (day-ahead forecasts + price
lags from D-1/D-7 + rolling stats shifted by one hour), so a test day's feature row
only contains information known before that day's ~noon-D-1 auction.

Models compared:
  * SeasonalNaive (lag-7d)         — benchmark
  * LinearBaseline (cal + residual)— benchmark
  * LightGBM (all features)        — the improved model, must beat the benchmarks
  * LightGBM quantiles 0.1/0.5/0.9 — prediction bands for the curve slice

Outputs:
  * data/raw/walkforward_preds.pkl — per-hour predictions + actuals over the test set
  * outputs/metrics.md             — the comparison table + tail metrics
  * outputs/figures/*.png          — predicted-vs-actual, quantile bands, feature
                                     importance, MAE-by-hour

Run:
    python -m src.validate                       # default: last 60 test days, daily refit
    python -m src.validate --test-days 90
    python -m src.validate --refit-every 1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURE_COLS, TARGET, build_features
from .models import (
    LightGBMModel,
    LightGBMQuantile,
    LinearBaseline,
    SeasonalNaive,
    interval_coverage,
    mae,
    neg_price_sign_accuracy,
    pinball_loss,
    rmse,
)

ROOT = Path(__file__).resolve().parents[1]
MARKET_TZ = "Europe/Brussels"
QUANTILES = (0.1, 0.5, 0.9)
POINT_MODELS = ["SeasonalNaive", "LinearBaseline", "LightGBM"]

PREDS_PATH = ROOT / "data" / "raw" / "walkforward_preds.pkl"
METRICS_PATH = ROOT / "outputs" / "metrics.md"
FIG_DIR = ROOT / "outputs" / "figures"


# --------------------------------------------------------------------------- #
# Walk-forward engine
# --------------------------------------------------------------------------- #
def walk_forward(
    feats: pd.DataFrame,
    test_days: int = 60,
    refit_every: int = 1,
    quantiles=QUANTILES,
    verbose: bool = True,
):
    """Run expanding-window walk-forward. Returns (preds_df, last_fitted_gbm).

    preds_df is indexed by the test-period UTC timestamps with one column per model
    (point + q10/q50/q90) plus `actual`.
    """
    feats = feats.sort_index()
    local_date = pd.Series(feats.index.tz_convert(MARKET_TZ).date, index=feats.index)
    all_days = sorted(pd.unique(local_date))
    if test_days >= len(all_days):
        raise ValueError(f"test_days={test_days} >= available days={len(all_days)}")
    test_day_list = all_days[-test_days:]

    if verbose:
        print(f"Walk-forward: {len(test_day_list)} test days "
              f"({test_day_list[0]} -> {test_day_list[-1]}), refit every {refit_every} day(s).")
        print(f"First train window ends before {test_day_list[0]} "
              f"(~{len(feats[local_date < test_day_list[0]]):,} rows).\n")

    qcols = [f"q{int(q * 100)}" for q in quantiles]
    daily_frames = []
    sn = lin = gbm = None
    qmods: dict[float, LightGBMQuantile] = {}

    for i, d in enumerate(test_day_list):
        test = feats[(local_date == d).values]
        day_start = test.index.min()
        train = feats[feats.index < day_start]
        Xtr, ytr = train[FEATURE_COLS], train[TARGET]

        if i % refit_every == 0:
            sn = SeasonalNaive().fit(Xtr, ytr)
            lin = LinearBaseline().fit(Xtr, ytr)
            gbm = LightGBMModel().fit(Xtr, ytr)
            qmods = {q: LightGBMQuantile(q).fit(Xtr, ytr) for q in quantiles}

        Xte = test[FEATURE_COLS]
        frame = pd.DataFrame(index=test.index)
        frame["SeasonalNaive"] = sn.predict(Xte)
        frame["LinearBaseline"] = lin.predict(Xte)
        frame["LightGBM"] = gbm.predict(Xte)
        for q, col in zip(quantiles, qcols):
            frame[col] = qmods[q].predict(Xte)
        frame["actual"] = test[TARGET].to_numpy()
        daily_frames.append(frame)

        if verbose and (i % 10 == 0 or i == len(test_day_list) - 1):
            print(f"  [{i + 1:>3}/{len(test_day_list)}] day {d}  "
                  f"train={len(train):,} rows  test={len(test)} hours")

    preds = pd.concat(daily_frames).sort_index()

    # Sort the band quantiles row-wise so q10<=q50<=q90 even if the independently-fit
    # quantile models cross on a few hours (a known LightGBM quantile artefact).
    preds[qcols] = np.sort(preds[qcols].to_numpy(), axis=1)
    return preds, gbm


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compute_metrics(preds: pd.DataFrame) -> dict:
    y = preds["actual"].to_numpy()
    point = {}
    for name in POINT_MODELS:
        p = preds[name].to_numpy()
        point[name] = {
            "MAE": mae(y, p),
            "RMSE": rmse(y, p),
            "neg_sign_acc": neg_price_sign_accuracy(y, p),
        }
    # q50 doubles as a point forecast — useful to see the quantile model's central MAE.
    q50 = preds["q50"].to_numpy()
    point["LightGBM-q50"] = {
        "MAE": mae(y, q50), "RMSE": rmse(y, q50), "neg_sign_acc": neg_price_sign_accuracy(y, q50),
    }

    q10, q90 = preds["q10"].to_numpy(), preds["q90"].to_numpy()
    tail = {
        "pinball @0.1 (q10)": pinball_loss(y, q10, 0.1),
        "pinball @0.5 (q50)": pinball_loss(y, q50, 0.5),
        "pinball @0.9 (q90)": pinball_loss(y, q90, 0.9),
        "coverage [q10,q90] (nominal 0.80)": interval_coverage(y, q10, q90),
    }
    n_neg = int((y < 0).sum())
    return {"point": point, "tail": tail, "n_obs": len(y), "n_neg_hours": n_neg}


def per_hour_mae(preds: pd.DataFrame) -> pd.DataFrame:
    hours = preds.index.tz_convert(MARKET_TZ).hour
    out = {name: (preds[name] - preds["actual"]).abs().groupby(hours).mean()
           for name in POINT_MODELS}
    df = pd.DataFrame(out)
    df.index.name = "local_hour"
    return df


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _fmt(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def print_table(m: dict, verdict: dict) -> None:
    print("\n" + "=" * 72)
    print("WALK-FORWARD RESULTS  (expanding window, daily refit, live ENTSO-E data)")
    print("=" * 72)
    print(f"Test observations: {m['n_obs']:,} hours   |   negative-price hours: {m['n_neg_hours']:,}\n")
    print(f"{'Model':<26}{'MAE':>10}{'RMSE':>10}{'Neg-sign acc':>16}")
    print("-" * 62)
    for name, d in m["point"].items():
        print(f"{name:<26}{d['MAE']:>10.3f}{d['RMSE']:>10.3f}{_fmt(d['neg_sign_acc']):>16}")
    print("\nTail / distribution metrics:")
    for k, v in m["tail"].items():
        print(f"  {k:<36}{_fmt(v):>10}")

    print("\n" + "-" * 72)
    if verdict["beats"]:
        print(f"✅ VERDICT: LightGBM BEATS the baselines. "
              f"MAE {verdict['gbm_mae']:.3f} vs best baseline {verdict['base_mae']:.3f} "
              f"({verdict['mae_impr_pct']:.1f}% better), "
              f"RMSE {verdict['gbm_rmse']:.3f} vs {verdict['base_rmse']:.3f} "
              f"({verdict['rmse_impr_pct']:.1f}% better).")
    else:
        print(f"❌ VERDICT: LightGBM does NOT beat the baselines "
              f"(GBM MAE {verdict['gbm_mae']:.3f} vs best baseline {verdict['base_mae']:.3f}).")
        print("   STOP — this is a red flag (leakage fix, feature bug, or bad params), "
              "not something to paper over.")
    print("=" * 72)


def make_verdict(m: dict) -> dict:
    pts = m["point"]
    base_mae = min(pts["SeasonalNaive"]["MAE"], pts["LinearBaseline"]["MAE"])
    base_rmse = min(pts["SeasonalNaive"]["RMSE"], pts["LinearBaseline"]["RMSE"])
    gbm_mae, gbm_rmse = pts["LightGBM"]["MAE"], pts["LightGBM"]["RMSE"]
    return {
        "beats": gbm_mae < base_mae,
        "base_mae": base_mae, "base_rmse": base_rmse,
        "gbm_mae": gbm_mae, "gbm_rmse": gbm_rmse,
        "mae_impr_pct": 100 * (base_mae - gbm_mae) / base_mae,
        "rmse_impr_pct": 100 * (base_rmse - gbm_rmse) / base_rmse,
    }


def write_metrics_md(m: dict, verdict: dict, ph: pd.DataFrame,
                     test_span: tuple, path: Path = METRICS_PATH) -> None:
    L = ["# Walk-forward validation metrics — DE_LU day-ahead", ""]
    L.append(f"_Expanding-window walk-forward, daily refit, live ENTSO-E data. "
             f"Test span: {test_span[0]} → {test_span[1]} "
             f"({m['n_obs']:,} hours, {m['n_neg_hours']:,} negative-price)._")
    L.append("")
    L.append("## Aggregate accuracy")
    L.append("")
    L.append("| Model | MAE | RMSE | Neg-price sign acc |")
    L.append("|---|---|---|---|")
    for name, d in m["point"].items():
        L.append(f"| {name} | {d['MAE']:.3f} | {d['RMSE']:.3f} | {_fmt(d['neg_sign_acc'])} |")
    L.append("")
    if verdict["beats"]:
        L.append(f"> ✅ **LightGBM beats both baselines**: MAE {verdict['gbm_mae']:.3f} vs "
                 f"{verdict['base_mae']:.3f} ({verdict['mae_impr_pct']:.1f}% lower), "
                 f"RMSE {verdict['gbm_rmse']:.3f} vs {verdict['base_rmse']:.3f} "
                 f"({verdict['rmse_impr_pct']:.1f}% lower).")
    else:
        L.append("> ❌ **LightGBM does NOT beat the baselines** — investigate before trusting.")
    L.append("")
    L.append("## Tail / distribution metrics")
    L.append("")
    L.append("| Metric | Value |")
    L.append("|---|---|")
    for k, v in m["tail"].items():
        L.append(f"| {k} | {_fmt(v)} |")
    L.append("")
    L.append("## MAE by delivery hour (local CET/CEST)")
    L.append("")
    L.append("| Hour | " + " | ".join(POINT_MODELS) + " |")
    L.append("|---|" + "---|" * len(POINT_MODELS))
    for h, row in ph.iterrows():
        L.append(f"| {h:02d} | " + " | ".join(f"{row[n]:.2f}" for n in POINT_MODELS) + " |")
    L.append("")
    L.append("## Figures")
    L.append("")
    for fn, cap in FIGURE_CAPTIONS.items():
        L.append(f"- `figures/{fn}` — {cap}")
    L.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
FIGURE_CAPTIONS = {
    "pred_vs_actual.png": "Predicted vs actual DA price over the last 10 test days "
                          "(all three models).",
    "quantile_bands.png": "LightGBM q10–q90 band and q50 median vs actual over the last "
                          "7 test days.",
    "feature_importance.png": "LightGBM gain-based feature importance (final fold).",
    "mae_by_hour.png": "MAE by local delivery hour for each model.",
}


def make_figures(preds: pd.DataFrame, gbm: LightGBMModel, ph: pd.DataFrame,
                 fig_dir: Path = FIG_DIR) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    fig_dir.mkdir(parents=True, exist_ok=True)
    local = preds.index.tz_convert(MARKET_TZ)
    preds_local = preds.copy()
    preds_local.index = local

    # 1. Predicted vs actual — last 10 days
    last10 = preds_local[preds_local.index >= preds_local.index.max() - pd.Timedelta(days=10)]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(last10.index, last10["actual"], color="black", lw=1.8, label="Actual")
    ax.plot(last10.index, last10["SeasonalNaive"], lw=1.0, alpha=0.7, label="SeasonalNaive")
    ax.plot(last10.index, last10["LinearBaseline"], lw=1.0, alpha=0.7, label="LinearBaseline")
    ax.plot(last10.index, last10["LightGBM"], color="tab:red", lw=1.3, label="LightGBM")
    ax.set_title("Day-ahead price: predicted vs actual (last 10 test days, DE_LU)")
    ax.set_ylabel("EUR/MWh"); ax.legend(ncol=4, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.tight_layout(); fig.savefig(fig_dir / "pred_vs_actual.png", dpi=130); plt.close(fig)

    # 2. Quantile bands — last 7 days
    last7 = preds_local[preds_local.index >= preds_local.index.max() - pd.Timedelta(days=7)]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(last7.index, last7["q10"], last7["q90"], color="tab:blue", alpha=0.25,
                    label="q10–q90 band")
    ax.plot(last7.index, last7["q50"], color="tab:blue", lw=1.2, label="q50 (median)")
    ax.plot(last7.index, last7["actual"], color="black", lw=1.6, label="Actual")
    ax.set_title("LightGBM quantile bands vs actual (last 7 test days, DE_LU)")
    ax.set_ylabel("EUR/MWh"); ax.legend(ncol=3, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.tight_layout(); fig.savefig(fig_dir / "quantile_bands.png", dpi=130); plt.close(fig)

    # 3. Feature importance
    imp = gbm.feature_importance()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(imp.index, imp.values, color="tab:green")
    ax.set_title("LightGBM feature importance (gain, final fold)")
    ax.set_xlabel("Importance")
    fig.tight_layout(); fig.savefig(fig_dir / "feature_importance.png", dpi=130); plt.close(fig)

    # 4. MAE by hour
    fig, ax = plt.subplots(figsize=(10, 5))
    for name in POINT_MODELS:
        ax.plot(ph.index, ph[name], marker="o", ms=3, label=name)
    ax.set_title("MAE by local delivery hour (CET/CEST)")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("MAE (EUR/MWh)")
    ax.set_xticks(range(0, 24, 2)); ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(fig_dir / "mae_by_hour.png", dpi=130); plt.close(fig)

    print(f"\nFigures written to {fig_dir.relative_to(ROOT)}/: " + ", ".join(FIGURE_CAPTIONS))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Walk-forward validation for DE_LU price models.")
    ap.add_argument("--in", dest="inp", default=str(ROOT / "data" / "raw" / "dataset.pkl"))
    ap.add_argument("--test-days", type=int, default=60, help="Number of trailing days to test on.")
    ap.add_argument("--refit-every", type=int, default=1, help="Refit cadence in days (1 = daily).")
    args = ap.parse_args()

    raw = pd.read_pickle(args.inp)
    feats = build_features(raw)

    preds, gbm = walk_forward(feats, test_days=args.test_days, refit_every=args.refit_every)

    m = compute_metrics(preds)
    verdict = make_verdict(m)
    ph = per_hour_mae(preds)
    print_table(m, verdict)

    test_span = (str(preds.index.tz_convert(MARKET_TZ).min().date()),
                 str(preds.index.tz_convert(MARKET_TZ).max().date()))
    PREDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    preds.to_pickle(PREDS_PATH)
    write_metrics_md(m, verdict, ph, test_span)
    make_figures(preds, gbm, ph)

    print(f"\nPredictions -> {PREDS_PATH.relative_to(ROOT)}  ({preds.shape[0]:,} hours)")
    print(f"Metrics     -> {METRICS_PATH.relative_to(ROOT)}")

    # Non-zero exit if the improved model fails to beat the benchmarks, so the failure
    # is loud in CI / scripted runs rather than silently accepted.
    raise SystemExit(0 if verdict["beats"] else 1)


if __name__ == "__main__":
    main()
