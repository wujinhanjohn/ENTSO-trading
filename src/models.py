"""Models for next-day DA price: baselines + the improved gradient-boosting model.

  1. SeasonalNaive — price(h) = price(h, 7 days ago). The standard, hard-to-beat
     power baseline: it captures the daily shape and the weekday/weekend cycle for
     free, and it only uses a value known well before the auction.
  2. LinearBaseline — ridge regression on calendar features + residual load (the
     headline fundamental). Scaler is fit on the TRAINING window only.
  3. LightGBMModel — gradient boosting on the full engineered feature set (residual
     load, calendar, leakage-safe price lags, load/wind/solar forecasts). This is the
     model meant to beat the baselines.
  4. LightGBMQuantile — same features, LightGBM quantile objective at a given alpha.
     Fitting at 0.1 / 0.5 / 0.9 yields the prediction bands the curve slice needs.

All expose fit(X, y) / predict(X) so the walk-forward harness (validate.py) can drive
them uniformly. This file's __main__ runs a single time-respecting holdout purely to
sanity-check the models — NOT the final evaluation, which must be expanding-window
walk-forward (CLAUDE.md trap #3).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURE_COLS, TARGET, build_features

ROOT = Path(__file__).resolve().parents[1]

# Features the linear baseline uses (calendar + residual load). Deliberately a lean
# subset — price lags are the seasonal-naive's job; the linear model is the
# fundamentals-driven contrast.
LINEAR_FEATURES = ["residual_load", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
                   "month_sin", "month_cos", "is_weekend", "is_holiday"]


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
class SeasonalNaive:
    """price(h) = price(h, k days ago). Uses the precomputed lag feature so it is
    leakage-safe and aligns row-for-row with the other models."""

    def __init__(self, lag_col: str = "price_lag_7d"):
        self.lag_col = lag_col

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        return self  # nothing to learn

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.lag_col].to_numpy()


class LinearBaseline:
    """Ridge regression on calendar + residual load. StandardScaler is fit inside
    fit() (training window only) so no test-window statistics leak in."""

    def __init__(self, features=LINEAR_FEATURES, alpha: float = 1.0):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        self.features = list(features)
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=alpha)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        Xs = self.scaler.fit_transform(X[self.features])
        self.model.fit(Xs, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xs = self.scaler.transform(X[self.features])
        return self.model.predict(Xs)


# --------------------------------------------------------------------------- #
# Gradient boosting (the improved model)
# --------------------------------------------------------------------------- #
# Conservative, regularised defaults. The point of GBM here is to exploit the
# nonlinear interaction between residual load and the calendar/lag features that the
# linear baseline cannot; we keep it well-regularised so it generalises across folds.
DEFAULT_GBM_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_jobs=-1,
    random_state=42,
    verbose=-1,
)


class LightGBMModel:
    """LightGBM regressor on the full engineered feature set. Trees are scale-
    invariant, so no scaler is needed; fitting per fold is leakage-safe by design."""

    def __init__(self, features=FEATURE_COLS, **params):
        self.features = list(features)
        self.params = {**DEFAULT_GBM_PARAMS, "objective": "regression", **params}
        self.model = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        import lightgbm as lgb
        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(X[self.features], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.features])

    def feature_importance(self) -> pd.Series:
        return pd.Series(self.model.feature_importances_, index=self.features).sort_values()


class LightGBMQuantile:
    """LightGBM with the quantile (pinball) objective at a single alpha. Fit one per
    target quantile (0.1 / 0.5 / 0.9) to get prediction bands."""

    def __init__(self, alpha: float, features=FEATURE_COLS, **params):
        self.alpha = alpha
        self.features = list(features)
        self.params = {**DEFAULT_GBM_PARAMS, "objective": "quantile", "alpha": alpha, **params}
        self.model = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        import lightgbm as lgb
        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(X[self.features], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.features])


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def metrics(y_true, y_pred) -> dict:
    return {"MAE": round(mae(y_true, y_pred), 3), "RMSE": round(rmse(y_true, y_pred), 3)}


def pinball_loss(y_true, y_pred, alpha: float) -> float:
    """Quantile (pinball) loss at level alpha. The tail metric for the band quantiles:
    asymmetric loss that penalises under- vs over-prediction by alpha / (1-alpha)."""
    d = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def neg_price_sign_accuracy(y_true, y_pred) -> float:
    """Among hours that actually cleared NEGATIVE, fraction the model also called
    negative. A trading-relevant tail metric — negative prices are the renewable-
    surplus regime the fundamentals should catch. NaN if no negative hours."""
    y_true = np.asarray(y_true)
    mask = y_true < 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.asarray(y_pred)[mask] < 0))


def interval_coverage(y_true, lower, upper) -> float:
    """Empirical coverage of the [lower, upper] band — should track the nominal
    width (e.g. ~0.8 for a 0.1/0.9 band) if the quantile models are calibrated."""
    y_true = np.asarray(y_true)
    return float(np.mean((y_true >= np.asarray(lower)) & (y_true <= np.asarray(upper))))


# --------------------------------------------------------------------------- #
# Quick holdout sanity check (NOT the final evaluation)
# --------------------------------------------------------------------------- #
def time_holdout(feats: pd.DataFrame, test_days: int = 30):
    """Split chronologically: train = all but last `test_days`, test = last `test_days`."""
    cutoff = feats.index.max() - pd.Timedelta(days=test_days)
    train = feats[feats.index <= cutoff]
    test = feats[feats.index > cutoff]
    return train, test


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Baseline sanity check (time holdout).")
    ap.add_argument("--in", dest="inp", default=str(ROOT / "data" / "raw" / "dataset.pkl"))
    ap.add_argument("--test-days", type=int, default=30)
    args = ap.parse_args()

    raw = pd.read_pickle(args.inp)
    feats = build_features(raw)
    train, test = time_holdout(feats, args.test_days)

    Xtr, ytr = train[FEATURE_COLS], train[TARGET]
    Xte, yte = test[FEATURE_COLS], test[TARGET]

    print("=" * 60)
    print("BASELINE SANITY CHECK  (chronological holdout — not walk-forward)")
    print("=" * 60)
    print(f"Train: {len(train):,} rows  {train.index.min().date()} -> {train.index.max().date()}")
    print(f"Test : {len(test):,} rows  {test.index.min().date()} -> {test.index.max().date()}")
    print(f"Test price mean/std: {yte.mean():.2f} / {yte.std():.2f} EUR/MWh\n")

    results = {}
    for name, model in [("SeasonalNaive (lag-7d)", SeasonalNaive()),
                        ("LinearBaseline (cal+residual)", LinearBaseline()),
                        ("LightGBM (all features)", LightGBMModel())]:
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        results[name] = metrics(yte, pred)

    print(f"{'Model':<32} {'MAE':>10} {'RMSE':>10}")
    print("-" * 54)
    for name, m in results.items():
        print(f"{name:<32} {m['MAE']:>10.3f} {m['RMSE']:>10.3f}")
    print("\nNote: this is a single holdout. The graded evaluation is the expanding-"
          "window\nwalk-forward in validate.py (python -m src.validate).")


if __name__ == "__main__":
    main()
