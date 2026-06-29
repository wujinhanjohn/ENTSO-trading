# Walk-forward validation metrics — DE_LU day-ahead

_Expanding-window walk-forward, daily refit, live ENTSO-E data. Test span: 2026-04-30 → 2026-06-28 (1,440 hours, 136 negative-price)._

## Aggregate accuracy

| Model | MAE | RMSE | Neg-price sign acc |
|---|---|---|---|
| SeasonalNaive | 36.400 | 64.729 | 0.581 |
| LinearBaseline | 31.277 | 48.887 | 0.853 |
| LightGBM | 15.910 | 30.847 | 0.787 |
| LightGBM-q50 | 14.166 | 33.872 | 0.860 |

> ✅ **LightGBM beats both baselines**: MAE 15.910 vs 31.277 (49.1% lower), RMSE 30.847 vs 48.887 (36.9% lower).

## Tail / distribution metrics

| Metric | Value |
|---|---|
| pinball @0.1 (q10) | 3.619 |
| pinball @0.5 (q50) | 7.083 |
| pinball @0.9 (q90) | 4.198 |
| coverage [q10,q90] (nominal 0.80) | 0.609 |

## MAE by delivery hour (local CET/CEST)

| Hour | SeasonalNaive | LinearBaseline | LightGBM |
|---|---|---|---|
| 00 | 18.46 | 28.67 | 9.09 |
| 01 | 18.13 | 26.31 | 7.79 |
| 02 | 18.49 | 25.68 | 8.40 |
| 03 | 17.77 | 25.07 | 8.39 |
| 04 | 18.47 | 24.41 | 8.65 |
| 05 | 19.21 | 23.35 | 9.61 |
| 06 | 23.58 | 28.38 | 10.97 |
| 07 | 23.43 | 31.37 | 11.82 |
| 08 | 28.79 | 31.63 | 13.86 |
| 09 | 33.29 | 26.86 | 13.50 |
| 10 | 34.95 | 23.16 | 16.70 |
| 11 | 40.33 | 22.44 | 20.67 |
| 12 | 50.99 | 25.45 | 25.37 |
| 13 | 65.09 | 29.20 | 27.81 |
| 14 | 64.00 | 27.61 | 26.33 |
| 15 | 50.34 | 22.75 | 17.00 |
| 16 | 41.85 | 23.32 | 13.70 |
| 17 | 39.77 | 29.71 | 13.83 |
| 18 | 30.43 | 31.24 | 11.96 |
| 19 | 44.90 | 44.43 | 20.87 |
| 20 | 74.80 | 70.06 | 35.03 |
| 21 | 62.49 | 61.96 | 27.97 |
| 22 | 33.05 | 40.17 | 12.93 |
| 23 | 21.00 | 27.42 | 9.60 |

## Figures

- `figures/pred_vs_actual.png` — Predicted vs actual DA price over the last 10 test days (all three models).
- `figures/quantile_bands.png` — LightGBM q10–q90 band and q50 median vs actual over the last 7 test days.
- `figures/feature_importance.png` — LightGBM gain-based feature importance (final fold).
- `figures/mae_by_hour.png` — MAE by local delivery hour for each model.
