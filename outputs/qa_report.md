# Data QA Report — DE_LU day-ahead dataset

_Generated: 2026-06-29T19:37:24+00:00_

## Summary

| Check | Status |
|---|---|
| Timezone / DST row counts | ✅ PASS |
| Missingness & index gaps | ❌ FAIL |
| Duplicate timestamps | ✅ PASS |
| Outliers within sane bounds | ✅ PASS |

## 1. Timezone / DST

- Index tz-aware: **True** (tz = `UTC`)
- Days in sample: **730** (24h: 726, 23h spring: 2, 25h autumn: 2)

Days not equal to 24 hours (market tz):

| Date | Rows | Interpretation |
|---|---|---|
| 2024-10-27 | 25 | autumn fall-back (expected 25) |
| 2025-03-30 | 23 | spring-forward (expected 23) |
| 2025-10-26 | 25 | autumn fall-back (expected 25) |
| 2026-03-29 | 23 | spring-forward (expected 23) |

> ✅ All non-24h days are valid DST transitions (23 spring / 25 autumn).

## 2. Missingness & index gaps

| Column | Nulls | % |
|---|---|---|
| price | 1 | 0.006 |
| load_forecast | 1 | 0.006 |
| wind_forecast | 0 | 0.0 |
| solar_forecast | 0 | 0.0 |

> ✅ No gaps in the hourly (UTC) index.

## 3. Duplicate timestamps

- Duplicated index entries: **0**

## 4. Outliers (sane-bound checks, report-only)

| Column | Unit | Sane range | Observed min | Observed max | # below | # above |
|---|---|---|---|---|---|---|
| price | EUR/MWh | [-500, 4000] | -499.00 | 936.28 | 0 | 0 |
| load_forecast | MW | [20000, 90000] | 33769.76 | 74585.99 | 0 | 0 |
| wind_forecast | MW | [0, 75000] | 248.23 | 52510.44 | 0 | 0 |
| solar_forecast | MW | [0, 95000] | 0.00 | 56908.07 | 0 | 0 |

> Values outside the sane band are **reported, not dropped** — investigate before cleaning.

## 5. Coverage

- Date range (market tz): **2024-06-29 00:00:00+02:00 → 2026-06-28 23:00:00+02:00**
- Total rows: **17,520**

| Field | Non-null rows | First | Last |
|---|---|---|---|
| price | 17,519 | 2024-06-29 00:00:00+02:00 | 2026-06-28 23:00:00+02:00 |
| load_forecast | 17,519 | 2024-06-29 00:00:00+02:00 | 2026-06-28 23:00:00+02:00 |
| wind_forecast | 17,520 | 2024-06-29 00:00:00+02:00 | 2026-06-28 23:00:00+02:00 |
| solar_forecast | 17,520 | 2024-06-29 00:00:00+02:00 | 2026-06-28 23:00:00+02:00 |

## LLM-proposed QA rules

_Generated: 2026-06-29T20:10:56+00:00 — rule source: **llm** — model: `claude-sonnet-4-6`_

- Rules executed: **19**  (passed: 14, failed: 5, errored: 0)

| Rule | Column | Type | Severity | Flagged | Status |
|---|---|---|---|---|---|
| index_non_null | index | non_null | error | 0 | ✅ pass |
| index_strictly_increasing | index | monotonic | error | 0 | ✅ pass |
| price_non_null | price | non_null | error | 1 | ❌ fail |
| price_range | price | range | error | 0 | ✅ pass |
| price_extreme_positive_warning | price | range | warning | 0 | ✅ pass |
| load_forecast_non_null | load_forecast | non_null | error | 1 | ❌ fail |
| load_forecast_range | load_forecast | range | error | 0 | ✅ pass |
| wind_forecast_non_null | wind_forecast | non_null | error | 0 | ✅ pass |
| wind_forecast_range | wind_forecast | range | error | 0 | ✅ pass |
| solar_forecast_non_null | solar_forecast | non_null | error | 0 | ✅ pass |
| solar_forecast_range | solar_forecast | range | error | 0 | ✅ pass |
| renewables_not_exceeding_plausible_load_multiple | load_forecast | custom | warning | 1 | ❌ fail |
| wind_solar_combined_below_installed_capacity | wind_forecast | custom | error | 0 | ✅ pass |
| solar_zero_or_positive | solar_forecast | custom | error | 0 | ✅ pass |
| wind_positive | wind_forecast | custom | error | 0 | ✅ pass |
| load_positive | load_forecast | custom | error | 1 | ❌ fail |
| price_extreme_negative_warning | price | custom | warning | 12 | ❌ fail |
| solar_unit_sanity_not_gwh_scale | solar_forecast | range | warning | 0 | ✅ pass |
| load_unit_sanity_not_gwh_scale | load_forecast | range | warning | 0 | ✅ pass |

**Sample flagged rows (failing rules):**

- **price_non_null** (1 rows): `2025-06-27 22:00:00+00:00`
- **load_forecast_non_null** (1 rows): `2024-10-26 22:00:00+00:00`
- **renewables_not_exceeding_plausible_load_multiple** (1 rows): `2024-10-26 22:00:00+00:00`
- **load_positive** (1 rows): `2024-10-26 22:00:00+00:00`
- **price_extreme_negative_warning** (12 rows): `2025-05-11 10:00:00+00:00`, `2025-05-11 11:00:00+00:00`, `2025-05-11 12:00:00+00:00`, `2025-06-27 22:00:00+00:00`, `2026-04-26 10:00:00+00:00`

