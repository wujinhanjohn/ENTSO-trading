"""Deterministic data-QA for the DE_LU day-ahead dataset (no LLM).

Runs the checks that matter before any modelling, and writes a human-readable
report to outputs/qa_report.md. The DST/timezone check is the headline: the
internal index is UTC (continuous hourly), but when viewed in the market tz
(Europe/Brussels) each calendar day must have 24 hours, except the spring DST
day (23) and the autumn DST day (25). Anything else means the timezone handling
is broken and downstream features/labels will be silently misaligned.

Everything here is report-only: we flag problems, we do not silently drop rows.

Run:
    python -m src.qa                       # against data/raw/dataset.pkl
    python -m src.qa --in data/raw/foo.pkl
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MARKET_TZ = "Europe/Brussels"
DEFAULT_IN = ROOT / "data" / "raw" / "dataset.pkl"
REPORT_PATH = ROOT / "outputs" / "qa_report.md"

# Wide, *sane* bounds for DE_LU. These are intentionally generous — the point is
# to catch impossible values (sensor/units errors), not to second-guess the market.
#   * EPEX DA price clearing limits are -500 .. +4000 EUR/MWh.
#   * Installed capacity (2024): wind ~70 GW, solar ~90 GW; load roughly 30-85 GW.
BOUNDS = {
    "price":          {"min": -500.0,  "max": 4000.0,  "unit": "EUR/MWh"},
    "load_forecast":  {"min": 20000.0, "max": 90000.0, "unit": "MW"},
    "wind_forecast":  {"min": 0.0,     "max": 75000.0, "unit": "MW"},
    "solar_forecast": {"min": 0.0,     "max": 95000.0, "unit": "MW"},
}


# --------------------------------------------------------------------------- #
# Individual checks  (each returns a dict; the report writer formats them)
# --------------------------------------------------------------------------- #
def check_timezone_dst(df: pd.DataFrame, market_tz=MARKET_TZ) -> dict:
    tz_aware = df.index.tz is not None
    violations = []
    counts = pd.Series(dtype=int)
    if tz_aware:
        local_dates = df.index.tz_convert(market_tz).date
        counts = pd.Series(local_dates).value_counts().sort_index()
        abnormal = counts[counts != 24]
        for d, c in abnormal.items():
            if c == 23:
                kind = "spring-forward (expected 23)"
            elif c == 25:
                kind = "autumn fall-back (expected 25)"
            else:
                kind = "UNEXPECTED — timezone handling is wrong"
            violations.append({"date": str(d), "rows": int(c), "kind": kind})
    return {
        "tz_aware": tz_aware,
        "tz": str(df.index.tz),
        "n_days": int(len(counts)),
        "n_normal": int((counts == 24).sum()) if len(counts) else 0,
        "n_spring": int((counts == 23).sum()) if len(counts) else 0,
        "n_autumn": int((counts == 25).sum()) if len(counts) else 0,
        "violations": violations,
        "unexpected": [v for v in violations if v["rows"] not in (23, 25)],
    }


def check_missingness(df: pd.DataFrame) -> dict:
    nulls = {c: int(df[c].isna().sum()) for c in df.columns}
    pct = {c: round(100 * nulls[c] / len(df), 3) for c in df.columns}

    # Gaps in the (UTC) hourly index: any step != 1 hour. UTC is continuous across
    # DST, so a well-formed index has no gaps regardless of the spring/autumn days.
    gaps = []
    if df.index.is_monotonic_increasing and len(df) > 1:
        diffs = df.index.to_series().diff().dropna()
        bad = diffs[diffs != pd.Timedelta(hours=1)]
        for ts, delta in bad.items():
            gaps.append({"after": str(ts - delta), "before": str(ts), "gap": str(delta)})
    return {"nulls": nulls, "pct": pct, "gaps": gaps}


def check_duplicates(df: pd.DataFrame) -> dict:
    dup_mask = df.index.duplicated(keep=False)
    dup_index = sorted({str(ts) for ts in df.index[dup_mask]})
    return {"n_duplicated": int(df.index.duplicated().sum()), "examples": dup_index[:10]}


def check_outliers(df: pd.DataFrame, bounds=BOUNDS) -> dict:
    results = {}
    for col, b in bounds.items():
        if col not in df.columns:
            continue
        s = df[col]
        below = s[s < b["min"]]
        above = s[s > b["max"]]
        results[col] = {
            "unit": b["unit"],
            "bounds": (b["min"], b["max"]),
            "n_below": int(below.count()),
            "n_above": int(above.count()),
            "observed_min": float(s.min()),
            "observed_max": float(s.max()),
            "examples_below": [(str(ts), round(float(v), 2)) for ts, v in below.head(5).items()],
            "examples_above": [(str(ts), round(float(v), 2)) for ts, v in above.head(5).items()],
        }
    return results


def check_coverage(df: pd.DataFrame, market_tz=MARKET_TZ) -> dict:
    local = df.index.tz_convert(market_tz) if df.index.tz is not None else df.index
    per_field = {}
    for c in df.columns:
        nn = df[c].dropna()
        per_field[c] = {
            "n_non_null": int(nn.count()),
            "first": str(nn.index.min().tz_convert(market_tz)) if len(nn) else "—",
            "last": str(nn.index.max().tz_convert(market_tz)) if len(nn) else "—",
        }
    return {
        "start": str(local.min()),
        "end": str(local.max()),
        "n_rows": int(len(df)),
        "per_field": per_field,
    }


# --------------------------------------------------------------------------- #
# Report writer
# --------------------------------------------------------------------------- #
def _status(ok: bool) -> str:
    return "✅ PASS" if ok else "❌ FAIL"


def write_report(df: pd.DataFrame, path: Path = REPORT_PATH) -> dict:
    dst = check_timezone_dst(df)
    miss = check_missingness(df)
    dup = check_duplicates(df)
    out = check_outliers(df)
    cov = check_coverage(df)

    dst_ok = dst["tz_aware"] and len(dst["unexpected"]) == 0
    miss_ok = sum(miss["nulls"].values()) == 0 and len(miss["gaps"]) == 0
    dup_ok = dup["n_duplicated"] == 0
    out_ok = all(v["n_below"] == 0 and v["n_above"] == 0 for v in out.values())

    L = []
    L.append("# Data QA Report — DE_LU day-ahead dataset")
    L.append("")
    L.append(f"_Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}_")
    L.append("")
    L.append("## Summary")
    L.append("")
    L.append("| Check | Status |")
    L.append("|---|---|")
    L.append(f"| Timezone / DST row counts | {_status(dst_ok)} |")
    L.append(f"| Missingness & index gaps | {_status(miss_ok)} |")
    L.append(f"| Duplicate timestamps | {_status(dup_ok)} |")
    L.append(f"| Outliers within sane bounds | {_status(out_ok)} |")
    L.append("")

    # ---- DST ----
    L.append("## 1. Timezone / DST")
    L.append("")
    L.append(f"- Index tz-aware: **{dst['tz_aware']}** (tz = `{dst['tz']}`)")
    L.append(f"- Days in sample: **{dst['n_days']}** "
             f"(24h: {dst['n_normal']}, 23h spring: {dst['n_spring']}, 25h autumn: {dst['n_autumn']})")
    if dst["violations"]:
        L.append("")
        L.append("Days not equal to 24 hours (market tz):")
        L.append("")
        L.append("| Date | Rows | Interpretation |")
        L.append("|---|---|---|")
        for v in dst["violations"]:
            L.append(f"| {v['date']} | {v['rows']} | {v['kind']} |")
    if dst["unexpected"]:
        L.append("")
        L.append("> ❌ **Unexpected row counts above — timezone handling must be fixed before modelling.**")
    else:
        L.append("")
        L.append("> ✅ All non-24h days are valid DST transitions (23 spring / 25 autumn).")
    L.append("")

    # ---- Missingness ----
    L.append("## 2. Missingness & index gaps")
    L.append("")
    L.append("| Column | Nulls | % |")
    L.append("|---|---|---|")
    for c in df.columns:
        L.append(f"| {c} | {miss['nulls'][c]:,} | {miss['pct'][c]} |")
    L.append("")
    if miss["gaps"]:
        L.append(f"**{len(miss['gaps'])} gap(s) in the hourly index:**")
        L.append("")
        L.append("| After | Before | Gap |")
        L.append("|---|---|---|")
        for g in miss["gaps"][:20]:
            L.append(f"| {g['after']} | {g['before']} | {g['gap']} |")
    else:
        L.append("> ✅ No gaps in the hourly (UTC) index.")
    L.append("")

    # ---- Duplicates ----
    L.append("## 3. Duplicate timestamps")
    L.append("")
    L.append(f"- Duplicated index entries: **{dup['n_duplicated']}**")
    if dup["examples"]:
        L.append("")
        L.append("Examples:")
        for e in dup["examples"]:
            L.append(f"- `{e}`")
    L.append("")

    # ---- Outliers ----
    L.append("## 4. Outliers (sane-bound checks, report-only)")
    L.append("")
    L.append("| Column | Unit | Sane range | Observed min | Observed max | # below | # above |")
    L.append("|---|---|---|---|---|---|---|")
    for col, v in out.items():
        lo, hi = v["bounds"]
        L.append(f"| {col} | {v['unit']} | [{lo:g}, {hi:g}] | {v['observed_min']:.2f} | "
                 f"{v['observed_max']:.2f} | {v['n_below']} | {v['n_above']} |")
    for col, v in out.items():
        ex = v["examples_below"] + v["examples_above"]
        if ex:
            L.append("")
            L.append(f"Flagged `{col}` values (first few): " +
                     ", ".join(f"`{ts} = {val}`" for ts, val in ex))
    L.append("")
    L.append("> Values outside the sane band are **reported, not dropped** — investigate before cleaning.")
    L.append("")

    # ---- Coverage ----
    L.append("## 5. Coverage")
    L.append("")
    L.append(f"- Date range (market tz): **{cov['start']} → {cov['end']}**")
    L.append(f"- Total rows: **{cov['n_rows']:,}**")
    L.append("")
    L.append("| Field | Non-null rows | First | Last |")
    L.append("|---|---|---|---|")
    for c, v in cov["per_field"].items():
        L.append(f"| {c} | {v['n_non_null']:,} | {v['first']} | {v['last']} |")
    L.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))

    return {
        "dst_ok": dst_ok, "miss_ok": miss_ok, "dup_ok": dup_ok, "out_ok": out_ok,
        "dst": dst, "miss": miss, "dup": dup, "out": out, "cov": cov,
    }


def main():
    ap = argparse.ArgumentParser(description="Deterministic data-QA for the DE_LU dataset.")
    ap.add_argument("--in", dest="inp", default=str(DEFAULT_IN), help="Path to joined dataset .pkl")
    args = ap.parse_args()

    df = pd.read_pickle(args.inp)
    res = write_report(df)

    print("Deterministic QA complete.")
    print(f"  Timezone/DST : {_status(res['dst_ok'])}")
    print(f"  Missingness  : {_status(res['miss_ok'])}")
    print(f"  Duplicates   : {_status(res['dup_ok'])}")
    print(f"  Outliers     : {_status(res['out_ok'])}")
    print(f"\nReport written to {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
