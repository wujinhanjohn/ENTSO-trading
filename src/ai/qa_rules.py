"""AI data-QA component: an LLM proposes validation rules; our code runs them.

Flow:
  1. Summarise the dataframe (schema + dtypes + units, ~20 sample rows, per-column
     summary stats).
  2. Ask Claude (claude-sonnet-4-6) to return ONLY a JSON array of validation rules,
     each: {name, column, type: range|non_null|monotonic|custom, params, severity}.
  3. Parse the JSON and execute each rule over the FULL dataframe with a small runner.
  4. Append an "LLM-proposed QA rules" section to outputs/qa_report.md
     (pass/fail counts + a few flagged rows per failing rule).

Engineering notes:
  * Every API call is logged to logs/llm/<timestamp>.json (prompt, raw response,
    parsed rules, error).
  * Failure modes are handled and logged: API error, empty response, malformed /
    non-JSON response (retry once, then fall back to a hard-coded default rule set).
    The pipeline never crashes because the LLM misbehaved.
  * `custom` rules are evaluated with pandas `df.eval` on an LLM-supplied boolean
    condition, wrapped in try/except. We deliberately do NOT `eval()`/`exec()` raw
    model output.
  * Secrets: ANTHROPIC_API_KEY is read from .env via python-dotenv, never hardcoded.

Run:
    python -m src.ai.qa_rules                      # against data/raw/dataset.pkl
    python -m src.ai.qa_rules --in data/raw/x.pkl
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IN = ROOT / "data" / "raw" / "dataset.pkl"
REPORT_PATH = ROOT / "outputs" / "qa_report.md"
LOG_DIR = ROOT / "logs" / "llm"
MODEL = "claude-sonnet-4-6"
SECTION_MARKER = "## LLM-proposed QA rules"

# Column units, passed to the LLM so it proposes physically-sensible bounds.
UNITS = {
    "price": "EUR/MWh",
    "load_forecast": "MW",
    "wind_forecast": "MW",
    "solar_forecast": "MW",
}

# Hard-coded fallback used only if the LLM call/parse fails after a retry.
DEFAULT_RULES = [
    {"name": "price_sane_range", "column": "price", "type": "range",
     "params": {"min": -500, "max": 4000}, "severity": "error"},
    {"name": "load_forecast_positive_range", "column": "load_forecast", "type": "range",
     "params": {"min": 20000, "max": 90000}, "severity": "error"},
    {"name": "wind_forecast_range", "column": "wind_forecast", "type": "range",
     "params": {"min": 0, "max": 75000}, "severity": "warning"},
    {"name": "solar_forecast_range", "column": "solar_forecast", "type": "range",
     "params": {"min": 0, "max": 95000}, "severity": "warning"},
    {"name": "price_non_null", "column": "price", "type": "non_null",
     "params": {}, "severity": "error"},
]


# --------------------------------------------------------------------------- #
# 1. Dataframe summary for the prompt
# --------------------------------------------------------------------------- #
def build_summary(df: pd.DataFrame, n_sample: int = 20) -> dict:
    schema = []
    for c in df.columns:
        schema.append({"column": c, "dtype": str(df[c].dtype), "unit": UNITS.get(c, "unknown")})

    stats = {}
    for c in df.columns:
        s = df[c]
        stats[c] = {
            "count": int(s.count()),
            "nulls": int(s.isna().sum()),
            "min": round(float(s.min()), 3),
            "p01": round(float(s.quantile(0.01)), 3),
            "median": round(float(s.median()), 3),
            "p99": round(float(s.quantile(0.99)), 3),
            "max": round(float(s.max()), 3),
            "mean": round(float(s.mean()), 3),
            "std": round(float(s.std()), 3),
        }

    sample = df.head(n_sample).copy()
    sample.index = sample.index.astype(str)
    return {
        "n_rows": int(len(df)),
        "index_name": "utc_timestamp (tz-aware, hourly)",
        "schema": schema,
        "summary_stats": stats,
        "sample_rows": sample.reset_index(names="utc_timestamp").round(2).to_dict(orient="records"),
    }


def build_prompt(summary: dict) -> str:
    return f"""You are a data-quality engineer for a European power-market model.
The dataset is hourly German (DE_LU) day-ahead market data: day-ahead electricity
price and the day-ahead FORECASTS of load, wind, and solar generation. The index is
a tz-aware hourly UTC timestamp.

Given the schema, summary statistics, and sample rows below, propose a set of
validation rules that would catch data-quality problems (impossible values, unit
errors, missingness, broken ordering) BEFORE the data is used for modelling.

Return ONLY a JSON array (no prose, no markdown fences). Each element must be:
{{
  "name":     "<short_snake_case_id>",
  "column":   "<one of the dataset columns, or 'index'>",
  "type":     "range" | "non_null" | "monotonic" | "custom",
  "params":   <object, depends on type>,
  "severity": "error" | "warning" | "info"
}}

Params by type:
  - range:     {{"min": <number>, "max": <number>}}  -> flags rows outside [min, max]
  - non_null:  {{}}                                  -> flags null rows
  - monotonic: {{"direction": "increasing"|"decreasing"}} -> checks the column/index ordering
  - custom:    {{"condition": "<pandas eval expression that is TRUE for VALID rows>"}}
               e.g. "wind_forecast + solar_forecast <= load_forecast * 2"
               Only reference dataset column names; flags rows where the condition is False.

Use the units and statistics to choose realistic bounds (e.g. EPEX price limits are
about -500..4000 EUR/MWh; German installed capacity is wind ~70 GW, solar ~90 GW).
Propose 6-12 rules covering all columns. Output the JSON array only.

DATASET SUMMARY:
{json.dumps(summary, indent=2)}
"""


# --------------------------------------------------------------------------- #
# 2/3. LLM call + logging + parsing
# --------------------------------------------------------------------------- #
def _log_call(prompt: str, raw: str | None, parsed, error: str | None, attempt: int) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
    path = LOG_DIR / f"{ts}.json"
    path.write_text(json.dumps({
        "timestamp": ts,
        "model": MODEL,
        "attempt": attempt,
        "prompt": prompt,
        "raw_response": raw,
        "parsed_rules": parsed,
        "error": error,
    }, indent=2))
    return path


def _call_api(prompt: str) -> str:
    """Single Claude call. Raises on API/transport error; returns raw text."""
    import anthropic

    load_dotenv(ROOT / ".env")
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    resp = client.messages.create(
        model=MODEL,
        max_tokens=4000,
        system="You output only valid JSON arrays of data-validation rules. No prose.",
        messages=[{"role": "user", "content": prompt}],
    )
    parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
    return "".join(parts).strip()


def parse_rules(raw: str | None):
    """Extract a JSON array of rule dicts from the model output. Returns None if
    the response is empty or not parseable as a list of rule objects."""
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    # Strip ```json ... ``` fences if present.
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    # Grab the outermost [ ... ] if there is surrounding prose.
    if not text.startswith("["):
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if m:
            text = m.group(0)
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(obj, list) or not obj:
        return None
    valid = [r for r in obj if isinstance(r, dict) and {"name", "column", "type"} <= r.keys()]
    return valid or None


def get_rules(df: pd.DataFrame):
    """Return (rules, source). source ∈ {'llm', 'fallback:<reason>'}.
    Retries once on a malformed/empty response, then falls back to DEFAULT_RULES."""
    summary = build_summary(df)
    prompt = build_prompt(summary)

    for attempt in (1, 2):
        try:
            raw = _call_api(prompt)
        except Exception as e:  # API error, auth, network, etc.
            _log_call(prompt, None, None, f"api_error: {type(e).__name__}: {e}", attempt)
            return DEFAULT_RULES, f"fallback:api_error ({type(e).__name__})"

        rules = parse_rules(raw)
        err = None if rules else ("empty_response" if not (raw and raw.strip()) else "malformed_json")
        _log_call(prompt, raw, rules, err, attempt)
        if rules:
            return rules, "llm"
        # else loop and retry once

    return DEFAULT_RULES, "fallback:malformed_json_after_retry"


# --------------------------------------------------------------------------- #
# Rule runner
# --------------------------------------------------------------------------- #
def run_rule(df: pd.DataFrame, rule: dict) -> dict:
    rtype = rule.get("type")
    col = rule.get("column")
    params = rule.get("params") or {}
    out = {"name": rule.get("name"), "column": col, "type": rtype,
           "severity": rule.get("severity", "info"), "n_flagged": 0,
           "examples": [], "error": None}

    try:
        if rtype != "monotonic" and col not in df.columns and col != "index":
            out["error"] = f"unknown column '{col}'"
            return out

        if rtype == "range":
            lo, hi = params.get("min"), params.get("max")
            s = df[col]
            mask = pd.Series(False, index=df.index)
            if lo is not None:
                mask |= s < lo
            if hi is not None:
                mask |= s > hi
            flagged = s[mask]
            out["n_flagged"] = int(mask.sum())
            out["examples"] = [(str(i), round(float(v), 2)) for i, v in flagged.head(5).items()]

        elif rtype == "non_null":
            s = df[col] if col != "index" else df.index.to_series()
            mask = s.isna()
            out["n_flagged"] = int(mask.sum())
            out["examples"] = [(str(i), None) for i in s[mask].head(5).index]

        elif rtype == "monotonic":
            direction = params.get("direction", "increasing")
            seq = df.index if col == "index" else df[col]
            ok = seq.is_monotonic_increasing if direction == "increasing" else seq.is_monotonic_decreasing
            out["n_flagged"] = 0 if ok else 1
            if not ok:
                out["examples"] = [(f"sequence not monotonic {direction}", None)]

        elif rtype == "custom":
            cond = params.get("condition")
            if not cond:
                out["error"] = "custom rule missing 'condition'"
                return out
            # df.eval is sandboxed to column arithmetic — no arbitrary code execution.
            valid = df.eval(cond)
            mask = ~valid.astype(bool)
            out["n_flagged"] = int(mask.sum())
            out["examples"] = [(str(i), None) for i in df.index[mask][:5]]

        else:
            out["error"] = f"unsupported rule type '{rtype}'"
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def run_rules(df: pd.DataFrame, rules: list) -> list:
    return [run_rule(df, r) for r in rules]


# --------------------------------------------------------------------------- #
# Report section (append / replace)
# --------------------------------------------------------------------------- #
def render_section(results: list, source: str) -> str:
    n_pass = sum(1 for r in results if r["error"] is None and r["n_flagged"] == 0)
    n_fail = sum(1 for r in results if r["error"] is None and r["n_flagged"] > 0)
    n_err = sum(1 for r in results if r["error"] is not None)

    L = [SECTION_MARKER, ""]
    L.append(f"_Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')} — "
             f"rule source: **{source}** — model: `{MODEL}`_")
    L.append("")
    L.append(f"- Rules executed: **{len(results)}**  "
             f"(passed: {n_pass}, failed: {n_fail}, errored: {n_err})")
    L.append("")
    L.append("| Rule | Column | Type | Severity | Flagged | Status |")
    L.append("|---|---|---|---|---|---|")
    for r in results:
        if r["error"]:
            status = f"⚠️ error: {r['error']}"
        elif r["n_flagged"] == 0:
            status = "✅ pass"
        else:
            status = "❌ fail"
        L.append(f"| {r['name']} | {r['column']} | {r['type']} | {r['severity']} "
                 f"| {r['n_flagged']:,} | {status} |")
    L.append("")

    failing = [r for r in results if r["error"] is None and r["n_flagged"] > 0]
    if failing:
        L.append("**Sample flagged rows (failing rules):**")
        L.append("")
        for r in failing:
            ex = ", ".join(f"`{i}{'' if v is None else f' = {v}'}`" for i, v in r["examples"])
            L.append(f"- **{r['name']}** ({r['n_flagged']:,} rows): {ex}")
        L.append("")
    return "\n".join(L)


def append_to_report(section: str, path: Path = REPORT_PATH) -> None:
    existing = path.read_text() if path.exists() else "# Data QA Report\n"
    # Drop any previous LLM section so re-runs don't stack duplicates.
    if SECTION_MARKER in existing:
        existing = existing.split(SECTION_MARKER)[0].rstrip() + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(existing.rstrip() + "\n\n" + section + "\n")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="LLM-proposed QA rules for the DE_LU dataset.")
    ap.add_argument("--in", dest="inp", default=str(DEFAULT_IN))
    args = ap.parse_args()

    df = pd.read_pickle(args.inp)
    rules, source = get_rules(df)
    results = run_rules(df, rules)
    section = render_section(results, source)
    append_to_report(section)

    print(f"LLM QA component complete. Rule source: {source}")
    print(f"  Rules executed : {len(results)}")
    print(f"  Passed         : {sum(1 for r in results if r['error'] is None and r['n_flagged'] == 0)}")
    print(f"  Failed         : {sum(1 for r in results if r['error'] is None and r['n_flagged'] > 0)}")
    print(f"  Errored        : {sum(1 for r in results if r['error'] is not None)}")
    print(f"  Logs           : {LOG_DIR.relative_to(ROOT)}/<timestamp>.json")
    print(f"  Report section : {REPORT_PATH.relative_to(ROOT)}  ('{SECTION_MARKER}')")


if __name__ == "__main__":
    main()
