"""Deterministic root-cause analysis, with an optional LLM narrator."""
from __future__ import annotations

import json
import urllib.request
from dataclasses import asdict, dataclass
from itertools import combinations

import pandas as pd

from core.detector import Anomaly
from core.engine import DataEngine


@dataclass
class Driver:
    segment: dict      # e.g. {"product": "Hoodie", "channel": "Web"}
    before: float      # average per period in the baseline
    during: float      # average per period in the anomaly
    delta: float
    share: float       # fraction of the total change


@dataclass
class Explanation:
    headline: str
    total_before: float
    total_during: float
    drivers: list[Driver]
    volume_change: float | None = None
    unit_value_change: float | None = None

    def facts(self) -> dict:
        return asdict(self)


def explain(engine: DataEngine, anomaly: Anomaly, filters: dict | None = None,
            baseline_periods: int = 28) -> Explanation:
    step = {"day": 1, "week": 7, "month": 30}[engine.grain]
    base_end = anomaly.start - pd.Timedelta(days=1)
    base_start = max(anomaly.start - pd.Timedelta(days=baseline_periods * step),
                     engine.min_date)
    end = anomaly.end + pd.Timedelta(days=step - 1)

    n_before = max(len(engine.series(base_start, base_end, filters)), 1)
    n_during = max(len(engine.series(anomaly.start, end, filters)), 1)
    additive = engine.agg == "sum"

    def compare(dims):
        a = engine.breakdown(dims, base_start, base_end, filters)
        b = engine.breakdown(dims, anomaly.start, end, filters)
        m = a.merge(b, on=dims, how="outer", suffixes=("_a", "_b")).fillna(0)
        if additive:
            for col in [c for c in m if c.startswith(("value", "volume"))]:
                m[col] = m[col] / (n_before if col.endswith("_a") else n_during)
        m["delta"] = m["value_b"] - m["value_a"]
        # Change beyond what the segment's size alone would explain
        weight = m["value_a"] / m["value_a"].sum() if m["value_a"].sum() else 0
        m["excess"] = (m["delta"] - weight * m["delta"].sum()) * sign
        return m

    total_a = engine.series(base_start, base_end, filters)["value"].mean()
    total_b = engine.series(anomaly.start, end, filters)["value"].mean()
    total_a = 0.0 if pd.isna(total_a) else float(total_a)
    total_b = 0.0 if pd.isna(total_b) else float(total_b)
    total_delta = total_b - total_a
    sign = 1 if total_delta >= 0 else -1

    found: list[tuple[list[str], pd.Series]] = []
    for size in (1, 2):
        for dims in combinations(engine.cols.categories, size):
            table = compare(list(dims))
            table = table[(table["delta"] * sign > 0) & (table["excess"] > 0)]
            if not table.empty:
                found.append((list(dims), table.loc[table["excess"].idxmax()]))

    def driver(dims, row):
        return Driver({d: row[d] for d in dims}, float(row["value_a"]),
                      float(row["value_b"]), float(row["delta"]),
                      float(row["delta"] / total_delta) if total_delta else 0.0)

    singles = sorted((f for f in found if len(f[0]) == 1),
                     key=lambda f: -f[1]["excess"])
    drivers, main = [], None
    if singles:
        main = singles[0]
        # Prefer a more specific pair if it keeps 80% of the effect
        pairs = [f for f in found if len(f[0]) == 2
                 and f[1]["excess"] >= 0.8 * main[1]["excess"]]
        if pairs:
            main = max(pairs, key=lambda f: f[1]["excess"])
        drivers = [driver(*main)] + [driver(*f) for f in singles
                                     if not set(f[0]) <= set(main[0])][:2]

    volume_change = unit_change = None
    if main is not None and engine.cols.volume and additive:
        row = main[1]
        if row["volume_a"] > 0 and row["volume_b"] > 0 and row["value_a"]:
            volume_change = float(row["volume_b"] / row["volume_a"] - 1)
            unit_change = float((row["value_b"] / row["volume_b"])
                                / (row["value_a"] / row["volume_a"]) - 1)

    metric = engine.cols.metric
    move = "subió" if sign > 0 else "bajó"
    pct = f" {abs(total_delta / total_a):.0%}" if total_a else ""
    unit = {"day": "días", "week": "semanas", "month": "meses"}[engine.grain]
    label = metric.replace("_", " ")
    headline = f"El promedio de {label} {move}{pct} frente a los {n_before} {unit} anteriores."
    if drivers:
        name = " × ".join(str(v) for v in drivers[0].segment.values())
        headline += f" Causa principal: {name}."
    if unit_change is not None and abs(unit_change) >= 0.05:
        headline += (f" El valor por unidad cambió {unit_change:+.0%} "
                     f"y el volumen {volume_change:+.0%}.")
    return Explanation(headline, total_a, total_b, drivers, volume_change, unit_change)


def explain_with_llm(explanation: Explanation, model: str,
                     base_url: str = "http://localhost:11434/v1",
                     api_key: str | None = None, timeout: int = 60) -> str:
    """Narrate the facts via any OpenAI-compatible API (Ollama by default).

    Only aggregated figures and segment names are sent, never raw rows.
    """
    prompt = ("Eres analista de datos. Responde en español, en menos de 80 palabras, "
              "usando solo estos datos. No inventes causas externas y marca toda hipótesis.\n"
              + json.dumps(explanation.facts(), default=str))
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    request = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions",
                                     json.dumps(body).encode(), headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()
