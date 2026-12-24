"""Column auto-detection and anomaly detection."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DATE_HINTS = ("date", "fecha", "day", "time", "timestamp", "month")
METRIC_HINTS = ("revenue", "sales", "ventas", "ingresos", "amount", "importe",
                "total", "profit", "value", "units", "quantity")
VOLUME_HINTS = ("units", "quantity", "qty", "unidades", "cantidad")
PRICE_HINTS = ("price", "precio")
DATE_FORMATS = ("ISO8601", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%Y/%m/%d",
                "%d/%m/%y", "%m/%d/%y", "%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M")


@dataclass
class ColumnMap:
    date: str | None = None
    metric: str | None = None
    categories: list[str] = field(default_factory=list)
    volume: str | None = None
    price: str | None = None


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse with the single format that reads the most values (day/month safe)."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    text = series.astype("string").str.strip()
    best = pd.to_datetime(pd.Series(pd.NaT, index=series.index))
    for fmt in DATE_FORMATS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(text, format=fmt, errors="coerce")
        if parsed.notna().sum() > best.notna().sum():
            best = parsed
    return best


def _first_match(columns, hints):
    for hint in hints:
        for col in columns:
            if hint in str(col).lower():
                return col
    return None


def detect_columns(df: pd.DataFrame) -> ColumnMap:
    dates = [c for c in df.columns
             if not pd.api.types.is_numeric_dtype(df[c])
             and parse_dates(df[c].dropna().head(2000)).notna().mean() >= 0.9]
    date = _first_match(dates, DATE_HINTS) or (dates[0] if dates else None)

    numeric = [c for c in df.select_dtypes("number").columns
               if not pd.api.types.is_bool_dtype(df[c])
               and str(c).lower() not in ("id", "year", "index")
               and not str(c).lower().endswith("_id")]
    additive = [c for c in numeric if not _first_match([c], PRICE_HINTS)]
    metric = _first_match(additive, METRIC_HINTS)
    if metric is None and numeric:
        metric = (additive or numeric)[0]

    categories = [c for c in df.columns
                  if c not in dates and c not in numeric
                  and 2 <= df[c].nunique() <= 50]
    volume = _first_match([c for c in numeric if c != metric], VOLUME_HINTS)
    price = _first_match(numeric, PRICE_HINTS)
    return ColumnMap(date, metric, categories, volume, price)


@dataclass
class Anomaly:
    start: pd.Timestamp
    end: pd.Timestamp
    peak: pd.Timestamp
    kind: str          # spike | drop | level_up | level_down
    change_pct: float  # versus the expected value
    score: float       # robust z-score


def detect_anomalies(series: pd.DataFrame, z_threshold: float = 3.5,
                     min_change: float = 0.15, window: int = 28) -> list[Anomaly]:
    """series: columns `date`, `value`, one row per period, sorted."""
    s = series.set_index("date")["value"].astype(float)
    if len(s) < 14:
        return []

    # Remove the weekday pattern (daily data only)
    factor = pd.Series(1.0, index=s.index)
    daily = s.index.to_series().diff().median() == pd.Timedelta(days=1)
    if daily and len(s) >= 28 and s.median() > 0:
        by_day = s.groupby(s.index.dayofweek).transform("median") / s.median()
        factor = by_day.where(by_day > 0.05, 1.0)
    flat = s / factor

    base = flat.shift(1).rolling(window, min_periods=7).median()
    change = (flat - base) / base.abs().replace(0, np.nan)
    scale = max(1.4826 * (change - change.median()).abs().median(), 0.02)
    z = change / scale

    # 1) Persistent level shifts: the median stays different for weeks
    half = min(21, len(s) // 4)
    before = flat.shift(1).rolling(half).median()
    after = flat[::-1].rolling(half).median()[::-1]
    persistent = (after - before) / before.abs().replace(0, np.nan)
    jump = flat[::-1].rolling(7).mean()[::-1] - flat.shift(1).rolling(7).mean()
    candidates = persistent.abs() >= min_change

    events: list[Anomaly] = []
    shifted: list[tuple[int, float]] = []
    for group in _clusters(np.flatnonzero(candidates.to_numpy()), gap=3):
        i = max(group, key=lambda k: abs(np.nan_to_num(jump.iloc[k])))
        pct = persistent.iloc[i]
        end = min(i + 13, len(s) - 1)
        events.append(Anomaly(s.index[i], s.index[end], s.index[i],
                              "level_up" if pct > 0 else "level_down",
                              float(pct), float(abs(pct) / scale)))
        shifted.append((i, np.sign(pct)))

    # 2) Short spikes and drops
    # Strong days seed an event; weaker neighbouring days extend it
    big = change.abs() >= min_change
    strong = set(np.flatnonzero(((z.abs() >= z_threshold) & big).to_numpy()))
    flags = [i for i in np.flatnonzero(((z.abs() >= 2) & big).to_numpy())
             if not any(-3 <= i - j <= window and np.sign(z.iloc[i]) == sign
                        for j, sign in shifted)]
    for sign in (1, -1):
        for group in _clusters([i for i in flags if np.sign(z.iloc[i]) == sign], gap=2):
            if strong.isdisjoint(group):
                continue
            span = slice(group[0], group[-1] + 1)
            peak = max(group, key=lambda k: abs(z.iloc[k]))
            expected = (base * factor).iloc[span].sum()
            events.append(Anomaly(
                s.index[group[0]], s.index[group[-1]], s.index[peak],
                "spike" if sign > 0 else "drop",
                float(s.iloc[span].sum() / expected - 1) if expected else 0.0,
                float(abs(z.iloc[peak]))))
    return sorted(events, key=lambda a: a.start)


def _clusters(positions, gap: int) -> list[list[int]]:
    groups: list[list[int]] = []
    for p in positions:
        if groups and p - groups[-1][-1] <= gap:
            groups[-1].append(int(p))
        else:
            groups.append([int(p)])
    return groups
