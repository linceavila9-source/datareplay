"""File loading and fast time-window queries with DuckDB."""
from __future__ import annotations

import io
import re
from pathlib import Path

import duckdb
import pandas as pd

from core.detector import ColumnMap, parse_dates


def read_table(source, filename: str | None = None) -> pd.DataFrame:
    """Read CSV or Excel from a path or an uploaded file object."""
    name = (filename or getattr(source, "name", None) or str(source)).lower()
    if name.endswith((".xlsx", ".xlsm")):
        return pd.read_excel(source)
    raw = source.getvalue() if hasattr(source, "getvalue") else Path(source).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    header = text.split("\n", 1)[0]
    sep = max((",", ";", "\t", "|"), key=header.count)
    comma_decimal = sep == ";" and re.search(r";-?\d+,\d+\s*(;|$)", text[:20000], re.M)
    return pd.read_csv(io.StringIO(text), sep=sep, decimal="," if comma_decimal else ".")


def _q(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


class DataEngine:
    GRAINS = ("day", "week", "month")

    def __init__(self, df: pd.DataFrame, cols: ColumnMap, agg: str = "sum"):
        if not cols.date or not cols.metric:
            raise ValueError("Se necesita una columna de fecha y una numérica.")
        self.cols = cols
        self.agg = {"sum": "sum", "avg": "avg"}[agg]

        clean = pd.DataFrame({"_date": parse_dates(df[cols.date]),
                              "_value": pd.to_numeric(df[cols.metric], errors="coerce")})
        for c in cols.categories:
            clean[c] = df[c].astype("string").fillna("(blank)").astype(object)
        if cols.volume:
            clean["_volume"] = pd.to_numeric(df[cols.volume], errors="coerce")
        clean = clean.dropna(subset=["_date", "_value"])
        if clean.empty:
            raise ValueError("No hay filas con fecha y valor válidos.")

        self.con = duckdb.connect()
        self.con.register("incoming", clean)
        self.con.execute("CREATE TABLE data AS SELECT * FROM incoming")
        self.con.unregister("incoming")
        self.min_date = clean["_date"].min().normalize()
        self.max_date = clean["_date"].max().normalize()

        gap = pd.Series(clean["_date"].dt.normalize().unique()).sort_values().diff().median()
        self.grain = "month" if gap >= pd.Timedelta(days=27) else (
            "week" if gap >= pd.Timedelta(days=6) else "day")

    def query(self, sql: str, params: list | None = None) -> pd.DataFrame:
        return self.con.cursor().execute(sql, params or []).df()

    def _where(self, start=None, end=None, filters: dict | None = None):
        clauses, params = ["TRUE"], []
        if start is not None:
            clauses.append("_date >= ?")
            params.append(pd.Timestamp(start).to_pydatetime())
        if end is not None:  # inclusive of the whole end day
            clauses.append("_date < ?")
            params.append((pd.Timestamp(end).normalize()
                           + pd.Timedelta(days=1)).to_pydatetime())
        for col, values in (filters or {}).items():
            if values:
                clauses.append(f"{_q(col)} IN ({','.join('?' * len(values))})")
                params.extend(values)
        return " AND ".join(clauses), params

    def series(self, start=None, end=None, filters=None) -> pd.DataFrame:
        where, params = self._where(start, end, filters)
        out = self.query(
            f"SELECT date_trunc('{self.grain}', _date) AS date, {self.agg}(_value) AS value "
            f"FROM data WHERE {where} GROUP BY 1 ORDER BY 1", params)
        out["date"] = pd.to_datetime(out["date"])
        if self.grain == "day" and self.agg == "sum" and len(out) > 1:
            full = pd.date_range(out["date"].min(), out["date"].max(), freq="D")
            # Fill gaps with 0 only when data is dense; otherwise keep real rows
            if len(out) / len(full) > 0.9:
                out = (out.set_index("date").reindex(full, fill_value=0)
                       .rename_axis("date").reset_index())
        return out

    def kpis(self, start, end, filters=None) -> dict:
        """Totals for the window, plus change versus the previous window."""
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        days = (end - start).days + 1

        def total(a, b):
            where, params = self._where(a, b, filters)
            return self.query(f"SELECT {self.agg}(_value) AS v FROM data WHERE {where}",
                              params)["v"].iloc[0]

        current = total(start, end)
        prev_start, prev_end = start - pd.Timedelta(days=days), start - pd.Timedelta(days=1)
        previous = total(prev_start, prev_end) if prev_start >= self.min_date else None
        change = current / previous - 1 if previous and pd.notna(current) else None
        return {"total": current, "daily_avg": current / days if self.agg == "sum" else current,
                "previous": previous, "change": change}

    def breakdown(self, dims: list[str], start, end, filters=None) -> pd.DataFrame:
        where, params = self._where(start, end, filters)
        keys = ", ".join(_q(d) for d in dims)
        volume = ", sum(_volume) AS volume" if self.cols.volume else ""
        return self.query(
            f"SELECT {keys}, {self.agg}(_value) AS value{volume} "
            f"FROM data WHERE {where} GROUP BY {keys}", params)
