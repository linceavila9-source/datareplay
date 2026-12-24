"""Smoke test: run the core pipeline on the sample dataset."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.detector import detect_anomalies, detect_columns
from core.engine import DataEngine, read_table
from core.explainer import explain

df = read_table(ROOT / "assets" / "sample_sales.csv")
cols = detect_columns(df)
print(cols, "\n")
engine = DataEngine(df, cols)
for a in detect_anomalies(engine.series()):
    print(f"{a.start:%Y-%m-%d} to {a.end:%Y-%m-%d} | {a.kind} | {a.change_pct:+.0%}")
    print("  ", explain(engine, a).headline)
