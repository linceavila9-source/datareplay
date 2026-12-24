"""Generate the reproducible demo dataset used by DataReplay.

One year of daily retail sales with trend, weekly and yearly seasonality,
noise, and three injected anomalies:

1. Viral spike    (2025-03-14 to 03-17): Wireless Earbuds sold through Social.
2. Supply outage  (2025-07-08 to 07-14): Home category nearly out of stock.
3. Price change   (from 2025-10-01):     Apparel prices +35%, demand collapses.

Usage:
    python scripts/generate_sample.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
OUTPUT = Path(__file__).resolve().parents[1] / "assets" / "sample_sales.csv"

# product: (category, unit price in USD, average daily units)
PRODUCTS = {
    "Audífonos inalámbricos": ("Electrónica", 59.0, 42),
    "Reloj inteligente": ("Electrónica", 149.0, 18),
    "Lámpara de escritorio": ("Hogar", 39.0, 55),
    "Cafetera": ("Hogar", 89.0, 40),
    "Sudadera": ("Ropa", 49.0, 60),
    "Zapatillas deportivas": ("Ropa", 95.0, 38),
}
REGIONS = {"Norteamérica": 0.45, "Europa": 0.33, "Latinoamérica": 0.22}
CHANNELS = {"Web": 0.55, "Marketplace": 0.30, "Redes sociales": 0.15}


def build_dataset(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=365, freq="D")

    base = pd.MultiIndex.from_product(
        [dates, PRODUCTS, REGIONS, CHANNELS],
        names=["date", "product", "region", "channel"],
    ).to_frame(index=False)

    info = pd.DataFrame.from_dict(
        PRODUCTS, orient="index", columns=["category", "unit_price", "daily_units"]
    )
    df = base.join(info, on="product")

    day = (df["date"] - dates[0]).dt.days.to_numpy()
    trend = 1 + 0.18 * day / 364
    weekly = df["date"].dt.dayofweek.map(
        {0: 0.92, 1: 0.94, 2: 0.97, 3: 1.00, 4: 1.08, 5: 1.14, 6: 0.95}
    )
    yearly = 1 + 0.10 * np.sin(2 * np.pi * (day - 80) / 365)

    expected = (
        df["daily_units"]
        * df["region"].map(REGIONS)
        * df["channel"].map(CHANNELS)
        * trend * weekly * yearly
    )
    # Shared daily shock + row-level noise
    day_shock = rng.normal(1, 0.035, len(dates))[day]
    expected = expected * day_shock * rng.normal(1, 0.08, len(df)).clip(0.7, 1.3)

    # 1) Viral spike with a fast decay
    viral = (df["product"] == "Audífonos inalámbricos") & (df["channel"] == "Redes sociales")
    for date, boost in {"2025-03-14": 30, "2025-03-15": 40,
                        "2025-03-16": 22, "2025-03-17": 8}.items():
        expected = expected.where(~(viral & (df["date"] == date)), expected * boost)

    # 2) Supply outage
    outage = (df["category"] == "Hogar") & df["date"].between("2025-07-08", "2025-07-14")
    expected = expected.where(~outage, expected * 0.06)

    # 3) Permanent price increase
    repriced = (df["category"] == "Ropa") & (df["date"] >= "2025-10-01")
    df.loc[repriced, "unit_price"] = (df.loc[repriced, "unit_price"] * 1.35).round(2)
    expected = expected.where(~repriced, expected * 0.25)

    df["units"] = rng.poisson(expected.to_numpy())
    df["revenue"] = (df["units"] * df["unit_price"]).round(2)

    columns = ["date", "region", "channel", "category",
               "product", "units", "unit_price", "revenue"]
    return df[columns].rename(columns={
        "date": "fecha", "region": "región", "channel": "canal",
        "category": "categoría", "product": "producto", "units": "unidades",
        "unit_price": "precio_unitario", "revenue": "ingresos"})


def main() -> None:
    df = build_dataset()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False, date_format="%Y-%m-%d")
    print(f"Saved {len(df):,} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
