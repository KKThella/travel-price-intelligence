"""Generate realistic synthetic flight price data with labeled anomalies."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROUTES = [
    ("JFK", "LAX"),
    ("ORD", "MIA"),
    ("SFO", "SEA"),
    ("BOS", "ATL"),
    ("DFW", "DEN"),
    ("LAX", "ORD"),
    ("MIA", "JFK"),
    ("SEA", "DFW"),
    ("ATL", "SFO"),
    ("DEN", "BOS"),
]

ROUTE_BASE_PRICES: dict[tuple[str, str], float] = {
    ("JFK", "LAX"): 320.0,
    ("ORD", "MIA"): 210.0,
    ("SFO", "SEA"): 130.0,
    ("BOS", "ATL"): 190.0,
    ("DFW", "DEN"): 150.0,
    ("LAX", "ORD"): 320.0,
    ("MIA", "JFK"): 210.0,
    ("SEA", "DFW"): 175.0,
    ("ATL", "SFO"): 300.0,
    ("DEN", "BOS"): 220.0,
}

CARRIERS: list[str] = ["AA", "DL", "UA", "WN", "B6"]

CARRIER_MULTIPLIERS: dict[str, float] = {
    "AA": 1.00,
    "DL": 1.05,
    "UA": 0.98,
    "WN": 0.85,
    "B6": 0.92,
}

# Monday=0 … Sunday=6 (pandas weekday convention)
DOW_FACTORS: dict[int, float] = {
    0: 1.00,  # Monday
    1: 0.93,  # Tuesday
    2: 0.95,  # Wednesday
    3: 1.02,  # Thursday
    4: 1.10,  # Friday
    5: 0.97,  # Saturday
    6: 1.05,  # Sunday
}


def _seasonal_factor(day_of_year: int) -> float:
    return 1.0 + 0.3 * math.sin(2 * math.pi * day_of_year / 365 - math.pi / 2)


def _is_holiday(month: int, day: int) -> bool:
    return (month == 12 and day >= 20) or (month == 7 and day <= 7)


def generate_data(output_dir: str = "data") -> tuple[str, str]:
    """Generate synthetic flight prices and labeled anomalies.

    Parameters
    ----------
    output_dir:
        Directory where CSV files will be saved.

    Returns
    -------
    tuple[str, str]
        Absolute paths to (flight_prices.csv, labeled_anomalies.csv).
    """
    rng = np.random.default_rng(42)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    dates = pd.date_range("2023-01-01", "2024-12-31", freq="D")

    records: list[dict] = []
    for origin, dest in ROUTES:
        base_price = ROUTE_BASE_PRICES[(origin, dest)]
        for carrier in CARRIERS:
            carrier_mult = CARRIER_MULTIPLIERS[carrier]
            for date in dates:
                doy = date.day_of_year
                seasonal = _seasonal_factor(doy)
                holiday = 1.25 if _is_holiday(date.month, date.day) else 1.0
                dow = DOW_FACTORS[date.weekday()]
                noise = rng.normal(0, 15)
                price = base_price * carrier_mult * seasonal * holiday * dow + noise
                price = float(np.clip(price, 50.0, 2000.0))
                records.append(
                    {
                        "origin": origin,
                        "destination": dest,
                        "date": date.date(),
                        "price": round(price, 2),
                        "carrier": carrier,
                    }
                )

    prices_df = pd.DataFrame(records)

    # ------------------------------------------------------------------ #
    # Inject labeled anomalies — 6 per route (3 spikes + 3 dips)
    # ------------------------------------------------------------------ #
    anomaly_records: list[dict] = []
    modified_indices: set[int] = set()

    for origin, dest in ROUTES:
        route_mask = (prices_df["origin"] == origin) & (prices_df["destination"] == dest)
        route_indices = prices_df.index[route_mask].tolist()

        chosen_spike = rng.choice(route_indices, size=3, replace=False)
        chosen_dip = rng.choice(
            [i for i in route_indices if i not in set(chosen_spike)], size=3, replace=False
        )

        for idx in chosen_spike:
            if idx in modified_indices:
                continue
            multiplier = rng.uniform(2.5, 4.0)
            new_price = float(np.clip(prices_df.at[idx, "price"] * multiplier, 50.0, 2000.0))
            prices_df.at[idx, "price"] = round(new_price, 2)
            modified_indices.add(idx)
            row = prices_df.loc[idx]
            anomaly_records.append(
                {
                    "origin": row["origin"],
                    "destination": row["destination"],
                    "date": row["date"],
                    "carrier": row["carrier"],
                    "true_label": 1,
                    "anomaly_type": "spike",
                }
            )

        for idx in chosen_dip:
            if idx in modified_indices:
                continue
            multiplier = rng.uniform(0.15, 0.35)
            new_price = float(np.clip(prices_df.at[idx, "price"] * multiplier, 50.0, 2000.0))
            prices_df.at[idx, "price"] = round(new_price, 2)
            modified_indices.add(idx)
            row = prices_df.loc[idx]
            anomaly_records.append(
                {
                    "origin": row["origin"],
                    "destination": row["destination"],
                    "date": row["date"],
                    "carrier": row["carrier"],
                    "true_label": 1,
                    "anomaly_type": "dip",
                }
            )

    # Sample ~300 non-anomaly rows
    normal_pool = prices_df.index.difference(list(modified_indices))
    normal_sample_idx = rng.choice(normal_pool, size=300, replace=False)
    for idx in normal_sample_idx:
        row = prices_df.loc[idx]
        anomaly_records.append(
            {
                "origin": row["origin"],
                "destination": row["destination"],
                "date": row["date"],
                "carrier": row["carrier"],
                "true_label": 0,
                "anomaly_type": "normal",
            }
        )

    labels_df = pd.DataFrame(anomaly_records)

    prices_path = out / "flight_prices.csv"
    labels_path = out / "labeled_anomalies.csv"

    prices_df.to_csv(prices_path, index=False)
    labels_df.to_csv(labels_path, index=False)

    return str(prices_path.resolve()), str(labels_path.resolve())


if __name__ == "__main__":
    prices_path, labels_path = generate_data()
    print(f"Prices  → {prices_path}")
    print(f"Labels  → {labels_path}")
