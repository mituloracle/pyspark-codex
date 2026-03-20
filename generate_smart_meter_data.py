import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd


def build_dataset(
    n_meters: int = 1500,
    start_date: str = "2026-01-01",
    days: int = 14,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate realistic 15-minute smart-meter interval data.

    Rules:
    - 96 intervals/day per meter.
    - Randomly drops some readings to simulate missing blocks.
    - Most missing events are single 15-minute blocks.
    """
    random.seed(seed)

    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    intervals_per_day = 96
    total_intervals = days * intervals_per_day

    rows = []

    for meter_idx in range(1, n_meters + 1):
        meter_id = f"MTR{meter_idx:05d}"
        area = random.choice(["North", "South", "East", "West", "Central"])
        consumer_type = random.choice(["Residential", "Commercial", "Industrial"])

        # A stable baseline per meter
        base_load = random.uniform(0.2, 2.0) if consumer_type == "Residential" else random.uniform(1.5, 8.0)

        # Select missing points (mostly single-block missing)
        missing_points = set()
        missing_events = random.randint(int(total_intervals * 0.005), int(total_intervals * 0.02))
        for _ in range(missing_events):
            idx = random.randint(0, total_intervals - 1)
            missing_points.add(idx)

            # Rarely create 2-block gap to emulate tougher scenarios
            if random.random() < 0.08 and idx + 1 < total_intervals:
                missing_points.add(idx + 1)

        for i in range(total_intervals):
            ts = start_dt + timedelta(minutes=15 * i)

            # Daily usage curve: higher in morning/evening
            hour = ts.hour + ts.minute / 60
            day_factor = 1.0 + 0.35 * (1 if 6 <= hour <= 10 or 18 <= hour <= 23 else -0.2)

            # Weekend effect
            weekend_factor = 1.08 if ts.weekday() >= 5 else 1.0

            noise = random.uniform(-0.12, 0.12)
            usage_kwh = max(0.01, base_load * day_factor * weekend_factor + noise)

            is_missing = 1 if i in missing_points else 0
            reading_kwh = None if is_missing else round(usage_kwh, 4)

            rows.append(
                {
                    "meter_id": meter_id,
                    "area": area,
                    "consumer_type": consumer_type,
                    "timestamp": ts,
                    "interval_minutes": 15,
                    "reading_kwh": reading_kwh,
                    "is_missing": is_missing,
                }
            )

    df = pd.DataFrame(rows)
    return df


def create_outputs():
    out_dir = Path("input")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_dataset(n_meters=1500, days=14)

    # Full dataset (includes missing rows with NULL reading_kwh)
    csv_path = out_dir / "smart_meter_readings.csv"
    df.to_csv(csv_path, index=False)

    # Optional companion table with expected-vs-available status per meter/day
    df["date"] = df["timestamp"].dt.date
    dq = (
        df.groupby(["meter_id", "date"], as_index=False)
        .agg(
            expected_intervals=("timestamp", "count"),
            missing_intervals=("is_missing", "sum"),
        )
    )
    dq["completeness_pct"] = ((dq["expected_intervals"] - dq["missing_intervals"]) / dq["expected_intervals"] * 100).round(2)
    dq_path = out_dir / "smart_meter_data_quality_daily.csv"
    dq.to_csv(dq_path, index=False)

    # Excel sample for business users (first 30k rows only, easier to open)
    xlsx_path = out_dir / "smart_meter_readings_sample.xlsx"
    sample = df.head(30000).copy()
    sample.to_excel(xlsx_path, index=False, sheet_name="meter_readings")

    print(f"Created: {csv_path}")
    print(f"Created: {dq_path}")
    print(f"Created: {xlsx_path}")
    print(f"Rows in full dataset: {len(df):,}")
    print(f"Unique meters: {df['meter_id'].nunique():,}")


if __name__ == "__main__":
    create_outputs()
