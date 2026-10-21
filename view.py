"""
view.py -- quick look at a raw or clean flight-data file.

Usage:
    python view.py data/raw/palomar_2026-09-27_opensky.parquet
    python view.py data/clean/palomar_2026-10-08_tracks.parquet

    # every row in a 10-minute slice (times are UTC)
    python view.py data/raw/palomar_2026-10-08_opensky.parquet --start "2026-10-08 11:17"
    python view.py data/raw/palomar_2026-10-08_opensky.parquet --start "2026-10-08 11:17" --minutes 5

    # every row in the file
    python view.py data/raw/palomar_2026-10-08_opensky.parquet --all
"""

import argparse

import pandas as pd

p = argparse.ArgumentParser(description="Quick look at a flight-data file")
p.add_argument("path", help="raw or clean .parquet file")
p.add_argument("--start", help='UTC start of the slice to show, e.g. "2026-10-08 11:17"')
p.add_argument("--minutes", type=float, default=10.0,
               help="length of the slice in minutes (default 10)")
p.add_argument("--all", action="store_true", help="print every row, not just the first 20")
a = p.parse_args()

df = pd.read_parquet(a.path)

# raw files store time as Unix seconds; clean files already have datetimes
if pd.api.types.is_numeric_dtype(df["time"]):
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)

if a.start:
    start = pd.Timestamp(a.start)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    stop = start + pd.Timedelta(minutes=a.minutes)
    file_range = f"{df['time'].min()} -> {df['time'].max()}"
    df = df[(df["time"] >= start) & (df["time"] < stop)]
    if df.empty:
        raise SystemExit(f"no rows in {start} -> {stop}; file covers {file_range}")

show_all = a.all or a.start
if show_all:
    df = df.sort_values(["time", "icao24"]).reset_index(drop=True)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_rows", None if show_all else 60)

print(df if show_all else df.head(20))
print(f"\n{len(df)} rows, {df['icao24'].nunique()} aircraft")
print(f"time range: {df['time'].min()} -> {df['time'].max()}")

print("\nreports per aircraft (top 10):")
counts = (df.assign(callsign=df["callsign"].fillna("").str.strip())
            .groupby(["icao24", "callsign"]).size()
            .sort_values(ascending=False).head(10))
print(counts)
