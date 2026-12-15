"""
Goal is to download one night's worth of aircraft data from OpenSky Network 

This step only retrieves the data and saves it untouched; Covering the units and column names
will be done in step two (normalize.py)


Usages: 
    python fetch.py --start "2026-10-16 08:00" --stop "2026-10-16 13:00"
    python fetch.py --start "2026-10-08 11:50" --stop "2026-10-08 12:00" --dry-run to test 
    without needing OpenSky


Requires:
    pip install pyopensky pandas pyarrow
    An approved OpenSky Account (pyopensky asks for credentials on first run) 

"""
import os
import argparse
import json
import math 
from datetime import datetime, timezone
from pathlib import Path 

import pandas as pd 

def load_env(path=Path(__file__).parent / ".env"):
    """Copy KEY=VALUE lines from .env into environment (if the file exists)"""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("").strip(""))


load_env()


SITE_NAME = "palomar"
SITE_LAT_DEG = 33.35600
SITE_LON_DEG = -116.86300
SITE_HEIGHT_M = 1706

MAX_AIRCRAFT_ALT_M = 13_500.0
MIN_FOV_ELEVATION_DEG = 20.0
EXTRA_MARGIN_KM = 10.0
MAX_WINDOW_HOURS = 16.0

RAW_DIR = Path("data/raw")

#columns needed from the OpenSky Data
COLUMNS = ("time", "icao24", "callsign", "lat", "lon",
           "baroaltitude", "geoaltitude", "velocity", "heading",
           "vertrate", "onground")


def search_radius_km():
    """
    Farthest horizontal distance from the site at which a plane could appear in any FOV

    A plane at height h above the site appears at elevation >= e only if it is within 
    h / tan(e) horizontally 
    """

    height_above_site_km = (MAX_AIRCRAFT_ALT_M - SITE_HEIGHT_M) / 1000
    horizontal_distance = height_above_site_km / math.tan(math.radians(MIN_FOV_ELEVATION_DEG))
    
    return horizontal_distance + EXTRA_MARGIN_KM
    


def bounding_box(lat_deg, lon_deg, radius_km):
    """ (west, south, east, north) bounding box around a poitn -- pyopensky's order."""

    dlat = radius_km / 111.32
    dlon = radius_km / (111.32 * math.cos(math.radians(lat_deg)))
    return (lon_deg - dlon, lat_deg - dlat, lon_deg + dlon, lat_deg + dlat)




def parse_utc(value):
    """Accept a string or Timestamp; return a UTC Timestamp."""
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")




def build_sql(t0, t1, bounds):
    """SQL for all airborne aircrafts in [t0, t1) inside `bounds`.
    t0 and t1 are Unix seconds (ints). The `hour` condition is OpenSky's partition filter
    and it must ALWAYS be present
    
    """

    west, south, east, north = (float(b) for b in bounds)
    t0, t1, = int(t0), int(t1)
    hour0 = t0 - t0 % 3600 #rounding down to the start of the hour
    return f"""
SELECT {", ".join(COLUMNS)}
FROM state_vectors_data4
WHERE hour >= {hour0} AND hour < {t1}
AND time >= {t0} AND time < {t1}
AND lat BETWEEN {south:.5f} AND {north:.5f}
AND lon BETWEEN {west:.5f} AND {east:.5f}
AND onground = false

"""


def hour_chunks(start, stop):
    """Split start and stop into pieces that stay within one hour."""
    t, end = int(start.timestamp()), int(stop.timestamp())
    while t < end:
        nxt = min(t - t % 3600 + 3600, end)
        yield t, nxt
        t = nxt

def fetch_night(start, stop, dry_run=False):
    start, stop = parse_utc(start), parse_utc(stop)
    hours = (stop - start).total_seconds() / 3600 
    if not 0 < hours <= MAX_WINDOW_HOURS:
        raise ValueError(f"window is {hours:.1f} h; expected 0-{MAX_WINDOW_HOURS} h")
    
    radius = search_radius_km()
    bounds = bounding_box(SITE_LAT_DEG, SITE_LON_DEG, radius)
    print(f"Window : {start} -> {stop} ({hours:.1f} h)")
    print(f"Radius : {radius:.1f} km")
    print(f"Bounds : W {bounds[0]:.3f}  S {bounds[1]:.3f}  "
          f"E {bounds[2]:.3f}  N {bounds[3]:.3f}")
    
    chunks = list(hour_chunks(start, stop))
    print(f"Queries: {len(chunks)} (one per hour)")
    if dry_run:
        print("First query:" + build_sql(*chunks[0], bounds))
        return None
    
    #Run one SQl query per hour (small, fast queries as OpenSky recommends)

    from pyopensky.trino import Trino 
    trino = Trino()
    pieces = []
    for i, (t0, t1) in enumerate(chunks, 1):
        print(f" [{i}/{len(chunks)}] {pd.Timestamp(t0, unit='s')} ... ", flush=True)
        piece = trino.query(build_sql(t0, t1, bounds))
        if piece is not None and not piece.empty:
            pieces.append(piece)
    df = pd.concat(pieces, ignore_index=True) if pieces else None

    night = start.strftime("%Y-%m-%d")
    if hours < 1:
        # short test pulls get their own file so they don't overwrite the night's data
        night += f"_{start:%H%M}-{stop:%H%M}"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    data_path = RAW_DIR / f"{SITE_NAME}_{night}_opensky.parquet"
    meta_path = RAW_DIR / f"{SITE_NAME}_{night}_opensky.json"


    if df is None or df.empty:
        status, n_rows, n_aircraft = "empty", 0, 0
    else:
        
        df.to_parquet(data_path, index=False)
        status, n_rows, n_aircraft = "ok", len(df), int(df["icao24"].nunique())

    meta = {
        "source": "opensky_trino",
        "site": SITE_NAME,
        "start_utc": start.isoformat(),
        "stop_utc": stop.isoformat(),
        "bounds_wsen": bounds,
        "radius_km": round(radius, 2),
        "status": status,
        "rows": n_rows,
        "aircraft": n_aircraft,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }

    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Status : {status}  ({n_rows} rows, {n_aircraft} aircraft)")
    print(f"Saved  : {data_path if status == 'ok' else '(no data file)'} + {meta_path}")
    # None when there was no data, so callers never pick up an older file for the same night
    return data_path if status == "ok" else None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fetch one night of OpenSky data")
    p.add_argument("--start", required=True, help='UTC, e.g. "2026-09-28 02:00"')
    p.add_argument("--stop", required=True, help='UTC, e.g. "2026-09-28 13:00"')
    p.add_argument("--dry-run", action="store_true",
                   help="print the search area without querying OpenSky")
    a = p.parse_args()
    fetch_night(a.start, a.stop, dry_run=a.dry_run)

