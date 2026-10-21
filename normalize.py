"""
Turn the raw flight data into one standard track table

fetch.py saves the data received from OpenSky as it was sent. 
normalize.py will convert it into one format every later step
uses, nothing later on needs to know where the data came from 


Standard output columns:
    time: UTC datetime
    icao24: aircraft hex id, lowercase  e.g. "a1b2c3"
    callsign: flight number, stripped ("" if unknown)
    lat, lon: degrees
    alt_m: altitude in meters
    alt_source: "geo" or "baro" --which altitude was used
    speed_m_s: speed in meters per second
    heading_deg: direction of travel degrees clockwise from north
    vrate_ms: climb (+) / descent (-) rate, m/s


Usage: 
    python normalize.py data/raw/palomar_2026-10-08_opensky.parquet 


"""



import argparse
import json
from pathlib import Path 

import numpy as np
import pandas as pd 



CLEAN_DIR = Path("data/clean") 

MIN_ALT_M = 0.0
MAX_ALT_M = 20_000.0

OUTPUT_COLUMNS = ["time", "icao24", "callsign", "lat", "lon",
                  "alt_m", "alt_source", "speed_ms", "heading_deg", "vrate_ms"]


SOURCE_COLUMNS = {
    "opensky_trino": {
        "time": "time", "icao24": "icao24", "callsign": "callsign",
        "lat": "lat", "lon": "lon",
        "geoaltitude": "alt_geo_m", "baroaltitude": "alt_baro_m",
        "velocity": "speed_ms", "heading": "heading_deg", "vertrate": "vrate_ms",
        "onground": "onground",
    },
}

def load_raw(raw_path):
    """Read the raw parquet file and its .json metadata (written in fetch.py)"""

    raw_path = Path(raw_path)
    meta_path = raw_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    df = pd.read_parquet(raw_path)
    return df, meta

def rename_columns(df, source):
    """Rename the source's columns to our names, drop anything we don't use"""

    mapping = SOURCE_COLUMNS[source]
    missing = [c for c in ("time", "icao24", "lat", "lon") if c not in df.columns] 
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    keep = {old: new for old, new in mapping.items() if old in df.columns}
    return df[list(keep)].rename(columns=keep)

def convert_types(df):
    """
    Make every column the type later steps expect 
    
    """

    df = df.copy()

    # Time is in Unix seconds (raw SQL) or datetimes (history()) -> UTC datetime

    if pd.api.types.is_numeric_dtype(df["time"]):
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    else:
        df["time"] = pd.to_datetime(df["time"], utc=True)

    df["icao24"] = df["icao24"].astype("string").str.strip().str.lower()
    df["callsign"] = (df["callsign"].astype("string").str.strip().fillna("") 
                      if "callsign" in df else"")
    
    for col in ["lat", "lon", "alt_geo_m", "alt_baro_m", "speed_ms", "heading_deg", "vrate_ms"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    
    if "onground" in df:
        df["onground"] = df["onground"].astype(bool)

    return df

def choose_altitude(df):
    """
    Prefer to use GPS(geo) altitude if available, otherwise fall back on barometric altitude

    Geometric altitude is height above the WGS84 ellipsoid, the same
    reference astropy uses, so the geometry step needs it.
    Barometric altitude assumes standard air and can be off by 100s of m.
    
    """

    df = df.copy()

    geo = df.get("alt_geo_m", pd.Series(np.nan, index=df.index))
    baro = df.get("alt_baro_m", pd.Series(np.nan, index=df.index))

    df["alt_m"] = geo.where(geo.notna(), baro)
    df["alt_source"] = np.where(geo.notna(), "geo",
                                np.where(baro.notna(), "baro", ""))
    
    return df

def clean_rows(df, bounds=None):
    """Drop rows that cannot be used, as well as why each was dropped"""

    log = {"rows_in": len(df)}

    def drop(mask, reason):
        nonlocal df
        log[reason] = mask.sum()
        df = df[~mask]

    
    drop(df["time"].isna() | df["lat"].isna() | df["lon"].isna()
         | (df["icao24"].fillna("") == ""), "missing_time_or_position")
    drop(df["alt_m"].isna(), "missing_altitude")
    drop((df["alt_m"] < MIN_ALT_M) | (df["alt_m"] > MAX_ALT_M), "bad_altitude")
    drop((df["lat"].abs() > 90) | (df["lon"].abs() > 180), "bad_lat_lon")
    if bounds:
        w, s, e, n = bounds
        drop(~df["lat"].between(s, n) | ~df["lon"].between(w, e), "outside_bounds")
    if "onground" in df:
        drop(df["onground"], "on_ground")
    dupes = df.duplicated(subset=["icao24", "time"], keep="first")
    drop(dupes, "duplicate_reports")
 
    log["rows_out"] = len(df)
    return df, log

def tidy(df):
    """Sort, fill in callsigns within each aircraft, keep standard columns"""

    df = df.sort_values(["icao24", "time"]).reset_index(drop=True)
    # a callsign is sometimes missing on some reports -- copy it within the aircraft

    df["callsign"] = (df["callsign"].replace("", pd.NA)
                      .groupby(df["icao24"]).transform(lambda x: x.ffill().bfill())
                      .fillna(""))
    
    for col in OUTPUT_COLUMNS:
        if col not in df:
            df[col] = np.nan
    
    return df[OUTPUT_COLUMNS]



#------------------- running it all -------------------


def normalize(raw_path, out_dir=CLEAN_DIR):
    raw_path = Path(raw_path)
    df, meta = load_raw(raw_path)
    source = meta.get("source", "opensky_trino")

    df = rename_columns(df, source)
    df = convert_types(df)
    df = choose_altitude(df)
    df, log = clean_rows(df, meta.get("bounds_wsen"))
    df = tidy(df)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = raw_path.stem.replace(f"_{source.split('_')[0]}", "")   # palomar_2026-09-29
    out_path = out_dir / f"{stem}_tracks.parquet"
    df.to_parquet(out_path, index=False)


    print(f"Read   : {raw_path}  ({log['rows_in']} rows)")
    for reason, n in log.items():
        if reason not in ("rows_in", "rows_out") and n:
            print(f"  dropped {n:>6}  {reason}")
 
    log.update({"source": source, "raw_file": str(raw_path),
                "aircraft": int(df["icao24"].nunique()),
                "alt_source_counts": df["alt_source"].value_counts().to_dict()})
    out_path.with_suffix(".json").write_text(json.dumps(log, indent=2, default=int))
    print(f"Kept   : {log['rows_out']} rows, {log['aircraft']} aircraft")
    print(f"Saved  : {out_path}")
    return out_path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Normalize one night of raw flight data")
    p.add_argument("raw_path", help="raw .parquet written by fetch.py")
    a = p.parse_args()
    normalize(a.raw_path)


