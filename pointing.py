"""
Read the observing logs: where each telescope was pointing, and when

Observing logs record pointing as segments -- a telescope sits on one
RA/Dec from a start time to a stop time, then moves on. pointing.py
turns a log into one standard pointing table that later steps use to
ask "where was telescope X pointing at time t?"

Real logs are not available yet, so if no log file is given we ASSUME
every telescope tracks the Crab Nebula (M1) for the whole recording
window, 08:30 -> 12:30 UTC.


Standard output columns:
    telescope: telescope name
    start: UTC datetime the segment begins (inclusive)
    stop: UTC datetime the segment ends (exclusive)
    target: target name ("" if unknown)
    ra_deg, dec_deg: ICRS (J2000) pointing centre, degrees


Expected log file (.csv), one row per segment:
    telescope,start_utc,stop_utc,target,ra_deg,dec_deg
    tel1,2026-10-08 08:30,2026-10-08 12:30,crab,83.63308,22.01450


Usage:
    # no logs yet -> assume the Crab Nebula from 08:30 to 12:30 UTC
    python pointing.py --night 2026-10-08

    # a real observing log
    python pointing.py --night 2026-10-08 --log data/raw/palomar_2026-10-08_obslog.csv

"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


SITE_NAME = "palomar"
CLEAN_DIR = Path("data/clean")

TELESCOPES = ("tel1",)

# Crab Nebula (M1), ICRS: RA 05h34m31.94s, Dec +22d00m52.2s
CRAB_RA_DEG = 83.63308
CRAB_DEC_DEG = 22.01450

# the assumed recording window, UTC, on the night's date
RECORDING_START = "08:30"
RECORDING_STOP = "12:30"

OUTPUT_COLUMNS = ["telescope", "start", "stop", "target", "ra_deg", "dec_deg"]


def parse_utc(value):
    """Accept a string or Timestamp; return a UTC Timestamp."""
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def assumed_log(night, telescopes=TELESCOPES):
    """Placeholder log: every telescope on the Crab for the whole recording window."""

    start = parse_utc(f"{night} {RECORDING_START}")
    stop = parse_utc(f"{night} {RECORDING_STOP}")
    return pd.DataFrame({
        "telescope": list(telescopes),
        "start_utc": start,
        "stop_utc": stop,
        "target": "crab",
        "ra_deg": CRAB_RA_DEG,
        "dec_deg": CRAB_DEC_DEG,
    })


def load_log(log_path):
    """Read an observing log .csv (format in the module docstring)."""
    return pd.read_csv(log_path)


def convert_types(df):
    """Make every column the type later steps expect"""

    missing = [c for c in ("telescope", "start_utc", "stop_utc", "ra_deg", "dec_deg")
               if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.rename(columns={"start_utc": "start", "stop_utc": "stop"}).copy()
    df["start"] = pd.to_datetime(df["start"], utc=True)
    df["stop"] = pd.to_datetime(df["stop"], utc=True)
    df["telescope"] = df["telescope"].astype("string").str.strip()
    df["target"] = (df["target"].astype("string").str.strip().fillna("")
                    if "target" in df else "")
    for col in ("ra_deg", "dec_deg"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


def clean_rows(df):
    """Drop segments that cannot be used, as well as why each was dropped"""

    log = {"rows_in": len(df)}

    def drop(mask, reason):
        nonlocal df
        log[reason] = mask.sum()
        df = df[~mask]

    drop(df["start"].isna() | df["stop"].isna()
         | (df["telescope"].fillna("") == ""), "missing_time_or_telescope")
    drop(df["ra_deg"].isna() | df["dec_deg"].isna(), "missing_ra_dec")
    drop(~df["ra_deg"].between(0, 360) | ~df["dec_deg"].between(-90, 90), "bad_ra_dec")
    drop(df["stop"] <= df["start"], "stop_before_start")

    # a telescope can only point one way at a time
    df = df.sort_values(["telescope", "start"]).reset_index(drop=True)
    prev_stop = df.groupby("telescope")["stop"].shift()
    overlaps = int((df["start"] < prev_stop).sum())
    if overlaps:
        raise ValueError(f"{overlaps} log segments overlap the previous one "
                         "for the same telescope")

    log["rows_out"] = len(df)
    return df, log


def pointing_at(pointing, telescope, times):
    """
    RA/Dec of `telescope` at each of `times` (UTC).

    Returns a DataFrame indexed like `times` with target, ra_deg, dec_deg;
    rows are NaN where the telescope was not on any logged segment.
    """

    times = pd.Series(pd.to_datetime(times, utc=True)).reset_index(drop=True)
    segs = pointing[pointing["telescope"] == telescope].sort_values("start")
    out = pd.DataFrame({"time": times, "target": pd.NA,
                        "ra_deg": np.nan, "dec_deg": np.nan})
    if segs.empty:
        return out

    # last segment starting at or before each time, kept only if it hasn't stopped
    i = np.searchsorted(segs["start"].values, times.values, side="right") - 1
    valid = i >= 0
    seg = segs.iloc[np.clip(i, 0, None)].reset_index(drop=True)
    valid &= (times < seg["stop"]).values
    for col in ("target", "ra_deg", "dec_deg"):
        out.loc[valid, col] = seg.loc[valid, col].values
    return out


#------------------- running it all -------------------


def build_pointing(night, log_path=None, out_dir=CLEAN_DIR):
    night = pd.Timestamp(night).strftime("%Y-%m-%d")
    if log_path:
        source, raw = "observing_log", load_log(log_path)
    else:
        source, raw = "assumed_crab", assumed_log(night)

    df = convert_types(raw)
    df, log = clean_rows(df)
    df = df[OUTPUT_COLUMNS]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{SITE_NAME}_{night}_pointing.parquet"
    df.to_parquet(out_path, index=False)

    print(f"Source : {source}" + (f"  ({log_path})" if log_path else
          f"  (Crab Nebula, {RECORDING_START} -> {RECORDING_STOP} UTC)"))
    for reason, n in log.items():
        if reason not in ("rows_in", "rows_out") and n:
            print(f"  dropped {n:>6}  {reason}")
    for _, r in df.iterrows():
        print(f"  {r['telescope']:<8} {r['start']} -> {r['stop']}  "
              f"{r['target'] or '?':<8} RA {r['ra_deg']:9.5f}  Dec {r['dec_deg']:+9.5f}")

    log.update({"source": source, "log_file": str(log_path) if log_path else None,
                "night": night, "telescopes": sorted(df["telescope"].unique().tolist())})
    out_path.with_suffix(".json").write_text(json.dumps(log, indent=2, default=int))
    print(f"Kept   : {log['rows_out']} segments, {len(log['telescopes'])} telescope(s)")
    print(f"Saved  : {out_path}")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build one night's telescope pointing table")
    p.add_argument("--night", required=True, help='UTC date, e.g. "2026-10-08"')
    p.add_argument("--log", help="observing log .csv; omit to assume the Crab Nebula")
    a = p.parse_args()
    build_pointing(a.night, a.log)
