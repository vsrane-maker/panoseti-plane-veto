"""
Find when aircraft fly through the patch of sky the telescope is observing

geometry.py gives every aircraft report an RA / Dec as seen from the dome.
veto.py checks each report against the target: a PANOSETI telescope sees a
10 x 10 degree patch, so a report counts as interference if it lands within
+-7 degrees of the target (5 degrees plus a safety margin) on both axes.

Consecutive in-patch reports from the same aircraft are grouped into one
interval -- the time it entered the patch and the time it left.


The +-7 degree test is done on the tangent plane centred on the target
(the flat projection a camera sees), so it is a true square on the sky:
    xi: offset along RA (east +), degrees
    eta: offset along Dec (north +), degrees
Simply comparing RA - RA_target would make the patch too narrow away from
the celestial equator, since lines of RA bunch together towards the poles.

Until pointing.py is ready the target is fixed for the whole file
(default: the Crab Nebula).


Output columns (one row per aircraft pass through the patch):
    icao24, callsign: which aircraft
    enter_time: UTC time of its first report inside the patch
    exit_time: UTC time of its last report inside the patch
    duration_s: exit_time - enter_time, seconds
    n_reports: number of reports inside the patch
    closest_x_deg, closest_y_deg: offset from the target along RA (east +) and
        Dec (north +) at the report closest to the target during the pass
    alt_deg, range_km: elevation and distance of the plane at that closest point


Usage:
    python veto.py data/clean/palomar_2026-10-16_sky.parquet
    python veto.py data/clean/palomar_2026-10-16_sky.parquet --target m42 --ra 83.822 --dec -5.391

"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


VETO_DIR = Path("data/veto")

# Crab Nebula (M1), ICRS: RA 05h34m31.94s, Dec +22d00m52.2s
CRAB_RA_DEG = 83.63308
CRAB_DEC_DEG = 22.01450

# PANOSETI field of view is 10 x 10 deg; +-5 instead of +-7 to be safe
HALF_WIDTH_DEG = 5.0

# in-patch reports further apart than this start a new interval
# (the plane may have left and come back while OpenSky had no coverage)
MAX_GAP_S = 60.0

OUTPUT_COLUMNS = ["icao24", "callsign", "enter_time", "exit_time", "duration_s",
                  "n_reports", "closest_x_deg", "closest_y_deg", "alt_deg", "range_km"]


def offsets_from_target(ra_deg, dec_deg, ra0_deg, dec0_deg):
    """
    Tangent-plane offsets (xi, eta, in tangent units) and angular separation
    (degrees) of each RA / Dec from the target at (ra0, dec0).

    cos_c <= 0 means the point is 90 deg or more from the target; the
    projection is meaningless there, so those points are never in the patch.
    """

    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    ra0, dec0 = np.radians(ra0_deg), np.radians(dec0_deg)
    dra = ra - ra0

    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(dra)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = np.cos(dec) * np.sin(dra) / cos_c
        eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(dra)) / cos_c
    sep = np.degrees(np.arccos(np.clip(cos_c, -1, 1)))
    return xi, eta, cos_c, sep


def flag_in_patch(df, ra0, dec0, half_width=HALF_WIDTH_DEG):
    """Add xi_deg, eta_deg, sep_deg and in_patch columns to the sky table."""

    df = df.copy()
    xi, eta, cos_c, sep = offsets_from_target(df["ra_deg"].values, df["dec_deg"].values,
                                              ra0, dec0)
    df["xi_deg"] = np.degrees(np.arctan(xi))
    df["eta_deg"] = np.degrees(np.arctan(eta))
    df["sep_deg"] = sep

    limit = np.tan(np.radians(half_width))
    df["in_patch"] = ((cos_c > 0)
                      & (np.abs(xi) <= limit) & (np.abs(eta) <= limit)
                      & (df["alt_deg"].values > 0))    # below the horizon = behind the Earth
    return df


def find_intervals(df):
    """Group consecutive in-patch reports of each aircraft into enter / exit intervals."""

    df = df.sort_values(["icao24", "time"]).reset_index(drop=True)
    inside = df[df["in_patch"]].copy()
    if inside.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    # a new interval starts at an aircraft's first in-patch report, after an
    # out-of-patch report (row numbers not consecutive), or after a long gap
    gap_s = inside.groupby("icao24")["time"].diff().dt.total_seconds()
    left_patch = np.diff(inside.index.values, prepend=-1) != 1
    new = gap_s.isna() | (gap_s > MAX_GAP_S) | left_patch
    inside["interval"] = new.cumsum()

    closest = inside.loc[inside.groupby("interval")["sep_deg"].idxmin()].set_index("interval")
    grouped = inside.groupby("interval")
    out = pd.DataFrame({
        "icao24": grouped["icao24"].first(),
        "callsign": grouped["callsign"].first(),
        "enter_time": grouped["time"].min(),
        "exit_time": grouped["time"].max(),
        "n_reports": grouped.size(),
        "closest_x_deg": closest["xi_deg"],
        "closest_y_deg": closest["eta_deg"],
        "alt_deg": closest["alt_deg"],
        "range_km": closest["range_km"],
    })
    out["duration_s"] = (out["exit_time"] - out["enter_time"]).dt.total_seconds()
    return out.sort_values("enter_time").reset_index(drop=True)[OUTPUT_COLUMNS]


def merge_intervals(intervals):
    """Union of all intervals: the stretches of time when ANY plane was in the patch."""

    merged = []
    for start, stop in intervals.sort_values("enter_time")[["enter_time", "exit_time"]].itertuples(index=False):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    return [tuple(m) for m in merged]


#------------------- running it all -------------------


def veto(sky_path, ra0=CRAB_RA_DEG, dec0=CRAB_DEC_DEG, target="crab",
         half_width=HALF_WIDTH_DEG, out_dir=VETO_DIR):
    sky_path = Path(sky_path)
    df = pd.read_parquet(sky_path)
    df = flag_in_patch(df, ra0, dec0, half_width)
    intervals = find_intervals(df)
    merged = merge_intervals(intervals)
    vetoed_s = sum((b - a).total_seconds() for a, b in merged)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = sky_path.stem.replace("_sky", "")                  # palomar_2026-10-16
    out_path = out_dir / f"{stem}_veto.csv"
    intervals.to_csv(out_path, index=False)

    log = {"sky_file": str(sky_path), "target": target,
           "target_ra_deg": ra0, "target_dec_deg": dec0, "half_width_deg": half_width,
           "max_gap_s": MAX_GAP_S,
           "file_start": str(df["time"].min()), "file_stop": str(df["time"].max()),
           "rows_in_patch": int(df["in_patch"].sum()),
           "intervals": len(intervals),
           "aircraft": int(intervals["icao24"].nunique()),
           "vetoed_s": vetoed_s,
           "merged_intervals": [[str(a), str(b)] for a, b in merged]}
    out_path.with_suffix(".json").write_text(json.dumps(log, indent=2))

    print(f"Read   : {sky_path}  ({len(df)} rows, {df['time'].min()} -> {df['time'].max()})")
    print(f"Target : {target}  RA {ra0:.5f}  Dec {dec0:+.5f}  (+-{half_width} deg patch)")
    if intervals.empty:
        print("No aircraft entered the patch")
    else:
        pd.set_option("display.width", 200)
        print(intervals.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"Found  : {len(intervals)} intervals from {log['aircraft']} aircraft, "
          f"{vetoed_s:.0f} s of sky time vetoed")
    print(f"Saved  : {out_path}")
    return intervals


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Find aircraft passing through the observed patch of sky")
    p.add_argument("sky_path", help="_sky.parquet written by geometry.py")
    p.add_argument("--target", default="crab", help="target name for the record (default crab)")
    p.add_argument("--ra", type=float, default=CRAB_RA_DEG, help="target RA, ICRS degrees")
    p.add_argument("--dec", type=float, default=CRAB_DEC_DEG, help="target Dec, ICRS degrees")
    p.add_argument("--half-width", type=float, default=HALF_WIDTH_DEG,
                   help=f"half-width of the patch in degrees (default {HALF_WIDTH_DEG})")
    a = p.parse_args()
    if (a.ra, a.dec) != (CRAB_RA_DEG, CRAB_DEC_DEG) and a.target == "crab":
        p.error("give --target a name when using a custom --ra / --dec")
    veto(a.sky_path, a.ra, a.dec, a.target, a.half_width)
