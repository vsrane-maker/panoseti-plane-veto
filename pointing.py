"""
pointing.py -- turn observing_logs.db into a table of where the telescopes pointed.

For each run (row) it gives start/end in UTC and the RA/Dec of the pointing
centre = target position + wobble offset.

Usage:
    python pointing.py observing_logs.db                       # all runs
    python pointing.py observing_logs.db --date 2026-10-20
    python pointing.py observing_logs.db -o data/pointing.csv
    python pointing.py observing_logs.db --start "2026-10-20 08:00" --stop "2026-10-20 11:00"

LIMITS (read these):
  * The database stores only the target name and EAST/WEST, NOT RA/Dec.
    RA/Dec here is computed: catalogue position + a wobble offset.
    Catalogue positions come from target_coords.db, then TARGETS, then Sesame.
  * WOBBLE_DEG is a PLACEHOLDER (0). Get the real value and direction from Jerome.
  * The offset direction (EAST = +RA) is an ASSUMPTION. Confirm it too.
  * It cannot see mount errors (e.g. the 5-6' Dec drift on 10/20) -- only mount logs can.
"""
import argparse
import functools
import os
import sqlite3

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ settings
DB_PATH = "data/observingLogs/observing_logs.db"
COORDS_DB_PATH = "data/observingLogs/target_coords.db"   # target_name -> ra_deg, dec_deg

WOBBLE_DEG = 0.0          # <-- PLACEHOLDER. Size of the wobble offset, in degrees on the sky.
EAST_IS_PLUS_RA = True    # <-- ASSUMPTION: "EAST" wobble moves the pointing toward larger RA.

# Targets missing from target_coords.db. J2000 positions in degrees (ICRS).
# Verify against SIMBAD before trusting.
TARGETS = {
    "LSI +61 303":  (40.13192, 61.22933),
}


# CDS Sesame name resolver: tries SIMBAD, then NED, then VizieR, and returns
# ICRS J2000 RA/Dec. Older astropy (5.2, the last for Python 3.8) still has the
# retired cdsweb.u-strasbg.fr address and a plain-http Harvard mirror built in,
# so the current https servers are given explicitly, tried in this order.
SESAME_URLS = [
    "https://cds.unistra.fr/cgi-bin/nph-sesame/",
    "https://vizier.cfa.harvard.edu/viz-bin/nph-sesame/",
]
SESAME_TIMEOUT_S = 20


@functools.lru_cache(maxsize=None)     # read the file once
def load_target_coords(path=COORDS_DB_PATH):
    """
    target_coords.db as {lower-case name: (ra_deg, dec_deg, status)}.

    status is ok | not_found | error | skipped; "skipped" marks names that
    aren't sky positions (Darks, Focus, ...). Missing file -> empty dict.
    """
    if not os.path.isfile(path):
        print(f"WARNING: no target coordinate database at {path}; using TARGETS and Sesame only")
        return {}
    con = sqlite3.connect(path)
    rows = con.execute("SELECT target_name, ra_deg, dec_deg, status FROM target_coords").fetchall()
    con.close()
    return {" ".join(str(n).split()).lower(): (ra, dec, str(status).strip().lower())
            for n, ra, dec, status in rows}


@functools.lru_cache(maxsize=None)     # one Sesame lookup per name, not per run
def target_radec(name):
    """
    Catalogue RA/Dec in degrees. Looked up in order:
        1. target_coords.db   (names it marks "skipped" get no coordinates)
        2. TARGETS above
        3. Sesame (SIMBAD / NED / VizieR) -- needs internet
    """
    key = " ".join(str(name).split())
    ra, dec, status = load_target_coords().get(key.lower(), (None, None, None))
    if status == "ok" and ra is not None and dec is not None:
        return float(ra), float(dec)
    if status == "skipped":
        return (np.nan, np.nan)
    for k, v in TARGETS.items():
        if k.lower() == key.lower():
            return v
    try:
        from astropy.coordinates import SkyCoord, name_resolve
        from astropy.utils.data import conf as data_conf
        with name_resolve.sesame_url.set(SESAME_URLS), \
             name_resolve.sesame_database.set("all"), \
             data_conf.set_temp("remote_timeout", SESAME_TIMEOUT_S):
            c = SkyCoord.from_name(key)           # needs internet
        return float(c.ra.deg), float(c.dec.deg)
    except Exception as e:
        print(f"WARNING: Sesame lookup failed for {key!r}: {type(e).__name__}: {e}")
        return (np.nan, np.nan)


def apply_wobble(ra, dec, side):
    """Shift the pointing by WOBBLE_DEG along RA, toward EAST or WEST."""
    sign = {"EAST": 1, "WEST": -1}.get(str(side).strip().upper(), 0)
    if not EAST_IS_PLUS_RA:
        sign = -sign
    # one degree on the sky along RA is 1/cos(dec) degrees of RA
    return (ra + sign * WOBBLE_DEG / np.cos(np.radians(dec))) % 360, dec


def to_utc(date, clock):
    """Combine ut_date with a start/end value that may be a full timestamp or just a time."""
    s = str(clock).strip()
    ts = pd.to_datetime(s, utc=True, errors="coerce") if len(s) > 8 else pd.NaT
    if pd.isna(ts):                                  # just "03:23:17" -> attach the date
        ts = pd.to_datetime(f"{date} {s}", utc=True, errors="coerce")
    return ts


def load_runs(db_path=DB_PATH, date=None, start=None, stop=None):
    """
    Pointing table for every run in the log, or only those on `date`, or only
    those overlapping the UTC window [start, stop) -- clipped to that window.
    """
    if not os.path.isfile(db_path):       # sqlite3.connect() would silently create an empty file
        raise SystemExit(f"No such file: {db_path}  (current folder: {os.getcwd()})")
    con = sqlite3.connect(db_path)
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    if "observing_logs" not in tables:
        con.close()
        raise SystemExit(f"{db_path} has no 'observing_logs' table (tables found: {tables}). "
                         f"Wrong file? Size is {os.path.getsize(db_path)} bytes.")
    df = pd.read_sql("SELECT * FROM observing_logs", con)
    con.close()
    if date:
        df = df[df["ut_date"] == date]

    # pd.to_datetime keeps the datetime dtype even when no rows matched
    df["start_utc"] = pd.to_datetime([to_utc(d, t) for d, t in zip(df["ut_date"], df["start_ut"])], utc=True)
    df["end_utc"] = pd.to_datetime([to_utc(d, t) for d, t in zip(df["ut_date"], df["end_ut"])], utc=True)
    # a run that ends "before" it starts crossed midnight UT
    wrapped = df["end_utc"] < df["start_utc"]
    df.loc[wrapped, "end_utc"] += pd.Timedelta(days=1)

    if start is not None or stop is not None:
        start = pd.Timestamp(start or df["start_utc"].min())
        stop = pd.Timestamp(stop or df["end_utc"].max())
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        stop = stop.tz_localize("UTC") if stop.tzinfo is None else stop.tz_convert("UTC")
        df = df[(df["end_utc"] > start) & (df["start_utc"] < stop)].copy()
        df["start_utc"] = df["start_utc"].clip(lower=start)
        df["end_utc"] = df["end_utc"].clip(upper=stop)

    coords = df["target"].map(target_radec)
    df["target_ra"] = [c[0] for c in coords]
    df["target_dec"] = [c[1] for c in coords]
    pts = [apply_wobble(r, d, s) for r, d, s in
           zip(df["target_ra"], df["target_dec"], df["pointing_side"])]
    df["ra_deg"] = [p[0] for p in pts]
    df["dec_deg"] = [p[1] for p in pts]

    cols = ["ut_date", "obs_id", "site", "target", "start_utc", "end_utc",
            "pointing_side", "target_ra", "target_dec", "ra_deg", "dec_deg"]
    return df[cols].sort_values("start_utc").reset_index(drop=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Pointing table from observing_logs.db")
    p.add_argument("db")
    p.add_argument("--date", help="only this UT date, e.g. 2026-10-20")
    p.add_argument("--start", help='only runs overlapping this UTC window, e.g. "2026-10-16 08:00"')
    p.add_argument("--stop", help='end of that window, e.g. "2026-10-16 13:00"')
    p.add_argument("-o", "--out", help="save as CSV")
    a = p.parse_args()

    runs = load_runs(a.db, a.date, a.start, a.stop)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    print(runs.to_string())
    if WOBBLE_DEG == 0:
        print("\nNOTE: WOBBLE_DEG = 0, so ra_deg/dec_deg equal the target position (no wobble applied).")
    if runs["target_ra"].isna().any():
        print("WARNING: some targets had no coordinates:",
              runs.loc[runs["target_ra"].isna(), "target"].unique().tolist())
    if a.out:
        runs.to_csv(a.out, index=False)
        print(f"Saved {a.out}")