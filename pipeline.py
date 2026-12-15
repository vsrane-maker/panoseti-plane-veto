"""
Run the whole plane-veto pipeline for one observing night

Chains the steps together so a night can be processed with one command:
    1. fetch.py      download raw OpenSky state vectors around Palomar
    2. normalize.py  convert them into the standard track table
    3. geometry.py   add alt / az and dome-centred RA / Dec to every report
    4. pointing.py   read the observing log: which runs fall in the window,
                     and where the telescope pointed during each one
    5. veto.py       for each run, find when aircraft cross the patch
                     around that run's pointing
    6. peaks.py      find peaks in the detector currents and flag which are
                     planes (needs data/detector/detector-currents-plot_YYYYMMDD.csv;
                     skipped if that file isn't there)

Give the UT date of the night (YYYY-MM-DD). The default observing log is first
refreshed from the server if it has changed (update_log.py); a log given with
--log is used as it is. The log is read for that date, and the OpenSky window
runs from the earliest run start to the latest run end (runs that cross
midnight UT are handled).

Only aircraft reports inside a logged run are checked; time between runs
(slewing, darks, no data taken) is ignored. Runs whose target has no known
coordinates (e.g. Darks, Focus) are skipped with a warning.

To ignore the log and hold one target for the whole window instead, give
--target NAME (looked up like the log's targets: target_coords.db, then
pointing.TARGETS, then Sesame), or --ra / --dec in ICRS degrees with --target as an optional label.
The time window still comes from the log for that date.


Usage:
    python pipeline.py 2026-10-16
    python pipeline.py 2026-10-16 --log other/observing_logs.db
    python pipeline.py 2026-10-16 --target "LSI +61 303"
    python pipeline.py 2026-10-16 --ra 83.822 --dec -5.391 --target M42

"""

import argparse
from datetime import datetime
from pathlib import Path

import fetch
import geometry
import normalize
import peaks
import pointing
import update_log
import veto


def parse_date(value):
    """Check a YYYY-MM-DD string and return it unchanged (that is how ut_date is stored)."""
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a date like 2026-10-16, got {value!r}")
    return value


def night_runs(date, log_path=pointing.DB_PATH, known_only=True):
    """Runs logged on UT `date`; with known_only, drop runs whose target has no coordinates."""

    runs = pointing.load_runs(log_path, date=date)
    if known_only:
        unknown = runs["ra_deg"].isna()
        if unknown.any():
            print("Skipping runs with no target coordinates: "
                  + ", ".join(f"{o} ({t})" for o, t in runs.loc[unknown, ["obs_id", "target"]].values))
        runs = runs[~unknown]
    return runs.reset_index(drop=True)


def night_window(runs):
    """(start, stop) UTC Timestamps covering every run: earliest start to latest end."""
    return runs["start_utc"].min(), runs["end_utc"].max()


#------------------- running it all -------------------


def run_pipeline(date, log_path=pointing.DB_PATH, ra=None, dec=None, target=None):
    """
    Process UT `date`. The fetch window comes from the observing log for that date.
    With ra / dec, hold that target for the whole window; otherwise veto each run.
    """

    if (ra is None) != (dec is None):
        raise ValueError("give both ra and dec, or neither")
    fixed = ra is not None

    if Path(log_path).resolve() == Path(pointing.DB_PATH).resolve():
        update_log.update_log(log_path)

    # read the log first: no point downloading aircraft data for a night with no runs
    runs = night_runs(date, log_path, known_only=not fixed)
    if runs.empty:
        print(f"No observing runs{'' if fixed else ' with known coordinates'} on {date} -- nothing to veto")
        return None
    start, stop = night_window(runs)
    print(f"Found {len(runs)} observing runs on {date}: {start:%Y-%m-%d %H:%M:%S} -> {stop:%Y-%m-%d %H:%M:%S} UTC")
    if fixed:
        runs = None

    print("\n=== 1/5 fetch")
    raw_path = fetch.fetch_night(start, stop)
    if raw_path is None:
        print("No aircraft data for this window -- nothing to veto")
        return None

    print("\n=== 2/5 normalize")
    tracks_path = normalize.normalize(raw_path)

    print("\n=== 3/5 geometry")
    sky_path = geometry.add_geometry(tracks_path)

    print("\n=== 4/5 veto")
    if runs is None:
        intervals = veto.veto(sky_path, ra0=ra, dec0=dec, target=target or "custom")
    else:
        intervals = veto.veto(sky_path, runs)

    print("\n=== 5/5 peaks")
    if not peaks.currents_path(date).is_file():
        print(f"No detector currents at {peaks.currents_path(date)} -- skipping peak finding")
        return intervals
    peaks.find_peaks(date, log_path=log_path, ra=ra, dec=dec)
    return intervals


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fetch, normalize, locate and veto one observing night")
    p.add_argument("date", type=parse_date,
                   help="UT date of the night as YYYY-MM-DD (matches ut_date in the log)")
    p.add_argument("--log", default=pointing.DB_PATH,
                   help=f"observing log database (default {pointing.DB_PATH})")
    p.add_argument("--ra", type=float, help="fixed target RA, ICRS degrees (use with --dec; ignores the log pointings)")
    p.add_argument("--dec", type=float, help="fixed target Dec, ICRS degrees (use with --ra; ignores the log pointings)")
    p.add_argument("--target", help="fixed target by name (ignores the log pointings), "
                                    "or a label for --ra / --dec (default custom)")
    a = p.parse_args()
    if (a.ra is None) != (a.dec is None):
        p.error("give both --ra and --dec")
    if a.ra is None and a.target:
        a.ra, a.dec = pointing.target_radec(a.target)
        if a.ra != a.ra:                                      # NaN: not found
            p.error(f"no coordinates for target {a.target!r}; give --ra / --dec")
    elif a.ra is not None:
        if not 0 <= a.ra < 360:
            p.error("--ra must be in [0, 360) degrees")
        if not -90 <= a.dec <= 90:
            p.error("--dec must be in [-90, 90] degrees")
    run_pipeline(a.date, a.log, a.ra, a.dec, a.target)
