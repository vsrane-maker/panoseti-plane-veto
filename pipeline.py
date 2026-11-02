"""
Run the whole plane-veto pipeline for one observing window

Chains the steps together so a night can be processed with one command:
    1. fetch.py      download raw OpenSky state vectors around Palomar
    2. normalize.py  convert them into the standard track table
    3. geometry.py   add alt / az and dome-centred RA / Dec to every report
    4. pointing.py   read the observing log: which runs fall in the window,
                     and where the telescope pointed during each one
    5. veto.py       for each run, find when aircraft cross the patch
                     around that run's pointing

Only aircraft reports inside a logged run are checked; time between runs
(slewing, darks, no data taken) is ignored. Runs whose target has no known
coordinates (e.g. Darks, Focus) are skipped with a warning.

To ignore the log and hold one target for the whole window instead, give
--target NAME (looked up like the log's targets: target_coords.db, then
pointing.TARGETS, then Sesame), or --ra / --dec in ICRS degrees with --target as an optional label.


Usage:
    python pipeline.py --start "2026-10-16 08:00" --stop "2026-10-16 13:00"
    python pipeline.py --start "2026-10-16 08:00" --stop "2026-10-16 13:00" --log other/observing_logs.db
    python pipeline.py --start "2026-10-16 08:00" --stop "2026-10-16 13:00" --target "LSI +61 303"
    python pipeline.py --start "2026-10-16 08:00" --stop "2026-10-16 13:00" --ra 83.822 --dec -5.391 --target M42

"""

import argparse

import fetch
import geometry
import normalize
import pointing
import veto


def pointing_runs(start, stop, log_path=pointing.DB_PATH):
    """Runs from the observing log that overlap [start, stop), clipped to it, with known coordinates."""

    runs = pointing.load_runs(log_path, start=start, stop=stop)
    unknown = runs["ra_deg"].isna()
    if unknown.any():
        print("Skipping runs with no target coordinates: "
              + ", ".join(f"{o} ({t})" for o, t in runs.loc[unknown, ["obs_id", "target"]].values))
    return runs[~unknown].reset_index(drop=True)


#------------------- running it all -------------------


def run_pipeline(start, stop, log_path=pointing.DB_PATH, ra=None, dec=None, target=None):
    """With ra / dec, hold that target for the whole window; otherwise use the observing log."""

    # read the log first: no point downloading aircraft data for a night with no runs
    if ra is None and dec is None:
        runs = pointing_runs(start, stop, log_path)
        if runs.empty:
            print(f"No observing runs with known coordinates between {start} and {stop} -- nothing to veto")
            return None
        print(f"Found {len(runs)} observing runs in the window")
    elif ra is None or dec is None:
        raise ValueError("give both ra and dec, or neither")
    else:
        runs = None

    print("\n=== 1/4 fetch")
    raw_path = fetch.fetch_night(start, stop)
    if raw_path is None:
        print("No aircraft data for this window -- nothing to veto")
        return None

    print("\n=== 2/4 normalize")
    tracks_path = normalize.normalize(raw_path)

    print("\n=== 3/4 geometry")
    sky_path = geometry.add_geometry(tracks_path)

    print("\n=== 4/4 veto")
    if runs is None:
        return veto.veto(sky_path, ra0=ra, dec0=dec, target=target or "custom")
    return veto.veto(sky_path, runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fetch, normalize, locate and veto one observing window")
    p.add_argument("--start", required=True, help='UTC, e.g. "2026-10-16 08:00"')
    p.add_argument("--stop", required=True, help='UTC, e.g. "2026-10-16 13:00"')
    p.add_argument("--log", default=pointing.DB_PATH,
                   help=f"observing log database (default {pointing.DB_PATH})")
    p.add_argument("--ra", type=float, help="fixed target RA, ICRS degrees (use with --dec; ignores the log)")
    p.add_argument("--dec", type=float, help="fixed target Dec, ICRS degrees (use with --ra; ignores the log)")
    p.add_argument("--target", help="fixed target by name (ignores the log), "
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
    run_pipeline(a.start, a.stop, a.log, a.ra, a.dec, a.target)
