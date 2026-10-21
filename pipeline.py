"""
Run the whole plane-veto pipeline for one observing window

Chains the steps together so a night can be processed with one command:
    1. fetch.py      download raw OpenSky state vectors around Palomar
    2. normalize.py  convert them into the standard track table
    3. geometry.py   add alt / az and dome-centred RA / Dec to every report
    4. veto.py       find when aircraft cross the patch around the target

pointing.py is left out for now: the target is fixed for the whole window,
chosen by name from TARGETS below (default M1).


Usage:
    python pipeline.py --start "2026-10-16 08:00" --stop "2026-10-16 13:00"
    python pipeline.py --start "2026-10-16 08:00" --stop "2026-10-16 13:00" --target "LSI +61 303"

"""

import argparse

import fetch
import geometry
import normalize
import veto


# Common PANOSETI targets, ICRS (J2000) degrees
TARGETS = {
    # Crab Nebula, RA 05h34m31.94s, Dec +22d00m52.2s
    "M1": (83.63308, 22.01450),
    # gamma-ray binary, RA 02h40m31.66s, Dec +61d13m45.6s
    "LSI +61 303": (40.13194, 61.22933),
    # TODO confirm the field centre PANOSETI actually uses; this is roughly
    # the centre of the Aquila constellation (RA 19h40m, Dec +03d)
    "Aquila Field": (295.0, 3.0),

    "COMMIS-134": (90.2000, 19.5503),
    "Algol" : (47.042215, 40.955648),
}

DEFAULT_TARGET = "M1"


def _key(name):
    """Compare target names ignoring case, spaces and punctuation ("lsi+61303" == "LSI +61 303")."""
    return "".join(c for c in name.lower() if c.isalnum())


def lookup_target(name):
    """Return (canonical name, ra_deg, dec_deg) for a target in TARGETS."""

    for known, (ra, dec) in TARGETS.items():
        if _key(known) == _key(name):
            return known, ra, dec
    raise ValueError(f"unknown target {name!r}; choose from {', '.join(TARGETS)}")


#------------------- running it all -------------------


def run_pipeline(start, stop, target=DEFAULT_TARGET):
    name, ra, dec = lookup_target(target)

    print("=== 1/4 fetch")
    raw_path = fetch.fetch_night(start, stop)
    if raw_path is None:
        print("No aircraft data for this window -- nothing to veto")
        return None

    print("\n=== 2/4 normalize")
    tracks_path = normalize.normalize(raw_path)

    print("\n=== 3/4 geometry")
    sky_path = geometry.add_geometry(tracks_path)

    print("\n=== 4/4 veto")
    return veto.veto(sky_path, ra0=ra, dec0=dec, target=name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fetch, normalize, locate and veto one observing window")
    p.add_argument("--start", required=True, help='UTC, e.g. "2026-10-16 08:00"')
    p.add_argument("--stop", required=True, help='UTC, e.g. "2026-10-16 13:00"')
    p.add_argument("--target", default=DEFAULT_TARGET,
                   help=f"one of: {', '.join(TARGETS)} (default {DEFAULT_TARGET})")
    a = p.parse_args()
    try:
        lookup_target(a.target)
    except ValueError as e:
        p.error(str(e))
    run_pipeline(a.start, a.stop, a.target)
