"""
Work out where each aircraft report appears in the sky as seen from the dome

normalize.py gives every aircraft report as lat / lon / altitude. To compare a
plane with where the telescope is pointing we need its direction on the sky,
measured from Palomar -- NOT from the centre of the Earth. A plane 10 km up is
so close that moving the viewpoint by an Earth radius would move it across
half the sky (parallax). Stars are so far away that this doesn't matter for
them, so their catalogue RA/Dec can be compared directly with ours.

Two steps for every row:
    1. lat, lon, alt  ->  altitude / azimuth from the dome
       (pure geometry: both points to Earth-centred XYZ on the WGS84
       ellipsoid, take the difference, rotate into the dome's local
       East / North / Up)
    2. altitude / azimuth  ->  RA / Dec (ICRS, J2000)
       (the plane's direction is treated as a point at infinity, so this
       gives the RA/Dec of the star the plane is sitting in front of)


Added output columns:
    alt_deg: elevation above the dome's horizon, degrees (negative = below it)
    az_deg: azimuth, degrees clockwise from true north
    range_km: straight-line distance from the dome to the plane
    ra_deg, dec_deg: ICRS RA / Dec of that direction, as seen from the dome


Usage:
    python geometry.py data/clean/palomar_2026-10-16_tracks.parquet


Requires:
    pip install astropy

"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


# same site as fetch.py
SITE_NAME = "palomar"
SITE_LAT_DEG = 33.35600
SITE_LON_DEG = -116.86300
SITE_HEIGHT_M = 1706

# WGS84 ellipsoid -- the reference OpenSky's geometric altitude uses
WGS84_A = 6_378_137.0
WGS84_F = 1 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)

CLEAN_DIR = Path("data/clean")


def geodetic_to_ecef(lat_deg, lon_deg, h_m):
    """lat / lon / height above the ellipsoid -> Earth-centred X, Y, Z in metres."""

    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)   # prime vertical radius
    x = (n + h_m) * np.cos(lat) * np.cos(lon)
    y = (n + h_m) * np.cos(lat) * np.sin(lon)
    z = (n * (1 - WGS84_E2) + h_m) * np.sin(lat)
    return x, y, z


def altaz_from_site(lat_deg, lon_deg, alt_m,
                    site_lat=SITE_LAT_DEG, site_lon=SITE_LON_DEG, site_h=SITE_HEIGHT_M):
    """
    Altitude, azimuth (degrees) and range (km) of each point as seen from the site.

    The vector from the dome to the plane is rotated into the dome's local
    East / North / Up frame; "up" is the ellipsoid normal at the dome.
    """

    px, py, pz = geodetic_to_ecef(lat_deg, lon_deg, alt_m)
    sx, sy, sz = geodetic_to_ecef(site_lat, site_lon, site_h)
    dx, dy, dz = px - sx, py - sy, pz - sz

    lat, lon = np.radians(site_lat), np.radians(site_lon)
    east = -np.sin(lon) * dx + np.cos(lon) * dy
    north = (-np.sin(lat) * np.cos(lon) * dx - np.sin(lat) * np.sin(lon) * dy
             + np.cos(lat) * dz)
    up = (np.cos(lat) * np.cos(lon) * dx + np.cos(lat) * np.sin(lon) * dy
          + np.sin(lat) * dz)

    alt = np.degrees(np.arctan2(up, np.hypot(east, north)))
    az = np.degrees(np.arctan2(east, north)) % 360
    rng = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2) / 1000
    return alt, az, rng


def altaz_to_radec(alt_deg, az_deg, times):
    """
    ICRS RA / Dec (degrees) of each alt / az direction at each UTC time, from the site.

    The directions carry no distance, so astropy treats them as infinitely far
    away: no parallax is applied, and the result is the RA/Dec of whatever star
    sits behind the plane. pressure=0 means no refraction is modelled.
    """

    import astropy.units as u
    from astropy.coordinates import AltAz, EarthLocation, ICRS, SkyCoord
    from astropy.time import Time

    site = EarthLocation.from_geodetic(SITE_LON_DEG * u.deg, SITE_LAT_DEG * u.deg,
                                       SITE_HEIGHT_M * u.m)
    obstime = Time(pd.DatetimeIndex(times).tz_convert("UTC").tz_localize(None)
                   .to_pydatetime(), scale="utc")
    frame = AltAz(location=site, obstime=obstime, pressure=0 * u.hPa)
    sky = SkyCoord(alt=np.asarray(alt_deg) * u.deg, az=np.asarray(az_deg) * u.deg,
                   frame=frame).transform_to(ICRS())
    return sky.ra.deg, sky.dec.deg


#------------------- running it all -------------------


def add_geometry(tracks_path, out_dir=CLEAN_DIR):
    tracks_path = Path(tracks_path)
    df = pd.read_parquet(tracks_path)
    t0 = time.perf_counter()

    df["alt_deg"], df["az_deg"], df["range_km"] = altaz_from_site(
        df["lat"].values, df["lon"].values, df["alt_m"].values)
    df["ra_deg"], df["dec_deg"] = (altaz_to_radec(df["alt_deg"], df["az_deg"], df["time"])
                                   if len(df) else ([], []))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = tracks_path.stem.replace("_tracks", "")            # palomar_2026-10-08
    out_path = out_dir / f"{stem}_sky.parquet"
    df.to_parquet(out_path, index=False)

    above = df["alt_deg"] > 0
    log = {"tracks_file": str(tracks_path), "rows": len(df),
           "aircraft": int(df["icao24"].nunique()),
           "rows_above_horizon": int(above.sum()),
           "max_alt_deg": round(float(df["alt_deg"].max()), 3) if len(df) else None,
           "min_range_km": round(float(df["range_km"].min()), 3) if len(df) else None,
           "site_lat_lon_h": [SITE_LAT_DEG, SITE_LON_DEG, SITE_HEIGHT_M]}
    out_path.with_suffix(".json").write_text(json.dumps(log, indent=2))

    print(f"Read   : {tracks_path}  ({len(df)} rows, {log['aircraft']} aircraft)")
    print(f"Above  : {log['rows_above_horizon']} rows above the horizon "
          f"(highest {log['max_alt_deg']} deg, closest {log['min_range_km']} km)")
    print(f"Took   : {time.perf_counter() - t0:.1f} s")
    print(f"Saved  : {out_path}")
    return out_path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Add alt/az and dome-centred RA/Dec to clean tracks")
    p.add_argument("tracks_path", help="clean _tracks.parquet written by normalize.py")
    a = p.parse_args()
    add_geometry(a.tracks_path)
