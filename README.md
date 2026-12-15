# plane_veto

Flags aircraft that fly through the field of view of the PANOSETI telescopes at
Palomar, and tells which detector-current peaks were caused by planes.

For one observing night, the pipeline:

1. downloads aircraft positions around Palomar from the OpenSky Network,
2. works out where each aircraft appeared on the sky as seen from the dome,
3. reads the observing log to find where the telescopes pointed during each run,
4. lists every time an aircraft crossed the patch of sky being observed (the "veto" intervals), and
5. finds peaks in the detector currents and labels each one as a plane or not a plane.

## Quick start

```bash
pip install -r requirements.txt

# OpenSky credentials (an approved OpenSky account with Trino access is required)
cat > .env <<'EOF'
OPENSKY_USERNAME=your_username
OPENSKY_PASSWORD=your_password
EOF

# process one night (UT date)
python pipeline.py 2026-10-16
```

Run every command from the repository root: all paths (`data/...`) are relative
to it.

## Requirements

Python 3.8 (tested with 3.8.18). The package versions it was tested with are
pinned in `requirements.txt`:

- `pandas`, `numpy`, `pyarrow` for tables and Parquet files
- `pyopensky` to query the OpenSky Trino database
- `astropy` for alt/az to RA/Dec conversion and target-name lookup (Sesame)
- `matplotlib` for the peak plots
- An OpenSky account approved for historical (Trino) data. `fetch.py` loads
  `OPENSKY_USERNAME` / `OPENSKY_PASSWORD` from `.env` into the environment.
  `.env` is git-ignored.
- Internet access, for OpenSky, the observing-log server, and Sesame lookups of
  targets that aren't in the local coordinate database.

## Running a night

```bash
python pipeline.py 2026-10-16                                   # pointings from the observing log
python pipeline.py 2026-10-16 --log other/observing_logs.db     # use a different log file
python pipeline.py 2026-10-16 --target "LSI +61 303"            # hold one named target all night
python pipeline.py 2026-10-16 --ra 83.822 --dec -5.391 --target M42
```

- The date is the **UT date** of the night, as stored in the log's `ut_date`.
- The OpenSky time window runs from the earliest run start to the latest run end
  logged on that date. Runs that cross midnight UT are handled.
- Only aircraft reports inside a logged run are checked. Gaps between runs
  (slewing, darks) are ignored.
- Runs whose target has no coordinates (e.g. `Darks`, `Focus`) are skipped with
  a warning.
- With `--target` or `--ra/--dec`, that one pointing is used for the whole
  window. The window still comes from the log.
- When the default log is used, it is first refreshed from the server
  (`update_log.py`). A log given with `--log` is used as it is.
- The peak step runs only if the detector-current export for that night exists
  (see [Detector currents](#detector-currents)). Otherwise it is skipped.

## Pipeline steps

| Step         | Script          | Reads                             | Writes                                                   |
| ------------ | --------------- | --------------------------------- | -------------------------------------------------------- |
| Refresh log  | `update_log.py` | observing-log server              | `data/observingLogs/observing_logs.db`                   |
| Pointings    | `pointing.py`   | observing log, `target_coords.db` | (in memory)                                              |
| 1. Fetch     | `fetch.py`      | OpenSky Trino                     | `data/raw/palomar_<date>_opensky.parquet` + `.json`      |
| 2. Normalize | `normalize.py`  | raw file                          | `data/clean/palomar_<date>_tracks.parquet` + `.json`     |
| 3. Geometry  | `geometry.py`   | tracks file                       | `data/clean/palomar_<date>_sky.parquet` + `.json`        |
| 4. Veto      | `veto.py`       | sky file + pointings              | `data/veto/palomar_<date>_veto.csv` + `.json`            |
| 5. Peaks     | `peaks.py`      | detector currents + veto + sky    | `data/peaks/palomar_<date>_peaks.csv` + `.json` + `.png` |

Every step also works on its own:

```bash
python fetch.py --start "2026-10-16 08:00" --stop "2026-10-16 13:00"
python fetch.py --start "2026-10-08 11:50" --stop "2026-10-08 12:00" --dry-run   # show the query only
python normalize.py data/raw/palomar_2026-10-16_opensky.parquet
python geometry.py  data/clean/palomar_2026-10-16_tracks.parquet
python veto.py      data/clean/palomar_2026-10-16_sky.parquet --target m42 --ra 83.822 --dec -5.391
python peaks.py 2026-10-18 --k-sigma 30 --min-peak 15
python pointing.py data/observingLogs/observing_logs.db --date 2026-10-20 -o data/pointing.csv
python update_log.py
```

Run alone, `veto.py` defaults to the Crab Nebula for the whole file.

### 1. Fetch (`fetch.py`)

Queries OpenSky's `state_vectors_data4` table for airborne aircraft in a box
around Palomar, one query per hour as OpenSky recommends. The box is sized so it
contains any aircraft that could appear above 20° elevation: an aircraft at up
to 13.5 km altitude, seen at 20° or higher, is at most about 32 km away
horizontally, plus a 10 km margin (`other/bounding_box.jpg` shows the idea).
Windows longer than 16 h are refused. Windows under an hour get their own file
name so they don't overwrite the night's data. The data is saved unchanged.

### 2. Normalize (`normalize.py`)

Turns the raw OpenSky columns into one standard track table: UTC times,
lowercase `icao24`, stripped callsigns (filled in within each aircraft), and
`alt_m`. Altitude is the GPS (geometric) value if there is one, otherwise the
barometric one. `alt_source` says which was used. Rows with no position, a bad
altitude, on the ground, outside the box, or duplicated are dropped, and the
counts are saved in the `.json`.

### 3. Geometry (`geometry.py`)

Computes where each report appears **from the dome**, not from the centre of the
Earth. At 10 km a plane's position shifts across a large part of the sky with
the observer's viewpoint, so this matters.

1. lat/lon/alt → `alt_deg`, `az_deg`, `range_km` (WGS84 XYZ, rotated into the
   dome's East/North/Up frame)
2. alt/az → `ra_deg`, `dec_deg` (ICRS) with astropy, treating the direction as
   a point at infinity, which gives the RA/Dec of the star behind the plane. No
   refraction is modelled.

### 4. Pointings (`pointing.py`)

Reads `observing_logs.db` and returns one row per run: `obs_id`, `target`,
`start_utc`, `end_utc` and the pointing `ra_deg` / `dec_deg`. The log stores
only target names, so coordinates are looked up in this order:

1. `data/observingLogs/target_coords.db` (names marked `skipped` have no position)
2. the `TARGETS` dictionary in `pointing.py`
3. CDS Sesame (SIMBAD → NED → VizieR), which needs internet access

The pointing is the target position plus a wobble offset (east/west, from
`pointing_side`). See [Known limitations](#known-limitations).

### 5. Veto (`veto.py`)

A PANOSETI telescope sees a 10° × 10° field. A report is **in the patch** if
it is above the horizon and within ±`HALF_WIDTH_DEG` (5°) of the run's pointing
on both axes. The offsets are measured on the tangent plane at the pointing, so
the patch is a real square on the sky even far from the celestial equator.

Each run's reports are checked only against that run's pointing. In-patch
reports from one aircraft are grouped into an interval. A new interval starts
when the aircraft leaves the patch or when there is a gap of more than 60 s.

`palomar_<date>_veto.csv` has one row per aircraft pass:

| Column                                  | Meaning                                                               |
| --------------------------------------- | --------------------------------------------------------------------- |
| `obs_id`, `target`                      | the run the pass happened during                                      |
| `icao24`, `callsign`                    | which aircraft                                                        |
| `enter_time`, `exit_time`, `duration_s` | first and last in-patch report (UTC)                                  |
| `n_reports`                             | in-patch reports                                                      |
| `closest_x_deg`, `closest_y_deg`        | offset from the pointing (RA east +, Dec north +) at closest approach |
| `alt_deg`, `range_km`                   | elevation and distance of the aircraft at closest approach            |

The `.json` lists the runs, the merged vetoed time ranges, and `vetoed_s`, the
total seconds during which any aircraft was in the patch.

### 6. Peaks (`peaks.py`)

#### Detector currents

Export the detector-current plot from the observing dashboard (the floppy-disk
icon, "save as CSV") and save it as:

```
data/detector/detector-currents-plot_YYYYMMDD.csv
```

The columns are `trace` (e.g. `Fern · Quabo #1 · Array #1`), `x` (UTC time) and
`y` (current, µA). Use `--currents PATH` to read a file somewhere else.

#### How peaks are found

For each trace (one Hamamatsu array):

1. Drop samples where the detector is off (< 100 µA), the first 180 s after it
   turns on, and anything outside a logged run.
2. Baseline: running median over 300 s.
3. Noise: σ = 1.4826 × MAD of (current − baseline).
4. A sample is "hot" if it is more than max(20σ, 10 µA) above the baseline.

Hot samples from **all** traces within 30 s of each other are merged into one
event, so one flash seen by several arrays counts as one peak.

An event is a **plane** if it overlaps a veto interval padded by 15 s on each
side, to allow for clock differences between OpenSky and the detectors. Every
event also lists the aircraft closest to the pointing at the peak time
(`nearest_callsign`, `nearest_sep_deg`, `nearest_dt_s`). This makes it easy to
spot a "not a plane" peak that has an aircraft just outside the patch.

The threshold was chosen from the 2026-10-18 and 2026-10-20 data. Plane peaks
there are 100–1000σ, and the event count stays the same from 20σ to 50σ, so the
result does not depend much on the exact value. Change it with `--k-sigma` and
`--min-peak`.

Outputs:

- `palomar_<date>_peaks.csv`: one row per event, with time, peak size (µA and σ),
  the arrays that saw it, `is_plane`, matched callsigns and nearest aircraft.
- `palomar_<date>_peaks.json`: settings, noise levels, counts, and the aircraft in
  the patch that caused no current peak.
- `palomar_<date>_peaks.png`: currents for every array, veto intervals shaded,
  peaks marked as plane (blue, dashed) or not a plane (red).

## Observing log (`update_log.py`)

Downloads `observing_logs.db` from the observing server, and only when it has
changed (ETag / Last-Modified). The server uses plain HTTP, so a download
replaces the local copy only after these checks pass:

- it is a valid SQLite file and passes `PRAGMA integrity_check`
- it has an `observing_logs` table with the columns `pointing.py` needs, and no views or triggers
- it has at least as many runs as the local copy
- it is under 50 MB

If any of this fails, the local log is kept and a warning is printed. The server
version is recorded in `observing_logs_version.json` next to the log.

## Data layout

Nothing under `data/` is committed (see `.gitignore`).

```
data/
  observingLogs/   observing_logs.db, observing_logs_version.json, target_coords.db
  raw/             OpenSky downloads, as received
  clean/           _tracks (normalized) and _sky (with alt/az, RA/Dec) files
  veto/            aircraft-in-patch intervals per night
  detector/        detector-current exports from the dashboard
  peaks/           peak tables, summaries and plots
```

Every step writes a `.json` next to its output with row counts, settings and
what was dropped, so a night's results can be traced back.

## Utilities

- `view.py`: quick look at a raw or clean Parquet file.
  ```bash
  python view.py data/clean/palomar_2026-10-08_tracks.parquet
  python view.py data/raw/palomar_2026-10-08_opensky.parquet --start "2026-10-08 11:17" --minutes 5
  python view.py data/raw/palomar_2026-10-08_opensky.parquet --all
  ```
- `test_fetch.py`: runs `fetch_night` against a mocked OpenSky client and prints
  the first SQL query (no OpenSky account needed): `python test_fetch.py`.

## Configuration

Settings are constants at the top of each script:

| Setting                                                                       | File                      | Default                       |
| ----------------------------------------------------------------------------- | ------------------------- | ----------------------------- |
| Site position (`SITE_LAT_DEG`, `SITE_LON_DEG`, `SITE_HEIGHT_M`)               | `fetch.py`, `geometry.py` | 33.356°, −116.863°, 1706 m    |
| Search box (`MAX_AIRCRAFT_ALT_M`, `MIN_FOV_ELEVATION_DEG`, `EXTRA_MARGIN_KM`) | `fetch.py`                | 13 500 m, 20°, 10 km          |
| Patch half-width (`HALF_WIDTH_DEG`), interval gap (`MAX_GAP_S`)               | `veto.py`                 | 5°, 60 s                      |
| Wobble (`WOBBLE_DEG`, `EAST_IS_PLUS_RA`)                                      | `pointing.py`             | 0°, True                      |
| Extra target positions (`TARGETS`)                                            | `pointing.py`             | LSI +61 303                   |
| Peak thresholds and timings                                                   | `peaks.py`                | see [Peaks](#6-peaks-peakspy) |
| Log server URL (`LOG_URL`)                                                    | `update_log.py`           |                               |

The site position is defined in both `fetch.py` and `geometry.py`. Change both
together.

## Known limitations

- **Wobble offset is a placeholder.** `WOBBLE_DEG = 0`, so the pointing is the
  target position itself. The real offset size, and whether "EAST" means +RA,
  still need to be confirmed.
- **Mount errors are not seen.** The pointing comes from the log, not from the
  mount, so drifts (e.g. the 5–6′ Dec drift on 2026-10-20) aren't included.
- **OpenSky coverage has gaps.** An aircraft that isn't reported (no ADS-B, or no
  receiver in range) can't be vetoed. Unexplained peaks may still be aircraft, though usually rare.
- **Fixed site.** Palomar is hard-coded, if you wish to change the observation site this needs to be changed within `fetch.py` by changing `SITE_NAME`, `SITE_LAT`, `SITE_LOG`, and `SITE_HEIGHT `.
