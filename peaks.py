"""
Find peaks in the PANOSETI detector currents and sort out which ones are planes

A bright light crossing the field of view (an aircraft's strobe or landing
lights, a meteor, a satellite glint, ...) raises the current of the
Hamamatsu arrays for a few seconds. This step finds those peaks and removes
the ones explained by aircraft from veto.py, leaving the peaks that are NOT
planes for later analysis.


Input: the detector current CSV exported from the observing dashboard
(Plotly "save as CSV"), saved as data/detector/detector-currents-plot_YYYYMMDD.csv.
Columns: trace ("Fern · Quabo #1 · Array #1"), x (UTC time), y (current, uA).
Each trace is sampled every ~2.64 s.


How a peak is found, for each trace (one Hamamatsu array) separately:
    1. Drop samples where the detector is off (current below MIN_ON_UA) and
       the first SETTLE_S after it turns on, while the current ramps up.
       Drop samples outside the logged observing runs.
    2. Baseline = running median over BASELINE_WINDOW_S. A median ignores
       short spikes but follows the slow drift and the jumps between runs.
    3. Noise sigma = robust spread (1.4826 x median absolute deviation) of
       current - baseline. This is about 0.2-0.6 uA on 10-18 and 10-20.
    4. A sample is "hot" if it is above the baseline by more than
       max(K_SIGMA x sigma, MIN_PEAK_UA).

Choosing the threshold (from the 2026-10-18 and 2026-10-20 data):
    * The plane peaks are 30-370 uA above baseline, i.e. 100-1000 sigma.
    * At 5 sigma (~1.5 uA) there are 50-75 "events", mostly single
      samples of noise and small baseline wiggles.
    * From 20 to 50 sigma the number of events does not change, so the
      result is not sensitive to the exact value. K_SIGMA = 20, with a
      MIN_PEAK_UA = 10 uA floor so a very quiet trace isn't over-sensitive.

Hot samples from all traces (all telescopes) closer than MERGE_GAP_S in time
are merged into one event: one flash seen by several arrays is one peak.


Which peaks are planes:
    An event is a plane if it overlaps an aircraft interval from veto.py
    (data/veto/palomar_<date>_veto.csv), padded by PLANE_PAD_S on each side
    for timing differences between OpenSky and the detector clocks.
    For every event the closest aircraft to the pointing (from the sky file)
    is also listed, so a "not a plane" peak with an aircraft just outside the
    veto patch can be spotted by eye.


Output (data/peaks/), one row per event:
    event_id, obs_id, target: which observing run it happened in
    start_utc, end_utc, duration_s: first and last hot sample
    peak_utc, peak_trace: time and array of the largest excess
    peak_ua: largest current above baseline, uA
    peak_sigma: the same, in units of that trace's noise
    n_traces, telescopes: how many arrays saw it, and on which telescopes
    is_plane, plane_callsigns: matched veto.py aircraft
    nearest_callsign, nearest_sep_deg, nearest_dt_s: the aircraft closest to
        the pointing at the peak time (each aircraft's report nearest the peak,
        within NEAREST_WINDOW_S), its angular distance from the pointing, and
        how far that report is from the peak in time (+ = after)
plus a summary _peaks.json and a plot _peaks.png.


Usage:
    python peaks.py 2026-10-18
    python peaks.py 2026-10-18 --k-sigma 30 --min-peak 15
    python peaks.py 2026-10-18 --currents path/to/export.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import pointing
import veto


DETECTOR_DIR = Path("data/detector")
PEAKS_DIR = Path("data/peaks")
SITE_NAME = "palomar"

MIN_ON_UA = 100.0          # below this the detector is off / still powering up
SETTLE_S = 180.0           # ignore this long after a detector turns on (ramp-up)
BASELINE_WINDOW_S = 300.0  # running-median window for the baseline
K_SIGMA = 20.0             # threshold, in units of each trace's noise
MIN_PEAK_UA = 10.0         # ... but never below this many uA
MIN_SIGMA_UA = 0.05        # noise floor (~ one ADC step) so sigma is never 0
MERGE_GAP_S = 30.0         # hot samples closer than this are one event
PLANE_PAD_S = 15.0         # padding on veto intervals when matching events
NEAREST_WINDOW_S = 60.0    # look for the nearest aircraft this far either side

EVENT_COLUMNS = ["event_id", "obs_id", "target", "start_utc", "end_utc", "duration_s",
                 "peak_utc", "peak_trace", "peak_ua", "peak_sigma", "n_traces", "telescopes",
                 "is_plane", "plane_callsigns",
                 "nearest_callsign", "nearest_sep_deg", "nearest_dt_s"]


def currents_path(date):
    """data/detector/detector-currents-plot_YYYYMMDD.csv for a YYYY-MM-DD date."""
    return DETECTOR_DIR / f"detector-currents-plot_{date.replace('-', '')}.csv"


#------------------- loading -------------------


def load_currents(path):
    """Long table: trace, telescope, time (UTC), current_ua."""

    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"No detector current file at {path}. Export it from the dashboard "
                         f"(floppy-disk icon on the plot) and save it there.")
    df = pd.read_csv(path)
    df = df.rename(columns={"x": "time", "y": "current_ua"})
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["telescope"] = df["trace"].str.split("·").str[0].str.strip()
    return df.sort_values(["trace", "time"]).reset_index(drop=True)


def load_plane_intervals(date):
    """Aircraft intervals from veto.py for this date (empty table if none passed)."""

    path = veto.VETO_DIR / f"{SITE_NAME}_{date}_veto.csv"
    if not path.is_file():
        raise SystemExit(f"No veto file at {path}. Run the pipeline for {date} first: "
                         f"python pipeline.py {date}")
    planes = pd.read_csv(path)
    for c in ("enter_time", "exit_time"):
        planes[c] = pd.to_datetime(planes[c], utc=True)
    return planes


def load_sky(date):
    """Aircraft positions from geometry.py, or None if that file isn't there."""
    path = Path("data/clean") / f"{SITE_NAME}_{date}_sky.parquet"
    if not path.is_file():
        print(f"WARNING: no sky file at {path}; nearest-aircraft columns will be empty")
        return None
    return pd.read_parquet(path)


#------------------- finding hot samples -------------------


def settled_mask(t, on, settle_s=SETTLE_S):
    """True where the detector is on and has been on for at least settle_s."""

    # time at which the current stretch of "on" samples began, carried forward
    started = pd.Series(t.where(on & ~on.shift(fill_value=False)), index=t.index).ffill()
    return on & ((t - started).dt.total_seconds() >= settle_s)


def detrend(df, min_on=MIN_ON_UA, settle_s=SETTLE_S, window_s=BASELINE_WINDOW_S):
    """
    Add baseline_ua, excess_ua and sigma_ua to every usable sample
    (detector on and settled); other samples are dropped.
    """

    pieces = []
    for trace, g in df.groupby("trace", sort=False):
        g = g[settled_mask(g["time"], g["current_ua"] >= min_on, settle_s)]
        if g.empty:
            continue
        y = g.set_index("time")["current_ua"]
        base = y.rolling(f"{window_s:.0f}s", center=True, min_periods=1).median()
        g = g.assign(baseline_ua=base.values, excess_ua=(y - base).values)
        r = g["excess_ua"]
        g["sigma_ua"] = max(1.4826 * np.median(np.abs(r - r.median())), MIN_SIGMA_UA)
        pieces.append(g)
    return pd.concat(pieces, ignore_index=True)


def in_runs(df, runs):
    """Keep samples inside an observing run, tagged with its obs_id and target."""

    pieces = []
    for run in runs.itertuples(index=False):
        part = df[(df["time"] >= run.start_utc) & (df["time"] <= run.end_utc)]
        pieces.append(part.assign(obs_id=run.obs_id, target=run.target))
    if not pieces:
        return df.iloc[0:0].assign(obs_id="", target="")
    return pd.concat(pieces, ignore_index=True)


#------------------- grouping into events -------------------


def group_events(hot, merge_gap_s=MERGE_GAP_S):
    """Merge hot samples from all traces into events (gaps > merge_gap_s split them)."""

    if hot.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    hot = hot.sort_values("time").reset_index(drop=True)
    gap = hot["time"].diff().dt.total_seconds()
    hot["event_id"] = (gap.isna() | (gap > merge_gap_s)).cumsum()

    rows = []
    for eid, e in hot.groupby("event_id"):
        top = e.loc[e["excess_ua"].idxmax()]
        rows.append({
            "event_id": int(eid),
            "obs_id": top["obs_id"], "target": top["target"],
            "start_utc": e["time"].min(), "end_utc": e["time"].max(),
            "peak_utc": top["time"], "peak_trace": top["trace"],
            "peak_ua": top["excess_ua"], "peak_sigma": top["excess_ua"] / top["sigma_ua"],
            "n_traces": e["trace"].nunique(),
            "telescopes": ", ".join(sorted(e["telescope"].unique())),
        })
    ev = pd.DataFrame(rows)
    ev["duration_s"] = (ev["end_utc"] - ev["start_utc"]).dt.total_seconds()
    return ev


#------------------- planes or not -------------------


def match_planes(events, planes, pad_s=PLANE_PAD_S):
    """is_plane / plane_callsigns: does the event overlap a padded veto interval?"""

    pad = pd.Timedelta(seconds=pad_s)
    is_plane, names = [], []
    for e in events.itertuples(index=False):
        hit = planes[(planes["enter_time"] - pad <= e.end_utc)
                     & (planes["exit_time"] + pad >= e.start_utc)]
        is_plane.append(not hit.empty)
        names.append(", ".join(hit["callsign"].fillna(hit["icao24"]).astype(str).str.strip()))
    return events.assign(is_plane=is_plane, plane_callsigns=names)


def nearest_aircraft(events, sky, runs, window_s=NEAREST_WINDOW_S):
    """Closest aircraft to the pointing around each event (for checking by eye)."""

    out = events.assign(nearest_callsign="", nearest_sep_deg=np.nan, nearest_dt_s=np.nan)
    if sky is None or events.empty:
        return out
    win = pd.Timedelta(seconds=window_s)
    pointings = runs.set_index("obs_id")
    for i, e in out.iterrows():
        if e["obs_id"] not in pointings.index:
            continue
        run = pointings.loc[e["obs_id"]]
        if isinstance(run, pd.DataFrame):
            run = run.iloc[0]
        near = sky[(sky["time"] >= e["peak_utc"] - win) & (sky["time"] <= e["peak_utc"] + win)
                   & (sky["alt_deg"] > 0)]
        if near.empty or np.isnan(run["ra_deg"]):
            continue
        # each aircraft's report closest in time to the peak, i.e. where it was at the peak
        dt = (near["time"] - e["peak_utc"]).abs()
        near = near.loc[dt.groupby(near["icao24"]).idxmin()]
        _, _, cos_c, sep = veto.offsets_from_target(near["ra_deg"].values, near["dec_deg"].values,
                                                    run["ra_deg"], run["dec_deg"])
        j = int(np.argmin(sep))
        row = near.iloc[j]
        out.at[i, "nearest_callsign"] = str(row["callsign"] or row["icao24"]).strip()
        out.at[i, "nearest_sep_deg"] = float(sep[j])
        out.at[i, "nearest_dt_s"] = (row["time"] - e["peak_utc"]).total_seconds()
    return out


#------------------- plot -------------------


def plot_night(date, df, events, planes, path):
    """Currents for every array, veto intervals shaded, events marked plane / not plane."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = ["tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:brown", "tab:pink"]
    colours = {t: palette[i % len(palette)] for i, t in enumerate(sorted(df["telescope"].unique()))}
    fig, ax = plt.subplots(figsize=(15, 6))
    on = df[df["current_ua"] >= MIN_ON_UA]
    for trace, g in on.groupby("trace"):
        tel = g["telescope"].iloc[0]
        ax.plot(g["time"], g["current_ua"], lw=0.5, alpha=0.6, color=colours.get(tel, "grey"))
    for tel, c in colours.items():
        if (on["telescope"] == tel).any():
            ax.plot([], [], color=c, label=tel)

    for k, p in enumerate(planes.itertuples(index=False)):
        ax.axvspan(p.enter_time, p.exit_time, color="tab:cyan", alpha=0.25,
                   label="aircraft in patch (veto)" if k == 0 else None)
    top = on["current_ua"].max()
    for e in events.itertuples(index=False):
        plane = e.is_plane
        c = "tab:blue" if plane else "tab:red"
        ax.axvline(e.peak_utc, color=c, lw=1, ls="--" if plane else "-", alpha=0.8)
        ax.annotate(f"#{e.event_id}" + (f" {e.plane_callsigns}" if plane else " NOT PLANE"),
                    (e.peak_utc, top), rotation=90, va="top", ha="right", fontsize=7, color=c)
    ax.plot([], [], color="tab:blue", ls="--", label="peak: plane")
    ax.plot([], [], color="tab:red", label="peak: not a plane")

    ax.set_xlabel("UTC time")
    ax.set_ylabel("Detector current Imon [uA]")
    ax.set_title(f"Detector current peaks, {date} UT")
    ax.legend(loc="lower left", fontsize=8, ncol=4)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


#------------------- running it all -------------------


def find_peaks(date, currents=None, log_path=pointing.DB_PATH, k_sigma=K_SIGMA,
               min_peak_ua=MIN_PEAK_UA, out_dir=PEAKS_DIR, ra=None, dec=None):
    """
    Find detector-current peaks for UT `date` and flag the ones explained by planes.
    With ra / dec, that pointing is used for every run (as in pipeline.py's fixed-target mode).
    """

    currents = Path(currents) if currents else currents_path(date)
    raw = load_currents(currents)
    runs = pointing.load_runs(log_path, date=date)
    if ra is not None:
        runs = runs.assign(ra_deg=ra, dec_deg=dec)
    planes = load_plane_intervals(date)

    df = in_runs(detrend(raw), runs)
    thr = np.maximum(k_sigma * df["sigma_ua"], min_peak_ua)
    hot = df[df["excess_ua"] > thr]

    events = group_events(hot)
    events = match_planes(events, planes)
    events = nearest_aircraft(events, load_sky(date), runs)
    events = events[EVENT_COLUMNS]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{SITE_NAME}_{date}_peaks"
    csv_path = out_dir / f"{stem}.csv"
    events.to_csv(csv_path, index=False)
    plot_night(date, raw, events, planes, out_dir / f"{stem}.png")

    sigmas = df.groupby("trace")["sigma_ua"].first()
    summary = {
        "date": date, "currents_file": str(currents),
        "traces": int(raw["trace"].nunique()), "samples_used": len(df),
        "settings": {"min_on_ua": MIN_ON_UA, "settle_s": SETTLE_S,
                     "baseline_window_s": BASELINE_WINDOW_S, "k_sigma": k_sigma,
                     "min_peak_ua": min_peak_ua, "merge_gap_s": MERGE_GAP_S,
                     "plane_pad_s": PLANE_PAD_S},
        "sigma_ua": {"min": float(sigmas.min()), "median": float(sigmas.median()),
                     "max": float(sigmas.max())},
        "events": len(events),
        "plane_events": int(events["is_plane"].sum()),
        "non_plane_events": int((~events["is_plane"]).sum()),
        "planes_in_veto": len(planes),
        "planes_without_peak": sorted(set(planes["callsign"].astype(str).str.strip())
                                      - {c.strip() for s in events["plane_callsigns"]
                                         for c in s.split(",") if c.strip()}),
    }
    csv_path.with_suffix(".json").write_text(json.dumps(summary, indent=2))

    print(f"Read   : {currents}  ({summary['traces']} traces, {len(df)} usable samples)")
    print(f"Noise  : sigma {summary['sigma_ua']['min']:.2f}-{summary['sigma_ua']['max']:.2f} uA "
          f"(median {summary['sigma_ua']['median']:.2f})")
    print(f"Thresh : {k_sigma:g} sigma, at least {min_peak_ua:g} uA above baseline")
    if events.empty:
        print("No peaks above threshold")
    else:
        pd.set_option("display.width", 250)
        show = events.drop(columns=["target", "end_utc"]).copy()
        for c in ("start_utc", "peak_utc"):
            show[c] = show[c].dt.strftime("%H:%M:%S")
        print(show.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(f"Found  : {len(events)} peaks -- {summary['plane_events']} planes, "
          f"{summary['non_plane_events']} NOT planes")
    if summary["planes_without_peak"]:
        print(f"Planes in the patch with no current peak: {', '.join(summary['planes_without_peak'])}")
    print(f"Saved  : {csv_path} (+ .json, .png)")
    return events


if __name__ == "__main__":
    import pipeline
    p = argparse.ArgumentParser(description="Find detector-current peaks and flag the ones from planes")
    p.add_argument("date", type=pipeline.parse_date, help="UT date, YYYY-MM-DD")
    p.add_argument("--currents", help="detector current CSV (default data/detector/detector-currents-plot_YYYYMMDD.csv)")
    p.add_argument("--log", default=pointing.DB_PATH, help="observing log database")
    p.add_argument("--k-sigma", type=float, default=K_SIGMA,
                   help=f"threshold in units of each trace's noise (default {K_SIGMA:g})")
    p.add_argument("--min-peak", type=float, default=MIN_PEAK_UA,
                   help=f"minimum threshold, uA above baseline (default {MIN_PEAK_UA:g})")
    a = p.parse_args()
    find_peaks(a.date, a.currents, a.log, a.k_sigma, a.min_peak)
