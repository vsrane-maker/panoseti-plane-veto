"""
Keep the local observing log up to date with the copy on the server

Asks the server whether observing_logs.db has changed since the last download
and only downloads it if it has. A new file replaces the local log only after
it passes every check in check_log(), because the server uses plain http and
the download can't be proven to be untouched in transit.

If anything goes wrong, the local log is left as it was and a warning is printed.

Usage:
    python update_log.py
"""

import hashlib
import http.client
import json
import os
import sqlite3
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import pointing


LOG_URL = "http://132.239.146.24:8080/logs/observing_logs.db"
TIMEOUT_S = 20
MAX_BYTES = 50_000_000     # far larger than the log (~75 kB); stops a runaway download

# columns pointing.py reads
REQUIRED_COLUMNS = {"ut_date", "obs_id", "site", "target", "start_ut", "end_ut", "pointing_side"}


def version_path(db_path):
    """Small file beside the log recording which server version it is."""
    return Path(db_path).with_name(Path(db_path).stem + "_version.json")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_version(db_path):
    """Saved server version, or {} if the local log isn't the file it describes."""
    try:
        saved = json.loads(version_path(db_path).read_text())
        return saved if saved.get("sha256") == file_hash(db_path) else {}
    except (OSError, ValueError):
        return {}


def count_rows(path):
    """Number of runs in a log, opened read-only (0 if it's empty or unreadable)."""
    con = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return con.execute("SELECT COUNT(*) FROM observing_logs").fetchone()[0]
    except sqlite3.Error:
        return 0
    finally:
        con.close()


def check_log(path, min_rows=0):
    """Raise ValueError unless `path` is a plain, intact observing log with enough rows."""

    with open(path, "rb") as f:
        if f.read(16) != b"SQLite format 3\x00":
            raise ValueError("not a SQLite database")

    con = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        con.execute("PRAGMA trusted_schema = OFF")
        if con.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("database is corrupted")
        kinds = dict(con.execute("SELECT name, type FROM sqlite_master WHERE type != 'index'"))
        if kinds.get("observing_logs") != "table":
            raise ValueError("no observing_logs table")
        extra = sorted(n for n, t in kinds.items() if t != "table")
        if extra:
            raise ValueError(f"unexpected views or triggers: {extra}")
        columns = {r[1] for r in con.execute("PRAGMA table_info(observing_logs)")}
        if not REQUIRED_COLUMNS <= columns:
            raise ValueError(f"missing columns: {sorted(REQUIRED_COLUMNS - columns)}")
        rows = con.execute("SELECT COUNT(*) FROM observing_logs").fetchone()[0]
    finally:
        con.close()
    if rows < max(min_rows, 1):
        raise ValueError(f"has {rows} runs; the local log has {min_rows}")
    return rows


def download(response, path):
    """Save the response body to `path`, checking its size."""
    total = 0
    with open(path, "wb") as f:
        while True:
            chunk = response.read(64 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_BYTES:
                raise ValueError(f"download is larger than {MAX_BYTES} bytes")
            f.write(chunk)
    expected = response.headers.get("Content-Length")
    if expected is not None and total != int(expected):
        raise ValueError(f"incomplete download ({total} of {expected} bytes)")


def update_log(db_path=pointing.DB_PATH, url=LOG_URL):
    """Refresh the log if the server has a newer one. Returns True if it was replaced."""

    db_path = Path(db_path)
    have_local = db_path.is_file()
    version = read_version(db_path) if have_local else {}

    headers = {}
    if version.get("etag"):
        headers["If-None-Match"] = version["etag"]
    if version.get("last_modified"):
        headers["If-Modified-Since"] = version["last_modified"]

    tmp = None
    try:
        try:
            response = urllib.request.urlopen(urllib.request.Request(url, headers=headers),
                                              timeout=TIMEOUT_S)
        except urllib.error.HTTPError as e:
            if e.code == 304:
                print("Observing log: up to date")
                return False
            raise

        with response:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=db_path.parent, suffix=".download")
            os.close(fd)
            download(response, tmp)
            new_version = {"etag": response.headers.get("ETag"),
                           "last_modified": response.headers.get("Last-Modified")}

        old_rows = count_rows(db_path) if have_local else 0
        rows = check_log(tmp, min_rows=old_rows)
        new_version["sha256"] = file_hash(tmp)

        changed = not have_local or new_version["sha256"] != file_hash(db_path)
        if changed:
            os.chmod(tmp, 0o644)
            os.replace(tmp, db_path)
            tmp = None
        version_path(db_path).write_text(json.dumps(new_version, indent=2))
        if changed:
            print(f"Observing log: updated ({old_rows} -> {rows} runs)")
        else:
            print("Observing log: up to date")
        return changed

    except (OSError, ValueError, sqlite3.Error, http.client.HTTPException) as e:
        print(f"WARNING: could not update the observing log ({e}); using the local copy")
        return False
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


if __name__ == "__main__":
    update_log()
