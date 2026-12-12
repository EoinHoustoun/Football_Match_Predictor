"""Daily snapshot of FPL player availability (injury / suspension flags).

No free source keeps a history of pre-match availability, so we build our own:
once per UTC day the hourly runner saves every player's status, news,
chance of playing and news timestamp from the official FPL API to
data/fpl_snapshots/fpl_availability_YYYY-MM-DD.csv. These files are for a
future, forward-validated availability feature; nothing reads them yet.

Standard library plus certifi's CA list: the runner's framework Python 3.9 has no
CA file of its own, so its default HTTPS check fails for every site. Never raises.
"""
from __future__ import annotations

import csv
import gzip
import json
import ssl
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
SNAP_DIR = Path(__file__).resolve().parent / "data" / "fpl_snapshots"
COLUMNS = ["snapshot_utc", "id", "web_name", "team", "element_type", "status",
           "chance_this", "chance_next", "news", "news_added", "minutes", "starts"]


def snapshot_path(day: str, snap_dir: Path = SNAP_DIR) -> Path:
    return snap_dir / f"fpl_availability_{day}.csv"


def rows_from_bootstrap(data: dict, snapshot_utc: str) -> list[list]:
    teams = {t["id"]: t["short_name"] for t in data.get("teams", [])}
    return [[snapshot_utc, e.get("id"), e.get("web_name"), teams.get(e.get("team")),
             e.get("element_type"), e.get("status"),
             e.get("chance_of_playing_this_round"), e.get("chance_of_playing_next_round"),
             e.get("news"), e.get("news_added"), e.get("minutes"), e.get("starts")]
            for e in data.get("elements", [])]


def _ssl_context() -> ssl.SSLContext:
    """Full certificate checking, with certifi's CA list (installed with requests)."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def _fetch(timeout: int) -> dict:
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0",
                                               "Accept-Encoding": "gzip"})
    raw = urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()).read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw)


def take_daily_snapshot(snap_dir: Path = SNAP_DIR, now: datetime | None = None,
                        fetch=_fetch, timeout: int = 20) -> dict:
    """Save today's snapshot unless it already exists. Returns a status dict
    {"status": "saved"|"exists"|"error", ...}; never raises."""
    try:
        now = now or datetime.now(timezone.utc)
        day = now.date().isoformat()
        out = snapshot_path(day, snap_dir)
        if out.exists():
            return {"status": "exists", "path": str(out)}
        data = fetch(timeout)
        rows = rows_from_bootstrap(data, now.isoformat(timespec="seconds"))
        if not rows:
            return {"status": "error", "error": "no players in response"}
        snap_dir.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            w.writerows(rows)
        tmp.replace(out)                      # atomic: no half-written day file
        flagged = sum(1 for r in rows if r[5] not in ("a", None))
        return {"status": "saved", "path": str(out), "players": len(rows),
                "flagged": flagged}
    except Exception as e:                    # never break the runner
        return {"status": "error", "error": str(e)}
