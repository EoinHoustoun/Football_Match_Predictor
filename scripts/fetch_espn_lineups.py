"""Local cache of Premier League starting line-ups from ESPN's public JSON.

Built so a later "who is missing" feature can be backtested on every PL match
from 2021-22 onward.

    .venv/bin/python scripts/fetch_espn_lineups.py fetch     # resumable
    .venv/bin/python scripts/fetch_espn_lineups.py parse     # -> lineups.csv
    .venv/bin/python scripts/fetch_espn_lineups.py validate  # coverage report

Request etiquette (approved by Eoin for light personal use): one request at a
time, at most one per second, a normal browser User-Agent, exponential backoff
on errors, and a hard stop when ESPN answers 403/429 repeatedly. Only ESPN is
contacted: the football-data match list is read from the CSVs already in
data/, never downloaded (load_data would also re-download live seasons and
hit Understat/FotMob).

Files (all under data/espn_lineups/):
    {event_id}.json      trimmed summary: header teams/date/score + rosters
    scoreboards.json     date -> [{id, status, home, away}] (resume state)
    index.csv            one row per cached event, ESPN and football-data names
    lineups.csv          one row per player per match
    fetch.log            progress log of the background fetch
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data as fp_data  # noqa: E402  (name maps only; nothing here downloads)

OUT_DIR = ROOT / "data" / "espn_lineups"
SCOREBOARD_URL = ("https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/"
                  "scoreboard?dates={day}")
SUMMARY_URL = ("https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/"
               "summary?event={event_id}")
USER_AGENT = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
              "AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/131.0.0.0 Safari/537.36")
MIN_INTERVAL = 1.05          # seconds between any two requests
MAX_ATTEMPTS = 4             # per URL, backoff 5, 10, 20 s between them
BLOCK_LIMIT = 3              # consecutive 403/429 answers before stopping
FAIL_LIMIT = 15              # consecutive failed URLs before stopping
FIRST_SEASON = "2021-22"
LONDON = ZoneInfo("Europe/London")
DONE_STATUSES = {"STATUS_FULL_TIME", "STATUS_FINAL", "STATUS_FINAL_AET",
                 "STATUS_FINAL_PEN"}


# --------------------------------------------------------------------------
# football-data matches (local CSVs only)
# --------------------------------------------------------------------------

def season_of(d: date) -> str:
    y = d.year if d.month >= 7 else d.year - 1
    return f"{y}-{str(y + 1)[-2:]}"


def load_fd_matches() -> pd.DataFrame:
    """Played PL matches 2021-22 onward from the cached football-data CSVs.

    Mirrors the parsing in data.load_data (latin-1, dayfirst dates) without
    any download. Also registers the team names so data._resolve_team_name's
    fuzzy fallback works exactly as it does in the app.
    """
    frames = []
    for season in fp_data.SEASONS:
        if season < FIRST_SEASON:
            continue
        path = fp_data.DATA_DIR / (season.replace("-", "") + ".csv")
        if not path.exists():
            continue
        df = pd.read_csv(path, encoding="latin-1")
        df["Season"] = season
        frames.append(df[["Date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]])
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    fp_data.KNOWN_FD_TEAMS.update(df["HomeTeam"].unique())
    fp_data.KNOWN_FD_TEAMS.update(df["AwayTeam"].unique())
    try:
        fp_data.load_promoted_team_names()   # local CSV read, no network
    except Exception:
        pass
    return df.sort_values("Date").reset_index(drop=True)


def resolve_team(espn_name: str) -> str:
    """ESPN display name -> football-data name, via data.py's resolver."""
    return fp_data._resolve_team_name(espn_name)


# --------------------------------------------------------------------------
# polite HTTP
# --------------------------------------------------------------------------

class Blocked(RuntimeError):
    pass


class PoliteClient:
    def __init__(self, log):
        self.log = log
        self.last = 0.0
        self.requests = 0
        self.blocked_streak = 0
        self.fail_streak = 0

    def _wait(self):
        gap = time.monotonic() - self.last
        if gap < MIN_INTERVAL:
            time.sleep(MIN_INTERVAL - gap)
        self.last = time.monotonic()

    def get_json(self, url: str):
        """JSON for url, or None after MAX_ATTEMPTS. Raises Blocked."""
        for attempt in range(MAX_ATTEMPTS):
            if attempt:
                time.sleep(5 * 2 ** (attempt - 1))
            self._wait()
            self.requests += 1
            req = urllib.request.Request(url, headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json, text/plain, */*",
                "Accept-Encoding": "gzip",
            })
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    raw = resp.read()
                    if resp.headers.get("Content-Encoding", "") == "gzip" or raw[:2] == b"\x1f\x8b":
                        raw = gzip.decompress(raw)
                self.blocked_streak = 0
                self.fail_streak = 0
                return json.loads(raw.decode("utf-8"))
            except urllib.error.HTTPError as e:
                self.log(f"HTTP {e.code} on {url} (attempt {attempt + 1})")
                if e.code in (403, 429):
                    self.blocked_streak += 1
                    if self.blocked_streak >= BLOCK_LIMIT:
                        raise Blocked(f"{self.blocked_streak} consecutive {e.code}s")
                    time.sleep(60)
                elif e.code == 404:
                    break
            except Exception as e:  # network, timeout, bad gzip/json
                self.log(f"error on {url} (attempt {attempt + 1}): {e!r}")
        self.fail_streak += 1
        if self.fail_streak >= FAIL_LIMIT:
            raise Blocked(f"{self.fail_streak} consecutive failed URLs")
        return None


# --------------------------------------------------------------------------
# trimming
# --------------------------------------------------------------------------

def _trim_player(p: dict) -> dict:
    ath = p.get("athlete") or {}
    pos = p.get("position") or {}
    out = {
        "athlete": {"id": ath.get("id"), "displayName": ath.get("displayName")},
        "position": {"name": pos.get("name"), "abbreviation": pos.get("abbreviation")},
        "starter": bool(p.get("starter")),
        "jersey": p.get("jersey"),
        "formationPlace": p.get("formationPlace"),
        "subbedIn": bool(p.get("subbedIn")),
        "subbedOut": bool(p.get("subbedOut")),
        "plays": [
            {k: pl.get(k) for k in ("substitution", "redCard", "yellowCard")}
            | {"clock": (pl.get("clock") or {}).get("displayValue")}
            for pl in (p.get("plays") or [])
        ],
    }
    if p.get("stats"):
        out["stats"] = {s.get("name"): s.get("value") for s in p["stats"]}
    return out


def trim_summary(summary: dict) -> dict:
    comp = summary["header"]["competitions"][0]
    status = (comp.get("status") or {}).get("type") or {}
    return {
        "event_id": str(summary["header"]["id"]),
        "date": comp.get("date"),
        "season": (summary["header"].get("season") or {}).get("name"),
        "status": status.get("name"),
        "competitors": [
            {"homeAway": c.get("homeAway"),
             "team": {"id": (c.get("team") or {}).get("id"),
                      "displayName": (c.get("team") or {}).get("displayName")},
             "score": c.get("score")}
            for c in comp.get("competitors", [])
        ],
        "rosters": [
            {"homeAway": r.get("homeAway"),
             "team": {"id": (r.get("team") or {}).get("id"),
                      "displayName": (r.get("team") or {}).get("displayName")},
             "formation": r.get("formation"),
             "roster": [_trim_player(p) for p in r.get("roster", [])]}
            for r in summary.get("rosters", [])
        ],
    }


# --------------------------------------------------------------------------
# fetch
# --------------------------------------------------------------------------

def _dates_to_query(fd: pd.DataFrame, today: date) -> list[str]:
    days = set(fd["Date"].dt.date)
    # Current season: football-data lags 1-3 days, so also cover every day
    # from its last row to yesterday. Few extra calls, and they find recent
    # matches football-data has not published yet.
    cur = fd[fd["Season"] == season_of(today)]
    if len(cur):
        d = cur["Date"].max().date() + timedelta(days=1)
        while d < today:
            days.add(d)
            d += timedelta(days=1)
    return sorted(x.strftime("%Y%m%d") for x in days)


def _load_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text())
    return default


def _save_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":")))
    tmp.replace(path)


def _scoreboard_events(page: dict) -> list[dict]:
    out = []
    for ev in page.get("events", []):
        try:
            comp = ev["competitions"][0]
            sides = {c["homeAway"]: c["team"]["displayName"] for c in comp["competitors"]}
            out.append({"id": str(ev["id"]), "date": ev.get("date"),
                        "status": comp["status"]["type"].get("name"),
                        "home": sides.get("home"), "away": sides.get("away")})
        except (KeyError, IndexError, TypeError):
            continue
    return out


def cmd_fetch(args) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "fetch.log"

    def log(msg: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        print(line, flush=True)
        with log_path.open("a") as fh:
            fh.write(line + "\n")

    fd = load_fd_matches()
    today = date.today()
    client = PoliteClient(log)
    sb_path = OUT_DIR / "scoreboards.json"
    boards: dict = _load_json(sb_path, {})
    days = _dates_to_query(fd, today)
    # A cached board for a day that could still change (recent) is re-read.
    recent = (today - timedelta(days=4)).strftime("%Y%m%d")
    todo_days = [d for d in days if d not in boards or d >= recent]
    if args.limit_days:
        todo_days = todo_days[: args.limit_days]
    t0 = time.time()
    log(f"start: {len(days)} match days, {len(todo_days)} scoreboards to fetch")

    try:
        for i, day in enumerate(todo_days, 1):
            page = client.get_json(SCOREBOARD_URL.format(day=day))
            if page is None:
                log(f"scoreboard {day}: FAILED, will retry next run")
                continue
            boards[day] = _scoreboard_events(page)
            _save_json_atomic(sb_path, boards)
            if i % 50 == 0:
                log(f"scoreboards {i}/{len(todo_days)} · requests {client.requests}")

        events = {e["id"]: e for evs in boards.values() for e in evs
                  if e["status"] in DONE_STATUSES}
        todo = sorted(eid for eid in events if not (OUT_DIR / f"{eid}.json").exists())
        if args.limit_events:
            todo = todo[: args.limit_events]
        log(f"summaries: {len(events)} finished events, {len(todo)} to fetch")
        for i, eid in enumerate(todo, 1):
            summary = client.get_json(SUMMARY_URL.format(event_id=eid))
            if summary is None:
                log(f"summary {eid}: FAILED, will retry next run")
                continue
            try:
                trimmed = trim_summary(summary)
            except (KeyError, IndexError, TypeError) as e:
                log(f"summary {eid}: unexpected shape {e!r}, skipped")
                continue
            _save_json_atomic(OUT_DIR / f"{eid}.json", trimmed)
            if i % 100 == 0:
                log(f"summaries {i}/{len(todo)} · requests {client.requests}")
    except Blocked as e:
        log(f"STOPPED: ESPN blocked or failing ({e}). Resume later with `fetch`.")
        write_index(fd)
        return 2
    finally:
        log(f"requests this run: {client.requests} in {time.time() - t0:.0f}s")

    n = write_index(fd)
    log(f"done: index.csv has {n} events")
    return 0


# --------------------------------------------------------------------------
# index + parse
# --------------------------------------------------------------------------

def _cached_events() -> list[dict]:
    out = []
    for path in sorted(OUT_DIR.glob("*.json")):
        if not path.stem.isdigit():
            continue
        out.append(json.loads(path.read_text()))
    return out


def _uk_date(iso: str) -> date:
    kick = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    if kick.tzinfo is None:
        kick = kick.replace(tzinfo=timezone.utc)
    return kick.astimezone(LONDON).date()


def write_index(fd: pd.DataFrame | None = None) -> int:
    if fd is None:
        load_fd_matches()
    rows = []
    for ev in _cached_events():
        sides = {c["homeAway"]: c for c in ev["competitors"]}
        d = _uk_date(ev["date"])
        rows.append({
            "event_id": ev["event_id"], "date": d.isoformat(),
            "kickoff_utc": ev["date"], "status": ev.get("status"),
            "espn_home": sides["home"]["team"]["displayName"],
            "espn_away": sides["away"]["team"]["displayName"],
            "Home": resolve_team(sides["home"]["team"]["displayName"]),
            "Away": resolve_team(sides["away"]["team"]["displayName"]),
            "home_score": sides["home"].get("score"),
            "away_score": sides["away"].get("score"),
            "season": season_of(d),
        })
    idx = pd.DataFrame(rows, columns=[
        "event_id", "date", "kickoff_utc", "status", "espn_home", "espn_away",
        "Home", "Away", "home_score", "away_score", "season"])
    idx = idx.sort_values(["date", "event_id"])
    idx.to_csv(OUT_DIR / "index.csv", index=False)
    return len(idx)


_CLOCK = re.compile(r"(\d+)")


def _clock_minute(display: str | None) -> int | None:
    """"70'" -> 70, "90'+3'" -> 90, "45'+2'" -> 45. None if absent."""
    if not display:
        return None
    m = _CLOCK.search(display)
    return int(m.group(1)) if m else None


def player_minutes(p: dict, full: int = 90) -> int | None:
    """Approximate minutes on a nominal 90, stoppage time ignored.

    Starter: until subbed off or sent off, else 90. Sub: from the minute he
    came on until 90 (or until subbed off / sent off). Unused sub: 0. None when
    a substitution or red card has no readable clock.
    """
    starter, sub_in, sub_out = p["starter"], p["subbedIn"], p["subbedOut"]
    if not starter and not sub_in:
        return 0
    subs = [_clock_minute(pl.get("clock")) for pl in p.get("plays", []) if pl.get("substitution")]
    reds = [_clock_minute(pl.get("clock")) for pl in p.get("plays", []) if pl.get("redCard")]
    if any(m is None for m in subs + reds):
        return None
    subs.sort()
    start = 0
    if not starter:
        if not subs:
            return None
        start = subs.pop(0)
    end = full
    if sub_out:
        if not subs:
            return None
        end = subs[0]
    if reds:
        end = min(end, min(reds))
    return max(0, min(end, full) - start)


def parse_event(ev: dict) -> list[dict]:
    d = _uk_date(ev["date"])
    teams = {r["homeAway"]: resolve_team(r["team"]["displayName"]) for r in ev["rosters"]}
    rows = []
    for r in ev["rosters"]:
        side = r["homeAway"]
        opp = "away" if side == "home" else "home"
        for p in r["roster"]:
            rows.append({
                "event_id": ev["event_id"],
                "Date": d.isoformat(),
                "Season": season_of(d),
                "team": teams.get(side),
                "opponent": teams.get(opp),
                "home_away": side,
                "formation": r.get("formation"),
                "athlete_id": p["athlete"]["id"],
                "name": p["athlete"]["displayName"],
                "position": (p.get("position") or {}).get("abbreviation"),
                "jersey": p.get("jersey"),
                "starter": p["starter"],
                "subbed_in": p["subbedIn"],
                "subbed_out": p["subbedOut"],
                "minutes": player_minutes(p),
            })
    return rows


LINEUP_COLUMNS = ["event_id", "Date", "Season", "team", "opponent", "home_away",
                  "formation", "athlete_id", "name", "position", "jersey",
                  "starter", "subbed_in", "subbed_out", "minutes"]


def cmd_parse(args) -> int:
    fd = load_fd_matches()
    write_index(fd)
    rows = [r for ev in _cached_events() for r in parse_event(ev)]
    out = pd.DataFrame(rows, columns=LINEUP_COLUMNS)
    out["minutes"] = out["minutes"].astype("Int64")
    out.to_csv(OUT_DIR / "lineups.csv", index=False)
    print(f"lineups.csv: {len(out)} rows, {out['event_id'].nunique()} events")
    return 0


# --------------------------------------------------------------------------
# validate
# --------------------------------------------------------------------------

def cmd_validate(args) -> int:
    fd = load_fd_matches()
    idx = pd.read_csv(OUT_DIR / "index.csv", dtype={"event_id": str})
    lu = pd.read_csv(OUT_DIR / "lineups.csv", dtype={"event_id": str})
    fd_names = set(fd["HomeTeam"]) | set(fd["AwayTeam"])

    bad = sorted((set(idx["Home"]) | set(idx["Away"])) - fd_names)
    print("ESPN names not resolving to a football-data name:", bad or "none")

    dup_ids = idx["event_id"][idx["event_id"].duplicated()].tolist()
    dup_fix = idx[idx.duplicated(["season", "Home", "Away"], keep=False)]
    print("duplicate event ids:", dup_ids or "none")
    print("duplicate fixtures (season, home, away):",
          "none" if dup_fix.empty else "\n" + dup_fix.to_string(index=False))

    m = fd.merge(idx, how="left", left_on=["Season", "HomeTeam", "AwayTeam"],
                 right_on=["season", "Home", "Away"])
    m["matched"] = m["event_id"].notna()
    m["date_ok"] = m["matched"] & (m["Date"].dt.strftime("%Y-%m-%d") == m["date"])
    m["score_ok"] = m["matched"] & (
        pd.to_numeric(m["home_score"], errors="coerce") == m["FTHG"]) & (
        pd.to_numeric(m["away_score"], errors="coerce") == m["FTAG"])

    st = (lu[lu["starter"]].groupby(["event_id", "home_away"]).size()
          .unstack(fill_value=0))
    good11 = set(st[(st.get("home", 0) == 11) & (st.get("away", 0) == 11)].index)
    m["eleven_each"] = m["event_id"].isin(good11)

    rep = m.groupby("Season").agg(
        fd_matches=("matched", "size"), matched=("matched", "sum"),
        date_ok=("date_ok", "sum"), score_ok=("score_ok", "sum"),
        eleven_each=("eleven_each", "sum"))
    print(rep.to_string())
    miss = m[~m["matched"]]
    if len(miss):
        print("football-data matches with no ESPN event:")
        print(miss[["Date", "Season", "HomeTeam", "AwayTeam"]].to_string(index=False))
    extra = idx.merge(fd, how="left", left_on=["season", "Home", "Away"],
                      right_on=["Season", "HomeTeam", "AwayTeam"], indicator=True)
    extra = extra[extra["_merge"] == "left_only"]
    print(f"ESPN events with no football-data row: {len(extra)}")
    if len(extra):
        print(extra[["event_id", "date", "Home", "Away", "status"]].to_string(index=False))
    off = m[m["matched"] & ~m["eleven_each"]]
    if len(off):
        print("matched events without 11 starters per side:")
        print(off[["event_id", "Date", "HomeTeam", "AwayTeam"]].to_string(index=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--limit-days", type=int, default=0)
    f.add_argument("--limit-events", type=int, default=0)
    sub.add_parser("parse")
    sub.add_parser("validate")
    args = ap.parse_args(argv)
    return {"fetch": cmd_fetch, "parse": cmd_parse, "validate": cmd_validate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
