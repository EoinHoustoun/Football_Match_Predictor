"""Provisional settlement from ESPN when football-data is late."""
from __future__ import annotations

import pandas as pd

import data
import portfolio as pf


def _results(*rows):
    return pd.DataFrame(
        [{"HomeTeam": h, "AwayTeam": a, "Date": pd.Timestamp(d),
          "FTHG": hg, "FTAG": ag,
          "FTR": "H" if hg > ag else "A" if ag > hg else "D"}
         for h, a, d, hg, ag in rows],
        columns=["HomeTeam", "AwayTeam", "Date", "FTHG", "FTAG", "FTR"])


def _port(*bets, bankroll=1000.0):
    return {"bankroll": bankroll, "bets": [dict(b) for b in bets]}


def _bet(home="Brentford", away="Man City", d="2026-12-05", stake=100.0,
         odds=4.0, market="D", status="pending"):
    return {"id": f"{home}{away}", "home": home, "away": away, "date": d,
            "market": market, "selection": "Draw", "stake": stake,
            "odds": odds, "status": status, "profit": None}


EMPTY = _results()


def test_official_result_wins_over_backup():
    p = _port(_bet())
    official = _results(("Brentford", "Man City", "2026-12-05", 1, 1))
    backup = _results(("Brentford", "Man City", "2026-12-05", 0, 1))
    assert pf.auto_settle(p, official, backup) == 1
    b = p["bets"][0]
    assert b["status"] == "won" and b["settle_source"] == "football-data"
    assert b["provisional"] is False
    assert p["bankroll"] == 1400.0


def test_backup_settles_provisionally():
    p = _port(_bet())
    backup = _results(("Brentford", "Man City", "2026-12-05", 1, 1))
    assert pf.auto_settle(p, EMPTY, backup) == 1
    b = p["bets"][0]
    assert b["status"] == "won" and b["profit"] == 300.0
    assert b["provisional"] is True and b["settle_source"] == "espn"
    assert p["bankroll"] == 1400.0


def test_no_backup_leaves_bet_pending():
    p = _port(_bet())
    assert pf.auto_settle(p, EMPTY) == 0
    assert p["bets"][0]["status"] == "pending"


def test_official_confirms_matching_provisional():
    p = _port(_bet())
    pf.auto_settle(p, EMPTY, _results(("Brentford", "Man City", "2026-12-05", 1, 1)))
    calls = []
    n = pf.auto_settle(p, _results(("Brentford", "Man City", "2026-12-05", 1, 1)),
                       on_correction=calls.append)
    b = p["bets"][0]
    assert n == 0 and calls == []
    assert b["provisional"] is False and b["settle_source"] == "football-data"
    assert "resettled_from" not in b
    assert p["bankroll"] == 1400.0
    # A third pass changes nothing.
    assert pf.auto_settle(p, _results(("Brentford", "Man City", "2026-12-05", 1, 1))) == 0
    assert p["bankroll"] == 1400.0


def test_official_corrects_wrong_provisional_win():
    p = _port(_bet())
    pf.auto_settle(p, EMPTY, _results(("Brentford", "Man City", "2026-12-05", 1, 1)))
    calls = []
    n = pf.auto_settle(p, _results(("Brentford", "Man City", "2026-12-05", 1, 2)),
                       on_correction=calls.append)
    b = p["bets"][0]
    assert n == 1 and len(calls) == 1
    assert b["status"] == "lost" and b["profit"] == -100.0
    assert b["resettled_from"] == "won"
    assert p["bankroll"] == 1000.0          # the 400 return is taken back


def test_official_corrects_wrong_provisional_loss():
    p = _port(_bet())
    pf.auto_settle(p, EMPTY, _results(("Brentford", "Man City", "2026-12-05", 0, 1)))
    assert p["bankroll"] == 1000.0
    pf.auto_settle(p, _results(("Brentford", "Man City", "2026-12-05", 2, 2)))
    b = p["bets"][0]
    assert b["status"] == "won" and b["resettled_from"] == "lost"
    assert p["bankroll"] == 1400.0


def test_backup_result_days_skips_today_and_known_results():
    p1 = _port(_bet(d="2026-12-05"),
               _bet(home="Chelsea", away="Liverpool", d="2026-12-05"),
               _bet(home="Spurs", away="Arsenal", d="2026-12-07"),
               _bet(home="X", away="Y", d="2026-12-01", status="won"))
    official = _results(("Chelsea", "Liverpool", "2026-12-05", 3, 0))
    days = pf.backup_result_days([p1], official, today="2026-12-07")
    assert days == [pd.Timestamp("2026-12-05")]


def _event(home, away, hg, ag, status="STATUS_FULL_TIME", completed=True,
           when="2026-12-05T15:00Z"):
    return {"date": when, "competitions": [{
        "status": {"type": {"name": status, "completed": completed}},
        "competitors": [
            {"homeAway": "home", "score": str(hg), "team": {"displayName": home}},
            {"homeAway": "away", "score": str(ag), "team": {"displayName": away}},
        ]}]}


def test_fetch_espn_results_keeps_only_full_time(monkeypatch):
    page = {"events": [
        _event("Brentford", "Manchester City", 1, 1, when="2026-12-05T20:00Z"),
        _event("AFC Bournemouth", "Hull City", 0, 2),
        _event("Chelsea", "Liverpool", 1, 0, status="STATUS_IN_PROGRESS",
               completed=False),
        _event("Everton", "Fulham", 0, 0, status="STATUS_POSTPONED",
               completed=False),
    ]}
    monkeypatch.setattr(data, "_fetch_json_with_backoff", lambda *a, **k: page)
    out = data.fetch_espn_results([pd.Timestamp("2026-12-05")])
    assert list(zip(out["HomeTeam"], out["AwayTeam"], out["FTR"])) == [
        ("Brentford", "Man City", "D"), ("Bournemouth", "Hull", "A")]
    assert (out["Date"] == pd.Timestamp("2026-12-05")).all()


def test_fetch_espn_results_survives_failed_day(monkeypatch):
    monkeypatch.setattr(data, "_fetch_json_with_backoff", lambda *a, **k: None)
    out = data.fetch_espn_results([pd.Timestamp("2026-12-05")])
    assert out.empty and "FTR" in out.columns


def test_notify_formats_provisional_and_correction():
    import notify
    m = notify.format_event({"type": "settled", "portfolio": "main",
                             "match": "Brentford vs Man City", "market": "D",
                             "result": "won", "profit": 300, "source": "espn"})
    assert "provisional" in m["body"]
    c = notify.format_event({"type": "resettled", "portfolio": "main",
                             "match": "Brentford vs Man City", "market": "D",
                             "result": "lost", "was": "won", "profit": -100})
    assert c is not None and "corrected" in c["title"]
