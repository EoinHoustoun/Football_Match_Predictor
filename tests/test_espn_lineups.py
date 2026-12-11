"""ESPN line-up cache: parser on a saved event, minutes, name mapping."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import data as fp_data
from scripts import fetch_espn_lineups as fel

FIXTURE = Path(__file__).parent / "fixtures" / "espn_lineup_606029.json"


@pytest.fixture
def event() -> dict:
    # Brentford 2-0 Arsenal, 13 Aug 2021 (ESPN event 606029), trimmed.
    return json.loads(FIXTURE.read_text())


def test_parse_event_rows_and_teams(event):
    rows = fel.parse_event(event)
    assert len(rows) == 40
    assert {r["team"] for r in rows} == {"Brentford", "Arsenal"}
    assert all(r["Date"] == "2021-08-13" and r["Season"] == "2021-22" for r in rows)
    home = [r for r in rows if r["home_away"] == "home"]
    assert {r["team"] for r in home} == {"Brentford"}
    assert {r["opponent"] for r in home} == {"Arsenal"}


def test_eleven_starters_and_formations(event):
    rows = fel.parse_event(event)
    for side, formation in (("home", "3-5-2"), ("away", "4-2-3-1")):
        starters = [r for r in rows if r["home_away"] == side and r["starter"]]
        assert len(starters) == 11
        assert {r["formation"] for r in starters} == {formation}
    raya = next(r for r in rows if r["name"] == "David Raya")
    assert raya["starter"] and raya["team"] == "Brentford" and raya["position"] == "G"


def test_minutes_from_substitutions(event):
    rows = {r["name"]: r for r in fel.parse_event(event)}
    assert rows["David Raya"]["minutes"] == 90
    assert rows["Kristoffer Ajer"]["minutes"] == 71          # off 71'
    assert rows["Mads Bech Sørensen"]["minutes"] == 19       # on 71'
    assert rows["Bukayo Saka"]["minutes"] == 31              # on 59'
    unused = [r for r in rows.values() if not r["starter"] and not r["subbed_in"]]
    assert unused and all(r["minutes"] == 0 for r in unused)


def test_minutes_edge_cases():
    base = {"starter": True, "subbedIn": False, "subbedOut": False, "plays": []}
    red = dict(base, plays=[{"redCard": True, "clock": "38'"}])
    assert fel.player_minutes(red) == 38
    on_off = {"starter": False, "subbedIn": True, "subbedOut": True,
              "plays": [{"substitution": True, "clock": "46'"},
                        {"substitution": True, "clock": "80'"}]}
    assert fel.player_minutes(on_off) == 34
    stoppage = dict(base, subbedOut=True,
                    plays=[{"substitution": True, "clock": "90'+3'"}])
    assert fel.player_minutes(stoppage) == 90
    no_clock = dict(base, subbedOut=True, plays=[{"substitution": True, "clock": None}])
    assert fel.player_minutes(no_clock) is None


def test_trim_summary_drops_bulk():
    raw = {
        "header": {"id": "1", "season": {"name": "2021-22 English Premier League"},
                   "competitions": [{"date": "2021-08-14T11:30Z",
                                     "status": {"type": {"name": "STATUS_FULL_TIME"}},
                                     "competitors": [
                                         {"homeAway": "home", "score": "5",
                                          "team": {"id": "360", "displayName": "Manchester United"}},
                                         {"homeAway": "away", "score": "1",
                                          "team": {"id": "357", "displayName": "Leeds United"}}]}]},
        "commentary": [{"text": "x"}] * 50,
        "rosters": [{"homeAway": "home", "formation": "4-2-3-1",
                     "team": {"id": "360", "displayName": "Manchester United"},
                     "roster": [{"starter": True, "jersey": "1", "subbedIn": False,
                                 "subbedOut": False, "athlete": {"id": "108482",
                                 "displayName": "David de Gea", "links": [1, 2]},
                                 "position": {"name": "Goalkeeper", "abbreviation": "G"},
                                 "stats": [{"name": "saves", "value": 3.0}]}]}],
    }
    t = fel.trim_summary(raw)
    assert "commentary" not in t
    assert t["event_id"] == "1" and t["status"] == "STATUS_FULL_TIME"
    p = t["rosters"][0]["roster"][0]
    assert p["athlete"] == {"id": "108482", "displayName": "David de Gea"}
    assert p["stats"] == {"saves": 3.0}


@pytest.mark.parametrize("espn, fd", [
    ("Manchester United", "Man United"),
    ("Manchester City", "Man City"),
    ("Nottingham Forest", "Nott'm Forest"),
    ("Wolverhampton Wanderers", "Wolves"),
    ("Brighton & Hove Albion", "Brighton"),
    ("AFC Bournemouth", "Bournemouth"),
    ("Tottenham Hotspur", "Tottenham"),
    ("Arsenal", "Arsenal"),
])
def test_name_mapping(espn, fd):
    assert fel.resolve_team(espn) == fd


def test_name_mapping_fuzzy_with_fd_names(monkeypatch):
    # Names outside the hardcoded map resolve against the football-data set.
    monkeypatch.setattr(fp_data, "KNOWN_FD_TEAMS", {"Luton", "Sheffield United", "Norwich"})
    assert fel.resolve_team("Luton Town") == "Luton"
    assert fel.resolve_team("Norwich City") == "Norwich"
    assert fel.resolve_team("Sheffield United") == "Sheffield United"


def test_uk_date_crosses_midnight():
    assert fel._uk_date("2023-08-11T19:00Z").isoformat() == "2023-08-11"
    assert fel._uk_date("2023-08-11T23:30Z").isoformat() == "2023-08-12"   # BST
    assert fel._uk_date("2023-12-11T23:30Z").isoformat() == "2023-12-11"   # GMT
