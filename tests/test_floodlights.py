"""The Home posters say what the model, the market and the portfolios say."""
import datetime as dt

import pytest

import floodlights as F


def pred(h, a, draw, day="2026-12-13", utc="2026-12-13T14:00Z"):
    return {"home": h, "away": a, "fix_date": dt.date.fromisoformat(day), "time_utc": utc,
            "main": {"draw": draw}}


def bet(h, a, **k):
    return {"home": h, "away": a, "date": "2026-12-13", "market": "D", "odds": 4.3,
            "stake": 2096.66, "status": "pending", **k}


STATE = {"preds": [pred("Chelsea", "Leeds", .24, utc="2026-12-13T12:00Z"), pred("Arsenal", "Bournemouth", .3461)],
         "odds": {("Arsenal", "Bournemouth"): {"_pinnacle": {"H": 1.5, "D": 4.4, "A": 6.5}}}}


def test_numbers_bets_and_order():
    two = {"bets": [bet("Arsenal", "Bournemouth", status="lost"),
                    bet("Arsenal", "Bournemouth", date="2026-04-13")]}
    ms = F.matches(STATE, [("Main", {"bets": [bet("Arsenal", "Bournemouth")]}), ("Mock Two", two)], {}, {})
    assert [m["home"]["name"] for m in ms] == ["Arsenal", "Chelsea"]        # backed first
    assert ms[0]["ours"] == 35 and ms[0]["bookies"] == 22
    assert [(b["line"], b["stake"], b["odds"]) for b in ms[0]["bets"]] == [("Main", "£2,097", "4.30")]
    assert ms[1]["bookies"] is None and ms[1]["bets"] == []                 # no price, no claim


def test_clashing_shirts_change_colour():
    h, a = F.pair_colours("Liverpool", "Arsenal")
    assert a == F.COLOURS["Arsenal"][1] != h
    assert F.pair_colours("Liverpool", "Man City")[1] == F.COLOURS["Man City"][0]


def lum(c):
    v = [x / 255 for x in F._rgb(c)]
    v = [x / 12.92 if x <= .03928 else ((x + .055) / 1.055) ** 2.4 for x in v]
    return .2126 * v[0] + .7152 * v[1] + .0722 * v[2]


@pytest.mark.parametrize("colour", sorted({c for p in (*F.COLOURS.values(), F.DEFAULT) for c in p}))
def test_text_is_readable_on_every_shirt(colour):
    assert (1.05) / (lum(colour) + .05) >= 4.5
    assert (lum("#ffd600") + .05) / (lum(colour) + .05) >= 3


def test_a_missing_faces_file_is_fine(monkeypatch, tmp_path):
    monkeypatch.setattr(F, "FACES", tmp_path / "none.json")
    assert F.load_faces() == {}


def test_motion_always_stops():
    assert "infinite" not in F.CSS and "prefers-reduced-motion" in F.CSS


def test_dark_badges_except_the_club_without_one():
    url = "https://a.espncdn.com/i/teamlogos/soccer/500/{}.png"
    assert F.dark_badge(url.format(367)).endswith("/500-dark/367.png")
    assert F.dark_badge(url.format(388)) == url.format(388)
    assert F.dark_badge("") == ""
