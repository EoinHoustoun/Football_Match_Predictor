"""The Tickets page says exactly what the portfolio dicts say."""
import datetime as dt

import pandas as pd

import tickets as T

TODAY = dt.date(2026, 12, 12)


def bet(h, a, status="pending", date="2026-12-13", **k):
    b = {"id": f"{h[:3]}{a[:3]}{date}{status}", "home": h, "away": a, "date": date, "market": "D",
         "odds": 4.0, "stake": 100.0, "status": status, "profit": None, "model_prob": .32}
    if status == "won":
        b["profit"] = b["stake"] * (b["odds"] - 1)
    if status == "lost":
        b["profit"] = -b["stake"]
    b.update(k)
    return b


MAIN = {"initial_bankroll": 1000.0, "bets": [
    bet("Arsenal", "Bournemouth", stake=200.0, odds=4.3),
    bet("Liverpool", "Leeds", date="2026-12-12"),
    bet("Chelsea", "Everton", "won", "2026-12-05", closing_odds=3.8),
    bet("Hull", "Wolves", "lost", "2026-12-06", closing_odds=4.2),
    bet("Fulham", "Leeds", "lost", "2026-11-01"),
    bet("Spurs", "Leeds", "void", "2026-11-02"),
]}
TWO = {"initial_bankroll": 500.0, "bets": [bet("Arsenal", "Bournemouth", stake=50.0, odds=4.3, v2_size_prob=.27)]}
BADGES = {"Arsenal": "https://x/359.png"}


def views(scores=None):
    return T.view([("Main", MAIN), ("Mock Two", TWO)], BADGES, scores, TODAY)


def test_money_matches_the_dict():
    v = views()[0]
    assert v["count"] == 2 and v["settled"] == 3 and v["won"] == 1     # void bets are left out
    assert v["profit"] == 300 - 100 - 100 and v["bank"] == 1100
    assert v["at_risk"] == "£300.00" and v["share"] == round(300 / 1100 * 100)
    assert v["yield"] == "+33.3%" and v["expected"] == round(3 * .25)
    assert v["season"]["pts"] == [1000, 900, 1200, 1100] and v["season"]["change"] == "+£100.00"
    assert v["season"]["beat"] == 1 and v["season"]["priced"] == 2           # 4.0 beat a 3.8 close, not a 4.2 one


def test_tickets_by_day_biggest_first_and_honest_bookies():
    days = views()[0]["days"]
    assert [d["label"] for d in days] == ["Today, Sat 12 Dec", "Tomorrow, Sun 13 Dec"]
    t = days[1]["tickets"][0]
    assert (t["home"], t["ours"], t["bookies"], t["pays"]) == ("Arsenal", 32, 23, "£860.00")
    assert t["hb"] == BADGES["Arsenal"] and days[0]["tickets"][0]["hb"] == ""     # no badge, no broken image
    assert t["twin"] == {"line": "Mock Two", "stake": "£50.00"}
    two = views()[1]["days"][0]["tickets"][0]
    assert two["sized"] == 27 and two["twin"]["line"] == "Main"


def test_stubs_scores_and_months():
    v = views({("2026-12-05", "Chelsea", "Everton"): "1-1"})[0]
    assert [s["home"] for s in v["recent"]] == ["Hull", "Chelsea"]           # newest first, last 3 days only
    assert v["recent"][1]["score"] == "1-1" and v["recent"][0]["score"] == "v"
    assert v["recent"][1]["profit"] == "+£300.00" and v["recent"][0]["profit"] == "-£100.00"
    assert [m["name"] for m in v["months"]] == ["December 2026", "November 2026"]
    assert v["months"][0]["won"] == 1 and v["months"][0]["profit"] == "+£200.00"


def test_scores_from_results():
    df = pd.DataFrame({"Date": pd.to_datetime(["2026-12-05", "2026-12-06"]), "HomeTeam": ["Chelsea", "Hull"],
                       "AwayTeam": ["Everton", "Wolves"], "FTHG": [1, None], "FTAG": [1, 2]})
    assert T.scores_from_results(df) == {("2026-12-05", "Chelsea", "Everton"): "1-1"}
    assert T.scores_from_results(None) == {} and T.scores_from_results(pd.DataFrame()) == {}


def test_empty_portfolio_is_fine():
    v = T.view([("Main", {"initial_bankroll": 0, "bets": []})], {}, None, TODAY)[0]
    assert v["count"] == 0 and v["recent"] == [] and v["share"] == 0 and v["season"]["pts"] == [0]


def test_page_is_read_only_and_motion_stops():
    assert "infinite" not in T.CSS and "prefers-reduced-motion" in T.CSS
    assert "setTriggerValue" not in T.JS and "setStateValue" not in T.JS     # nothing goes back to Python
    assert "—" not in T.JS + T.CSS and "–" not in T.JS + T.CSS


def test_latest_results_use_the_last_matchday_rule():
    p = {"initial_bankroll": 0, "bets": [bet("A", "B", "won", d) for d in ("2026-12-01", "2026-12-02", "2026-12-06")]}
    recent = T.view([("Main", p)], {}, None, TODAY)[0]["recent"]
    assert len(recent) == 2                                                 # 6 Dec and 2 Dec (4 days, inclusive); not 1 Dec


def test_main_only_hides_the_switch_and_other_line(monkeypatch):
    seen = {}
    monkeypatch.setattr(T, "_page", lambda **k: seen.update(k))
    T.render([("Main", MAIN)], BADGES)
    (only,) = seen["data"]["lines"]
    assert all(t["twin"] is None for d in only["days"] for t in d["tickets"])
    assert "ONE = L.length === 1" in T.JS and "Latest results" in T.JS and "our price implied" in T.JS
