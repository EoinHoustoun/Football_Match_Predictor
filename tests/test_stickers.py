"""The album shows every landed draw and counts the misses, straight from the dicts."""
import stickers as S


def bet(h, a, status, date, market="D", odds=4.0, stake=100.0, **k):
    profit = stake * (odds - 1) if status == "won" else (-stake if status == "lost" else None)
    return {"id": f"{h}{a}{date}", "home": h, "away": a, "date": date, "market": market, "odds": odds,
            "stake": stake, "status": status, "profit": profit, "model_prob": .31, **k}


MAIN = {"bets": [
    bet("Chelsea", "Everton", "won", "2026-12-05"),
    bet("Arsenal", "Leeds", "won", "2026-11-02", odds=5.0, stake=200.0),
    bet("Hull", "Wolves", "lost", "2026-12-06"),
    bet("Fulham", "Leeds", "lost", "2026-11-01"),
    bet("Spurs", "Leeds", "won", "2026-11-03", market="under25"),      # not a draw: not in the album
    bet("Brighton", "Everton", "pending", "2026-12-13"),               # not settled: not in the album
    bet("Ipswich", "Leeds", "void", "2026-10-01"),
]}
TWO = {"bets": [bet("Chelsea", "Everton", "won", "2026-12-05", stake=40.0)]}
BADGES = {"Chelsea": "https://a.espncdn.com/i/teamlogos/soccer/500/363.png"}
FACES = {"Chelsea": {"photo": "https://x/p.png", "name": "Palmer"}}


def test_album_counts_landed_and_missed():
    a = S.view([("Main", MAIN), ("Mock Two", TWO)], BADGES, FACES, {("2026-12-05", "Chelsea", "Everton"): "1-1"})[0]
    assert (a["stuck"], a["missed"], a["tried"]) == (2, 2, 4)
    assert a["expected"] == round(.25 * 3 + .2) and a["net"] == "+£900.00"   # 300 + 800 - 100 - 100
    assert [m["name"] for m in a["months"]] == ["December 2026", "November 2026"]
    assert [(m["stuck"], m["missed"], m["profit"]) for m in a["months"]] == [(1, 1, "+£200.00"), (1, 1, "+£700.00")]
    assert a["best"] == "ArsenalLeeds2026-11-02"                              # the biggest win leads


def test_sticker_detail_is_true_to_the_bet():
    a = S.view([("Main", MAIN), ("Mock Two", TWO)], BADGES, FACES, {("2026-12-05", "Chelsea", "Everton"): "1-1"})[0]
    s = next(x for x in a["stickers"] if x["home"]["name"] == "Chelsea")
    assert (s["score"], s["profit"], s["stake"], s["odds"], s["ours"], s["bookies"]) == ("1-1", "+£300.00", "£100.00", "4.00", 31, 25)
    assert s["home"]["badge"].endswith("/500-dark/363.png") and s["home"]["player"] == "Palmer"
    assert s["twin"] == "Mock Two" and s["when"] == "Sat 5 Dec"
    other = next(x for x in a["stickers"] if x["home"]["name"] == "Arsenal")
    assert other["score"] == "X" and other["twin"] is None and other["home"]["face"] == ""


def test_an_empty_season_is_fine():
    a = S.view([("Main", {"bets": []})], {}, {})[0]
    assert a["stickers"] == [] and a["best"] is None and a["months"] == [] and a["net"] == "+£0.00"


def test_read_only_finite_motion_no_dashes():
    assert "infinite" not in S.CSS and "prefers-reduced-motion" in S.CSS
    assert "setTriggerValue" not in S.JS and "setStateValue" not in S.JS
    assert "—" not in S.JS + S.CSS and "–" not in S.JS + S.CSS


def test_main_only_has_no_twin_and_says_my_album(monkeypatch):
    seen = {}
    monkeypatch.setattr(S, "_album", lambda **k: seen.update(k))
    S.render([("Main", MAIN)], BADGES, FACES)
    (only,) = seen["data"]["lines"]
    assert all(s["twin"] is None for s in only["stickers"])
    assert '"My album"' in S.JS and "Our price implied" in S.JS
