"""The picture at the top of each page says what the page's numbers say."""
import re

import pytest

import floodlights as F
import scenes as S


def text(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


def match(ours=39, bookies=28, bets=()):
    return {"home": {"name": "Fulham"}, "away": {"name": "Brentford"}, "when": "Sat 15:00",
            "ours": ours, "bookies": bookies, "bets": list(bets)}


def test_match_wall():
    t = text(S.match_wall([match(bets=[{"line": "Main", "stake": "£254"}]), match(30, None)], {}, "x"))
    assert "39" in t and "Bookies say 28" in t and "Main £254" in t
    assert t.count("Bookies say") == 1                      # no price, no claim


def test_results_stamp_only_our_own_bets_on_that_day():
    r = {"home": "Hull", "away": "Leeds", "hg": 1, "ag": 1, "date": "2026-12-05"}
    b = {"home": "Hull", "away": "Leeds", "date": "2026-12-05", "profit": 2415.2}
    assert "WON £2,415" in text(S.result_wall([r], [b], {}, "x"))
    assert "LOST £50" in text(S.result_wall([r], [{**b, "profit": -50}], {}, "x"))
    other = text(S.result_wall([r], [{**b, "date": "2026-04-05"}], {}, "x"))
    assert "WON" not in other and "LOST" not in other


@pytest.mark.parametrize("h,d", [(.613, .247), (.333, .334), (.405, .19), (.255, .245)])
def test_poster_counts_always_add_to_100(h, d):
    t = S.poster("Arsenal", "Chelsea", {"home_win": h, "draw": d, "away_win": 1 - h - d}, {}, {})
    nums = [int(x) for x in re.findall(r"<b>(\d+)</b>", t)]
    assert sum(nums) == 100 and abs(nums[1] - d * 100) <= 1


def test_honesty_words_and_dots():
    keen = S.honesty(.38, .24, 142)
    assert "Too keen" in keen and keen.count('class="y"') == 24 and keen.count('class="o"') == 14
    assert "About right" in S.honesty(.30, .29, 100)
    assert "Too shy" in S.honesty(.30, .38, 100)


def test_names_are_escaped():
    bad = "<script>x</script>"
    html = (S.club(bad, bad, ["W", bad], {}, {}) + S.lights([("go", bad, bad, bad)], bad)
            + S.board([(bad, bad, bad)]) + S.podium([(bad, bad, bad)], {}, {}, bad))
    assert "<script" not in html


def test_one_line_and_finite():
    # A blank line inside st.markdown HTML turns the rest into literal text.
    assert "\n" not in S.match_wall([match()], {}, "x") + S.club("Hull", "x", ["W"], {}, {})
    assert "infinite" not in S.CSS and "prefers-reduced-motion" in S.CSS
