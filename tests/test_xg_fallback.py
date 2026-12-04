"""FotMob xG fallback + Understat cache survival (Understat outage, Nov 2026)."""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import data

FD = {"Brighton", "Nott'm Forest", "Man City", "Man United", "Wolves", "Newcastle",
      "Tottenham", "West Ham", "Leeds", "Hull", "Coventry", "Ipswich", "Bournemouth"}


def test_fotmob_names_map_to_football_data():
    cases = {
        "Brighton & Hove Albion": "Brighton", "Nottingham Forest": "Nott'm Forest",
        "Manchester City": "Man City", "Manchester United": "Man United",
        "Wolverhampton Wanderers": "Wolves", "Newcastle United": "Newcastle",
        "Tottenham Hotspur": "Tottenham", "West Ham United": "West Ham",
        "Leeds United": "Leeds", "Hull City": "Hull", "Coventry City": "Coventry",
        "Ipswich Town": "Ipswich", "AFC Bournemouth": "Bournemouth",
    }
    for raw, want in cases.items():
        assert data._fm_to_fd_name(raw, FD) == want, raw


def _detail(h, a):
    return {"content": {"stats": {"Periods": {"All": {"stats": [
        {"stats": [{"key": "total_shots", "stats": [10, 8]},
                   {"key": "expected_goals", "stats": [h, a]}]}]}}}}}


def test_match_xg_parses_and_rejects_missing():
    assert data._fm_match_xg(_detail("1.43", "1.21")) == (1.43, 1.21)
    assert data._fm_match_xg(_detail(None, None)) is None
    assert data._fm_match_xg({}) is None


def test_understat_cache_survives_failed_refresh(tmp_path, monkeypatch):
    """A failed refresh must serve yesterday's file, never delete it."""
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data, "_UNDERSTAT_YEARS", [data._CUR_SEASON_START - 1,
                                                   data._CUR_SEASON_START])
    payload = {"dates": [{"isResult": True, "h": {"title": "Arsenal"}, "a": {"title": "Hull"},
                          "datetime": "2026-11-07 15:00:00", "xG": {"h": "2.1", "a": "0.4"}}]}
    for y in data._UNDERSTAT_YEARS:
        f = tmp_path / f"understat_{y}.json"
        f.write_text(json.dumps(payload))
        old = time.time() - 3 * 86400          # older than the 24h refresh window
        os.utime(f, (old, old))

    def boom(*a, **k):
        raise ConnectionError("maintenance page")
    monkeypatch.setattr(data.requests, "get", boom)

    out = data._fetch_understat_xg()
    assert len(out) == 2                        # both seasons still served
    for y in data._UNDERSTAT_YEARS:
        assert (tmp_path / f"understat_{y}.json").exists()


# ── football-data xG, disk-only FotMob, and the no-xG betting guard (3 Dec 2026) ──

def _frame(**cols):
    base = {"Season": "2026-27", "xg_h_us": np.nan, "xg_a_us": np.nan, "xg_src": None}
    n = len(next(iter(cols.values())))
    return pd.DataFrame({**{k: [v] * n for k, v in base.items()}, **cols})


def test_football_data_fills_with_the_map_and_needs_both_sides():
    df = data._fill_from_football_data(_frame(HxG=["1.5", 1.0, "x"], AxG=[0.5, None, 1.0]))
    assert df.loc[0, "xg_h_us"] == 1.02 * 1.5 + 0.10
    assert df.loc[0, "xg_a_us"] == 1.02 * 0.5 + 0.10
    assert df["xg_src"].tolist()[0] == "footballdata"
    assert df["xg_h_us"].isna().tolist() == [False, True, True]


def test_understat_wins_and_absent_columns_are_a_no_op():
    df = _frame(HxG=[3.0], AxG=[3.0], xg_h_us=[1.1], xg_a_us=[0.9], xg_src=["understat"])
    out = data._fill_from_football_data(df)
    assert out.loc[0, "xg_h_us"] == 1.1 and out.loc[0, "xg_src"] == "understat"
    bare = _frame(xg_h_us=[np.nan])
    assert data._fill_from_football_data(bare)["xg_h_us"].isna().all()


def test_fotmob_cache_is_read_without_network_and_survives_a_corrupt_file(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    d = tmp_path / "fotmob"
    d.mkdir()
    good = _detail("1.0", "2.0")
    good["general"] = {"homeTeam": {"name": "Leeds United"}, "awayTeam": {"name": "Hull City"},
                       "matchTimeUTCDate": "2026-02-07T15:00:00.000Z"}
    (d / "1.json").write_text(json.dumps(good))
    (d / "2.json").write_text("{not json")

    def boom(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(data.requests, "get", boom)
    out = data._cached_fotmob_xg({"2025-26"}, FD)
    assert out[["HomeTeam", "AwayTeam"]].values.tolist() == [["Leeds", "Hull"]]
    assert out["xg_h_fm"].iloc[0] == 1.02 * 1.0 + 0.10
    assert data._cached_fotmob_xg({"2026-27"}, FD).empty


def _guard_frame(cur_real, cur_total, prev_real=100, prev_total=100):
    def part(season, real, total):
        return pd.DataFrame({"Season": [season] * total,
                             "xg_src": ["footballdata"] * real + [None] * (total - real)})
    cur, prev = max(data.SEASONS), sorted(data.SEASONS)[-2]
    return pd.concat([part(prev, prev_real, prev_total), part(cur, cur_real, cur_total)])


def test_guard_blocks_low_coverage_and_fails_closed():
    assert data.xg_ok(_guard_frame(90, 100))
    assert not data.xg_ok(_guard_frame(89, 100))
    assert not data.xg_ok(_guard_frame(0, 100))
    assert not data.xg_ok(_guard_frame(100, 100, prev_real=50))
    assert not data.xg_ok(_guard_frame(0, 0))                    # season failed to download
    assert not data.xg_ok(pd.DataFrame({"Season": ["2026-27"]}))  # no column
    assert data.xg_ok(_guard_frame(14, 20))                      # early-season lag
    assert not data.xg_ok(_guard_frame(0, 20))


def test_runner_and_app_both_stop_at_the_guard():
    root = Path(data.__file__).parent
    for f, placer in (("scripts/run_auto_bet.py", "fetch_live_odds(api_key)"),
                      ("app.py", "placed = pf.auto_place_value_bets(main_port"),
                      ("scripts/manual_odds_api_round.py", "Placing bets via")):
        src = (root / f).read_text()
        assert "not xg_ok(df)" in src, f
        assert src.index("not xg_ok(df)") < src.index(placer), f
