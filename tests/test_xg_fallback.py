"""FotMob xG fallback + Understat cache survival (Understat outage, Nov 2026)."""
import json
import os
import time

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
