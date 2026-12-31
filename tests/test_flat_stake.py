"""Mock Two: the same share of cash on every bet (`v2_flat_stake_pct`).

Walk-forward 2023-24 on (185 bets), draws the model was surest about won least
often, so confidence-sized stakes put the most money on the weakest bets.
Selection is unchanged: only the stake differs.
"""
from __future__ import annotations

import pytest

import portfolio as pf


def _port(**settings) -> dict:
    return {"initial_bankroll": 10_000.0, "bankroll": 10_000.0, "bets": [],
            "settings": {"kelly_fraction": 0.5, "max_stake_pct": 0.25,
                         "auto_markets": ["D"], "min_prob": 0.20,
                         "use_calibrated_probs": False, "use_uncertainty_kelly": False,
                         "use_simultaneous_kelly": True, **settings}}


def _cand(home: str, prob: float, odds: float = 4.5) -> dict:
    return {"home": home, "away": home + "2", "date": "2027-01-09", "market": "D",
            "selection": "Draw", "model_prob": prob, "odds": odds, "ev": 0.5}


CANDS = [_cand("A", 0.42), _cand("B", 0.33), _cand("C", 0.10)]


def test_flat_places_the_same_bets_with_an_equal_share_of_cash():
    kelly = pf.auto_place_value_bets_v2(_port(), CANDS, 0.05)
    flat = pf.auto_place_value_bets_v2(_port(v2_flat_stake_pct=0.03), CANDS, 0.05)
    assert [b["home"] for b in flat] == [b["home"] for b in kelly] == ["A", "B"]
    assert flat[0]["stake"] == pytest.approx(300.0)
    assert flat[1]["stake"] == pytest.approx(9_700 * 0.03)
    assert kelly[0]["stake"] > kelly[1]["stake"]


def test_flat_records_what_kelly_would_have_staked():
    kelly = pf.auto_place_value_bets_v2(_port(), CANDS[:1], 0.05)[0]
    flat = pf.auto_place_value_bets_v2(_port(v2_flat_stake_pct=0.03), CANDS[:1], 0.05)[0]
    assert flat["v2_flat_stake_pct"] == 0.03
    assert flat["v2_kelly_pct_alt"] * 10_000 == pytest.approx(kelly["stake"], abs=0.02)
    assert "v2_flat_stake_pct" not in kelly


def test_flat_still_obeys_the_exposure_cap():
    bets = pf.auto_place_value_bets_v2(
        _port(v2_flat_stake_pct=0.03, max_exposure_pct=0.04, exposure_cap_mode="prorata"), CANDS, 0.05)
    assert sum(b["stake"] for b in bets) <= 400.01


def test_flat_never_touches_main():
    a = pf.auto_place_value_bets(_port(), CANDS[:1], 0.05)
    b = pf.auto_place_value_bets(_port(v2_flat_stake_pct=0.03), CANDS[:1], 0.05)
    assert a[0]["stake"] == b[0]["stake"]
