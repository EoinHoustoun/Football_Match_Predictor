"""Red pill / blue pill harness: the statistics and the pre-registered verdicts."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import red_blue as R  # noqa: E402


def test_holm_matches_textbook():
    adj = R.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == 0.03                   # 3 x 0.01
    assert abs(adj["c"] - 0.06) < 1e-12       # 2 x 0.03
    assert abs(adj["b"] - 0.06) < 1e-12       # max(1 x 0.04, previous) keeps it monotone


def test_holm_caps_at_one():
    assert R.holm({"a": 0.6, "b": 0.7})["a"] == 1.0


def test_boot_mean_detects_a_real_shift_and_not_noise():
    rng = np.random.default_rng(0)
    assert R.boot_mean(rng.normal(0.5, 1, 400))["p"] < 0.001
    assert R.boot_mean(rng.normal(0.0, 1, 400))["p"] > 0.01


def test_boot_mean_small_sample_is_never_significant():
    assert R.boot_mean(np.array([-1.0, -1.0, -1.0]))["p"] == 1.0


def _r(mean, p, good=3, total=4, clv_ok=True, kind="gate", removed=50, n=50):
    return {"kind_": kind, "removed": {"n": removed},
            "effect": {"mean": mean, "p": p, "n": n},
            "favours_challenger": mean < 0, "season_good": good,
            "season_total": total, "clv_not_worse": clv_ok}


def test_verdicts():
    assert R.verdict(_r(-0.3, 0.001), 0.004) == "RED"
    assert R.verdict(_r(-0.3, 0.001), 0.2) == "GREY"            # fails after Holm
    assert R.verdict(_r(-0.3, 0.001, good=2), 0.004) == "GREY"  # not consistent by season
    assert R.verdict(_r(-0.3, 0.001, clv_ok=False), 0.004) == "GREY"
    assert R.verdict(_r(+0.2, 0.001), 0.004) == "BLUE"          # favours the champion
    assert R.verdict(_r(-0.3, 0.001, removed=0), 0.004) == "NO-OP"
    assert R.verdict(_r(-1.0, 0.001, n=2), 0.004) == "GREY"     # too few to judge


def test_bets_respects_live_gates(monkeypatch):
    monkeypatch.setattr(R, "POLICY", {
        "raw_floor": 0.30, "min_prob": 0.21, "min_ev": 0.23, "max_ev": None,
        "prob_cap": 0.45, "calibrated": True, "min_team_elo": None,
        "skip_months": (3, 4), "skip_weekdays": (0,), "price_col": "MaxD"})
    lay = pd.DataFrame({
        "Date": pd.to_datetime(["2026-10-10", "2026-10-10", "2026-03-14",
                                "2026-10-12", "2026-10-10"]),   # Sat, Sat, March, Monday, Sat
        "Season": "2026-27", "y_d": [1.0, 0, 1, 1, 0],
        "MaxD": [4.0, 4.0, 4.0, 4.0, 4.0], "mk_d": [0.25] * 5,
        "home_elo": [1600] * 5, "away_elo": [1600] * 5})
    raw = np.array([0.35, 0.29, 0.35, 0.35, 0.35])               # 2nd below the raw floor
    cal = np.array([0.35, 0.35, 0.35, 0.35, 0.30])               # 5th: EV 0.20 < 0.23
    b = R.bets(lay, raw, cal)
    assert list(b.index) == [0]
    assert b["profit"].iloc[0] == 3.0
    assert abs(b["clv"].iloc[0] - 0.0) < 1e-12                   # 4.0 x 0.25 - 1
