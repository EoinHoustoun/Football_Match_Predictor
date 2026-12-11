"""FotMob shot-quality features: no look-ahead, and the stack respects time."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import research_fotmob_shots as S  # noqa: E402

TEAMS = ["A", "B", "C", "D"]


def _toy_matches(n_rounds: int = 12, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, day = [], pd.Timestamp("2025-08-16")
    for r in range(n_rounds):
        order = rng.permutation(TEAMS)
        for i, (h, a) in enumerate([(order[0], order[1]), (order[2], order[3])]):
            # two matches on the same day in every round: tests the strict "<"
            row = {"Date": day, "Home": h, "Away": a}
            for p in ("h_", "a_"):
                op, sp = rng.gamma(2, 0.5), rng.gamma(1, 0.2)
                row.update({p + "op_xg": op, p + "sp_xg": sp, p + "npxg": op + sp,
                            p + "shots": float(rng.integers(5, 20)),
                            p + "bc": float(rng.integers(0, 5))})
            rows.append(row)
        day += pd.Timedelta(days=7)
    return pd.DataFrame(rows)


FEATS = [c for c in S.build_features(_toy_matches()).columns
         if c not in ("Date", "Home", "Away")]


def test_features_do_not_change_when_later_matches_are_removed():
    m = _toy_matches()
    full = S.build_features(m)
    for cut in m["Date"].unique()[3:]:
        part = S.build_features(m[m["Date"] <= cut].reset_index(drop=True))
        a = full[full["Date"] <= cut].reset_index(drop=True)
        pd.testing.assert_frame_equal(a[FEATS], part[FEATS], check_dtype=False)


def test_features_ignore_the_match_itself_and_same_day_matches():
    m = _toy_matches()
    base = S.build_features(m)
    last = m["Date"].max()
    m2 = m.copy()
    m2.loc[m2["Date"] == last, ["h_op_xg", "a_op_xg", "h_npxg", "a_npxg", "h_bc", "a_bc"]] = 99.0
    after = S.build_features(m2)
    sel = base["Date"] == last
    pd.testing.assert_frame_equal(base.loc[sel, FEATS], after.loc[sel, FEATS],
                                  check_dtype=False)


def test_min_prev_gives_no_features_early():
    f = S.build_features(_toy_matches())
    first = f[f["Date"] == f["Date"].min()]
    assert not first["has_feat"].any()
    assert f["has_feat"].iloc[-1]


def test_parse_match_drops_penalties_and_own_goals():
    detail = {
        "general": {"matchTimeUTCDate": "2025-08-15T19:00:00.000Z",
                    "homeTeam": {"name": "H", "id": 1}, "awayTeam": {"name": "A", "id": 2}},
        "content": {"shotmap": {"shots": [
            {"teamId": 1, "expectedGoals": 0.3, "situation": "RegularPlay"},
            {"teamId": 1, "expectedGoals": 0.79, "situation": "Penalty"},
            {"teamId": 1, "expectedGoals": 0.5, "situation": "RegularPlay", "isOwnGoal": True},
            {"teamId": 2, "expectedGoals": 0.2, "situation": "FromCorner"},
        ]}, "stats": {"Periods": {"All": {"stats": [
            {"stats": [{"key": "big_chance", "stats": [2, 1]}]}]}}}},
    }
    r = S.parse_match(detail)
    assert r["h_op_xg"] == pytest.approx(0.3) and r["h_shots"] == 1
    assert r["a_sp_xg"] == pytest.approx(0.2) and r["a_npxg"] == pytest.approx(0.2)
    assert (r["h_bc"], r["a_bc"]) == (2.0, 1.0)


def test_stack_predictions_valid_and_need_100_earlier_matches():
    """Real cache: every stacked prob is a probability, and the first refit
    only happens once 100 featured matches exist strictly before it."""
    import pickle
    import red_blue as R
    preds = R.fotmob_stack_preds()
    assert preds, "expected stacked predictions on the real cache"
    assert all(0 < p < 1 for p in preds.values())
    feats = pickle.loads(S.OUT.read_bytes())          # our own research output
    featured = feats.loc[feats["has_feat"], "Date"]
    first = min(k[0] for k in preds)
    assert (featured < first).sum() >= R.FOTMOB_MIN_TRAIN
