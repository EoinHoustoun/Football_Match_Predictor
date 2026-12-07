"""Mock Two's selectable Dixon-Coles layer (22 Nov 2026 trial)."""
import numpy as np
import pandas as pd

import models as m


def _history(synthetic_match_history: pd.DataFrame) -> pd.DataFrame:
    df = synthetic_match_history.copy()
    if "xg_h" not in df.columns:
        # xG that runs 15% hot against goals, as live has since 2024-25
        df["xg_h"] = (df["FTHG"].astype(float) + 0.3) * 1.15
        df["xg_a"] = (df["FTAG"].astype(float) + 0.3) * 1.15
    return df


def test_scale_makes_weighted_xg_equal_goals(synthetic_match_history):
    df = _history(synthetic_match_history)
    out = m.scale_xg_to_goals(df, 26)
    w = np.exp(-(df["Date"].max() - df["Date"]).dt.days / (26 * 7))
    goals = (w * (df["FTHG"] + df["FTAG"])).sum()
    assert np.isclose((w * (out["xg_h"] + out["xg_a"])).sum(), goals)
    # the input frame is not modified, and nothing but xG changes
    assert not np.allclose(out["xg_h"], df["xg_h"])
    pd.testing.assert_frame_equal(out.drop(columns=["xg_h", "xg_a"]),
                                  df.drop(columns=["xg_h", "xg_a"]))


def test_scale_is_a_no_op_without_xg(synthetic_match_history):
    df = synthetic_match_history.drop(columns=["xg_h", "xg_a"], errors="ignore")
    assert m.scale_xg_to_goals(df, 26) is df


def test_default_variant_is_kn(synthetic_match_history):
    df = _history(synthetic_match_history)
    for settings in (None, {}, {"v2_dc_variant": "kn"}):
        r = m.compute_mock_two_dc_ratings(df, settings)
        assert r["model_variant"] == "dixon-coles-kn"
    kn = m.compute_dixon_coles_kn_ratings(df)
    assert np.isclose(m.compute_mock_two_dc_ratings(df)["gamma"], kn["gamma"])


def test_scaled_variant_is_plain_dc_on_scaled_xg(synthetic_match_history):
    df = _history(synthetic_match_history)
    r = m.compute_mock_two_dc_ratings(
        df, {"v2_dc_variant": "scaled_xg", "v2_dc_decay_weeks": 26})
    assert r["gamma"] == 0.0 and r["model_variant"] == "dixon-coles-scaled-xg"
    ref = m.compute_dixon_coles_ratings(m.scale_xg_to_goals(df, 26), decay_weeks=26)
    home, away = ref["teams"][0], ref["teams"][1]
    # priced through the K-N predictor (what every Mock Two call site uses)
    # it must equal plain Dixon-Coles on the same ratings
    a = m.predict_dixon_coles_kn(home, away, r)
    b = m.predict_dixon_coles(home, away, ref)
    for k in ("home_win", "draw", "away_win"):
        assert np.isclose(a[k], b[k])


def test_scaled_variant_expects_fewer_goals_when_xg_runs_hot(synthetic_match_history):
    df = _history(synthetic_match_history)
    df["xg_h"], df["xg_a"] = df["xg_h"] * 1.3, df["xg_a"] * 1.3
    raw = m.compute_dixon_coles_ratings(df, decay_weeks=26)
    scaled = m.compute_mock_two_dc_ratings(
        df, {"v2_dc_variant": "scaled_xg", "v2_dc_decay_weeks": 26})
    home, away = raw["teams"][0], raw["teams"][1]
    assert (m.predict_dixon_coles_kn(home, away, scaled)["over_25"]
            < m.predict_dixon_coles(home, away, raw)["over_25"])
