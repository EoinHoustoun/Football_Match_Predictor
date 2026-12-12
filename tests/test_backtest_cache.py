"""Saved backtests are reused only when nothing behind them has changed."""
import numpy as np
import pandas as pd
import pytest

import backtest_cache as B


@pytest.fixture
def frames():
    df = pd.DataFrame({"Date": pd.date_range("2026-01-01", periods=5), "FTHG": [1, 2, 0, 1, 3],
                       "xg_h": [1.1, 2.0, .4, np.nan, 2.2], "HomeTeam": list("ABCDE")})
    return df, df.assign(form=[.1, .2, .3, .4, .5])


class Counter:
    def __init__(self):
        self.n = 0

    def __call__(self, df, ft, test_weeks):
        self.n += 1
        return pd.DataFrame({"p": [1 / 3, .1 + .2], "w": test_weeks, "run": self.n})


def test_second_call_is_read_from_disk_and_identical(frames, tmp_path):
    c = Counter()
    a = B.load_or_run(c, *frames, 40, tmp_path)
    b = B.load_or_run(c, *(f.copy() for f in frames), 40, tmp_path)
    assert c.n == 1
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_any_changed_input_recomputes(frames, tmp_path, monkeypatch):
    df, ft = frames
    base = B.cache_key(df, ft, 40)
    late = df.copy()
    late.loc[4, "xg_h"] = 2.2000001                 # same rows, one corrected value
    assert B.cache_key(late, ft, 40) != base
    assert B.cache_key(df, ft.assign(form=[.1, .2, .3, .4, .6]), 40) != base
    assert B.cache_key(df.assign(FTHG=df["FTHG"].astype(float)), ft, 40) != base
    assert B.cache_key(df.rename(columns={"xg_h": "xg"}), ft, 40) != base
    assert B.cache_key(df, ft, 10) != base
    monkeypatch.setattr(B, "_CODE", B._CODE + b"#")
    assert B.cache_key(df, ft, 40) != base
    monkeypatch.undo()
    monkeypatch.setattr(B, "_versions", lambda: "other")
    assert B.cache_key(df, ft, 40) != base


def test_damaged_file_is_recomputed(frames, tmp_path):
    c = Counter()
    B.load_or_run(c, *frames, 40, tmp_path)
    next(tmp_path.glob("*.pkl")).write_bytes(b"half a fi")
    B.load_or_run(c, *frames, 40, tmp_path)
    assert c.n == 2


def test_empty_result_is_never_saved(frames, tmp_path):
    B.load_or_run(lambda *a, **k: pd.DataFrame(), *frames, 40, tmp_path)
    assert not list(tmp_path.iterdir())
