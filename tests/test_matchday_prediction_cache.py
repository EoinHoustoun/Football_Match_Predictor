"""Last Matchday's cached predictions must refresh when anything behind them does."""
import ast
import json
from pathlib import Path

import pandas as pd

SRC = (Path(__file__).resolve().parents[1] / "app.py").read_text()


def _stamp_fn():
    """Lift the one function out of app.py, which cannot be imported in a test."""
    node = next(n for n in ast.parse(SRC).body
                if isinstance(n, ast.FunctionDef) and n.name == "_prediction_stamp")
    ns = {"pd": pd, "json": json}
    exec(compile(ast.Module([node], []), "app.py", "exec"), ns)
    return ns["_prediction_stamp"]


def _inputs():
    df = pd.DataFrame({"HomeTeam": ["A"], "FTHG": [1], "xg_h": [1.2]})
    xgb, dxgb = object(), object()
    return df, ({"attacks": {"A": .1}}, {"attacks": {"A": .2}}, xgb, [], dxgb, []), {"A": 1500.0}


def test_stamp_is_stable_and_moves_with_every_input():
    f = _stamp_fn()
    df, m, elo = _inputs()
    base = f(df, m, elo)
    assert f(df.copy(), m, dict(elo)) == base
    assert f(df.assign(FTHG=2), m, elo) != base          # same row count, new score
    assert f(df.assign(xg_h=0.4), m, elo) != base
    assert f(df, m, {"A": 1501.0}) != base
    assert f(df, ({"attacks": {"A": .3}},) + m[1:], elo) != base
    assert f(df, m[:1] + ({"attacks": {"A": .3}},) + m[2:], elo) != base
    assert f(df, m[:2] + (object(),) + m[3:], elo) != base
    assert f(df, m[:4] + (object(),) + m[5:], elo) != base


def test_the_stamp_is_part_of_the_cache_key():
    node = next(n for n in ast.parse(SRC).body if isinstance(n, ast.FunctionDef)
                and n.name == "cached_matchday_predictions")
    hashed = [a.arg for a in node.args.args if not a.arg.startswith("_")]
    assert hashed == ["pairs", "stamp"]
