"""Build the Model Check page's data: the draw model refitted before every gameweek.

Run after `research_walk_forward.py build`. The page used to read a pack whose model
was fitted once per season, which overstated how keen live is on the draw.

    .venv/bin/python scripts/build_model_check.py
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import model_check as mc  # noqa: E402
import research_walk_forward as W  # noqa: E402


def build() -> pd.DataFrame:
    # written by research_walk_forward.py on this machine, never downloaded
    done = pickle.loads(W.LAYERS.read_bytes())
    lay = pd.DataFrame([r for rows in done.values() for r in rows])
    lay["Season"] = lay["Season"].astype(str)
    lay = lay[lay["Season"] >= W.HEADLINE_FROM]          # 2022-23 is warm-up
    raw = W.raw_odds()
    close = raw.get("PSCD", pd.Series(float("nan"), index=raw.index))
    if "BFECD" in raw.columns:                           # no Pinnacle in 2026-27
        close = close.fillna(raw["BFECD"])
    price = raw[["Date", "Home", "Away"]].assign(psd=close)
    key = ["Date", "Home", "Away"]
    f = lay.merge(price, on=key, how="left", validate="one_to_one").merge(
        W.market_probs(kind="close")[key + ["mk_d"]], on=key, how="left", validate="one_to_one")
    f["drew"] = (f["FTR"] == "D").astype(float)
    f = f.rename(columns={"fin_h": "p_h", "fin_d": "p_d", "fin_a": "p_a", "mk_d": "mkt_d"})
    return f[key + ["Season", "p_h", "p_d", "p_a", "drew", "psd", "mkt_d"]].sort_values("Date").reset_index(drop=True)


if __name__ == "__main__":
    frame = build()
    frame.to_csv(mc.WEEKLY_PATH, index=False)
    print(f"{len(frame)} matches, {frame['psd'].notna().sum()} with a closing price -> {mc.WEEKLY_PATH}")
