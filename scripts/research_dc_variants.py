"""Research: what should Dixon-Coles be fitted on, and how fast should it forget?

The live Dixon-Coles fits its Poisson rates on xG with a 14-week decay. Two
things look questionable (22 Nov 2026):

  * xG runs above real goals (1.09 to 1.17 xG per goal since 2024-25), so the
    model may expect too many goals: too few draws, too few unders.
  * a 14-week time constant is far shorter than the literature's (roughly a
    year or more), so ratings may chase noise.

Variants, each refitted walk-forward (every second gameweek block to keep this
a light screening run; the winners should be re-run weekly before any use):

  target   xg        live behaviour
           scaled    xG rescaled so decay-weighted xG equals goals in training
           goals     real goals
           blend     half scaled xG, half real goals
  decay    14 (live), 26, 52, 80 weeks

Scored on every match against the margin-free CLOSING market: three-way log loss,
draw level, over 2.5 level and log loss, and the full live ensemble's draw
with the variant swapped in for the Dixon-Coles layer (other layers are read
from the weekly walk-forward file, data/diagnostics/wf_layers.pkl).

Research only: nothing here touches models.py, the portfolios or settings.

Usage:
  .venv/bin/python scripts/research_dc_variants.py build
  .venv/bin/python scripts/research_dc_variants.py run
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import models as m  # noqa: E402
import research_walk_forward as wf  # noqa: E402

# Written by this script on this machine, never downloaded: safe to unpickle.
OUT = wf.DIAG / "dc_variant_layers.pkl"
VARIANTS = [("xg", 14), ("scaled", 14), ("goals", 14), ("blend", 14),
            ("scaled", 26), ("scaled", 52), ("scaled", 80),
            ("xg", 52), ("goals", 52), ("blend", 52)]
REFIT_EVERY = 2   # blocks


def with_target(train: pd.DataFrame, target: str, decay_weeks: float) -> pd.DataFrame:
    """The training frame with xg_h / xg_a replaced by the variant's target."""
    if target == "xg":
        return train
    t = train.copy()
    goals_h, goals_a = t["FTHG"].astype(float), t["FTAG"].astype(float)
    if target == "goals":
        t["xg_h"], t["xg_a"] = goals_h, goals_a
        return t
    w = np.exp(-(t["Date"].max() - t["Date"]).dt.days / (decay_weeks * 7))
    k = float((w * (goals_h + goals_a)).sum() / (w * (t["xg_h"] + t["xg_a"])).sum())
    t["xg_h"], t["xg_a"] = t["xg_h"] * k, t["xg_a"] * k
    if target == "blend":
        t["xg_h"] = 0.5 * t["xg_h"] + 0.5 * goals_h
        t["xg_a"] = 0.5 * t["xg_a"] + 0.5 * goals_a
    return t


def build() -> None:
    df, _ = wf.load()
    test = df[df["Season"].astype(str) >= wf.FIRST_TEST_SEASON]
    blocks = wf.gameweek_blocks(list(test["Date"].unique()))
    done: dict = pickle.loads(OUT.read_bytes()) if OUT.exists() else {}
    print(f"{len(blocks)} blocks, {len(VARIANTS)} variants, {len(done)} blocks done", flush=True)
    t0, ratings = time.time(), {}
    for i, block in enumerate(blocks):
        key = block[0]
        if key in done:
            ratings = {}          # force a refit after resuming
            continue
        block_df = df[df["Date"].isin(block)]
        names = sorted(set(block_df["HomeTeam"]) | set(block_df["AwayTeam"]))
        if i % REFIT_EVERY == 0 or not ratings:
            train = df[df["Date"] < key]
            ratings = {v: m.compute_dixon_coles_ratings(with_target(train, v[0], v[1]),
                                                        decay_weeks=v[1])
                       for v in VARIANTS}
        rows = []
        for _, r in block_df.iterrows():
            h, a = r["HomeTeam"], r["AwayTeam"]
            row = {"Date": r["Date"], "Home": h, "Away": a}
            for v in VARIANTS:
                p = m.predict_dixon_coles(h, a, m.seed_promoted_teams(ratings[v], names))
                tag = f"{v[0]}{v[1]}"
                row.update({f"{tag}_h": p["home_win"], f"{tag}_d": p["draw"],
                            f"{tag}_a": p["away_win"], f"{tag}_o25": p.get("over_25", np.nan)})
            rows.append(row)
        done[key] = rows
        if (i + 1) % 10 == 0 or i == len(blocks) - 1:
            OUT.write_bytes(pickle.dumps(done))
            print(f"  block {i + 1}/{len(blocks)} {key.date()} ({time.time() - t0:.0f}s)",
                  flush=True)
    OUT.write_bytes(pickle.dumps(done))
    print(f"Written {OUT}")


def run() -> None:
    df, _ = wf.load()
    base = pd.DataFrame([r for rows in pickle.loads(wf.LAYERS.read_bytes()).values()
                         for r in rows])
    var = pd.DataFrame([r for rows in pickle.loads(OUT.read_bytes()).values() for r in rows])
    lay = base.merge(var, on=["Date", "Home", "Away"]).merge(
        wf.market_probs(df), on=["Date", "Home", "Away"], how="left")
    lay["Season"] = lay["Season"].astype(str)
    mask = ((lay["Season"] >= wf.HEADLINE_FROM) & lay["mk_d"].notna()).to_numpy()
    y = np.column_stack([(lay["FTR"] == k).astype(float) for k in "HDA"])
    yd, yo = y[:, 1], (lay["goals"] > 2).to_numpy(float)
    mk_o = lay["mk_o25"].to_numpy(float)     # closing total price, margin-free
    has_ou = np.isfinite(mk_o) & mask

    def bll(p, t):
        p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
        return -(t * np.log(p) + (1 - t) * np.log(1 - p))

    def ensemble_draw(tag):
        """Live ensemble draw with this variant as the Dixon-Coles layer."""
        dc = lay[[f"{tag}_h", f"{tag}_d", f"{tag}_a"]].to_numpy(float)
        xg = lay[["xgb_h", "xgb_d", "xgb_a"]].to_numpy(float)
        db = 0.85 * dc + 0.15 * xg
        db = db / db.sum(1, keepdims=True)
        spec = 0.5 * lay["ddc3"].to_numpy(float) + 0.5 * lay["dxgb"].to_numpy(float)
        return 0.65 * db[:, 1] + 0.35 * spec

    mk3 = wf._scores(lay[["mk_h", "mk_d", "mk_a"]].to_numpy(float), y)["logloss"]
    live_tag = "xg14"
    live3 = wf._scores(lay[[f"{live_tag}_h", f"{live_tag}_d", f"{live_tag}_a"]].to_numpy(float),
                       y)["logloss"]
    live_ens = bll(ensemble_draw(live_tag), yd)
    seasons = sorted(lay.loc[mask, "Season"].unique())
    report = {"run_at": datetime.now().isoformat(timespec="seconds"),
              "n": int(mask.sum()), "n_over_under": int(has_ou.sum()),
              "actual_draw_rate": round(float(yd[mask].mean()), 4),
              "actual_over25": round(float(yo[has_ou].mean()), 4),
              "market_draw": round(float(lay["mk_d"][mask].mean()), 4),
              "market_over25": round(float(mk_o[has_ou].mean()), 4),
              "market_logloss_3way": round(float(mk3[mask].mean()), 4),
              "market_logloss_over25": round(float(bll(mk_o, yo)[has_ou].mean()), 4),
              "refit_every_blocks": REFIT_EVERY, "variants": {}}
    rows = []
    for target, decay in VARIANTS:
        tag = f"{target}{decay}"
        s3 = wf._scores(lay[[f"{tag}_h", f"{tag}_d", f"{tag}_a"]].to_numpy(float), y)["logloss"]
        ens = bll(ensemble_draw(tag), yd)
        o25 = lay[f"{tag}_o25"].to_numpy(float)
        per_season = {s: round(float((s3 - live3)[mask & (lay["Season"] == s).to_numpy()].mean()), 5)
                      for s in seasons}
        rep = {
            "logloss_3way": round(float(s3[mask].mean()), 4),
            "vs_live_dc_3way": wf._boot_diff(s3[mask], live3[mask]),
            "vs_market_3way": wf._boot_diff(s3[mask], mk3[mask]),
            "vs_live_dc_3way_by_season": per_season,
            "worst_season_vs_live": max(per_season.values()),
            "mean_draw": round(float(lay[f"{tag}_d"][mask].mean()), 4),
            "mean_over25": round(float(o25[has_ou].mean()), 4),
            "logloss_over25": round(float(bll(o25, yo)[has_ou].mean()), 4),
            "over25_vs_market": wf._boot_diff(bll(o25, yo)[has_ou], bll(mk_o, yo)[has_ou]),
            "ensemble_draw_mean": round(float(ensemble_draw(tag)[mask].mean()), 4),
            "ensemble_draw_logloss": round(float(ens[mask].mean()), 4),
            "ensemble_draw_vs_live": wf._boot_diff(ens[mask], live_ens[mask]),
        }
        report["variants"][tag] = rep
        rows.append({"variant": tag, "ll3": rep["logloss_3way"],
                     "vs_live": rep["vs_live_dc_3way"]["diff"],
                     "lo": rep["vs_live_dc_3way"]["lo"], "hi": rep["vs_live_dc_3way"]["hi"],
                     "worst_season": rep["worst_season_vs_live"],
                     "vs_mkt": rep["vs_market_3way"]["diff"],
                     "draw": rep["mean_draw"], "o25": rep["mean_over25"],
                     "ll_o25": rep["logloss_over25"],
                     "ens_draw_ll": rep["ensemble_draw_logloss"],
                     "ens_vs_live": rep["ensemble_draw_vs_live"]["diff"]})
    print(json.dumps({k: v for k, v in report.items() if k != "variants"}, indent=1))
    print(pd.DataFrame(rows).to_string(index=False))
    out = wf.DIAG / f"dc_variants_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=1, default=str))
    print(f"saved {out}")


if __name__ == "__main__":
    {"build": build, "run": run}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
