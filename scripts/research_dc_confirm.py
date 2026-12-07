"""Research: confirm the Dixon-Coles memory and xG-scale finding, weekly.

The screening run (research_dc_variants.py, refit every second gameweek) found
that rescaling xG to real goals and lengthening the decay from 14 to 26 weeks
improved three-way log loss with an interval clear of zero and no losing
season, and fixed the over-2.5 bias. This is the stricter second pass:

  * refit before EVERY gameweek, as live does
  * a finer decay grid around the winner: 20, 26, 32, 40 weeks (scaled xG)
  * the draw-weighted Dixon-Coles layer refitted the same way (26 and 40)
  * the full live ensemble rebuilt with the candidate layers
  * flat-stake returns of the live draw and under 2.5 rules at early best
    prices, candidate against live, on the same matches

Research only: nothing here touches models.py, the portfolios or settings.

Usage:
  .venv/bin/python scripts/research_dc_confirm.py build
  .venv/bin/python scripts/research_dc_confirm.py run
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
from research_dc_variants import with_target  # noqa: E402

# Written by this script on this machine, never downloaded: safe to unpickle.
OUT = wf.DIAG / "dc_confirm_layers.pkl"
DECAYS = [20, 26, 32, 40]
DRAW_DECAYS = [26, 40]


def build() -> None:
    df, _ = wf.load()
    test = df[df["Season"].astype(str) >= wf.FIRST_TEST_SEASON]
    blocks = wf.gameweek_blocks(list(test["Date"].unique()))
    done: dict = pickle.loads(OUT.read_bytes()) if OUT.exists() else {}
    print(f"{len(blocks)} blocks, {len(done)} done", flush=True)
    t0 = time.time()
    for i, block in enumerate(blocks):
        key = block[0]
        if key in done:
            continue
        train = df[df["Date"] < key]
        block_df = df[df["Date"].isin(block)]
        names = sorted(set(block_df["HomeTeam"]) | set(block_df["AwayTeam"]))
        dc = {d: m.seed_promoted_teams(
            m.compute_dixon_coles_ratings(with_target(train, "scaled", d), decay_weeks=d), names)
            for d in DECAYS}
        ddc = {d: m.seed_promoted_teams(
            m.compute_draw_dc_ratings(with_target(train, "scaled", d), decay_weeks=d), names)
            for d in DRAW_DECAYS}
        rows = []
        for _, r in block_df.iterrows():
            h, a = r["HomeTeam"], r["AwayTeam"]
            row = {"Date": r["Date"], "Home": h, "Away": a}
            for d in DECAYS:
                p = m.predict_dixon_coles(h, a, dc[d])
                row.update({f"s{d}_h": p["home_win"], f"s{d}_d": p["draw"],
                            f"s{d}_a": p["away_win"], f"s{d}_o25": p.get("over_25", np.nan)})
            for d in DRAW_DECAYS:
                row[f"ddc_s{d}"] = m.predict_dixon_coles(h, a, ddc[d])["draw"]
            rows.append(row)
        done[key] = rows
        if (i + 1) % 10 == 0 or i == len(blocks) - 1:
            OUT.write_bytes(pickle.dumps(done))
            print(f"  block {i + 1}/{len(blocks)} {key.date()} ({time.time() - t0:.0f}s)",
                  flush=True)
    OUT.write_bytes(pickle.dumps(done))
    print(f"Written {OUT}")


def _roi(win: np.ndarray, odds: np.ndarray, sel: np.ndarray, seed: int = 11) -> dict:
    """Flat 1-unit return on the selected bets, with a bootstrap 95% interval."""
    if sel.sum() == 0:
        return {"bets": 0}
    pnl = np.where(win[sel] > 0, odds[sel] - 1, -1.0)
    rng = np.random.default_rng(seed)
    bs = pnl[rng.integers(0, len(pnl), (4000, len(pnl)))].mean(1)
    return {"bets": int(sel.sum()), "hit": round(float(win[sel].mean()), 3),
            "roi": round(float(pnl.mean()), 4),
            "lo": round(float(np.percentile(bs, 2.5)), 4),
            "hi": round(float(np.percentile(bs, 97.5)), 4)}


def run() -> None:
    base = pd.DataFrame([r for rows in pickle.loads(wf.LAYERS.read_bytes()).values()
                         for r in rows])
    var = pd.DataFrame([r for rows in pickle.loads(OUT.read_bytes()).values() for r in rows])
    early = wf.market_probs(kind="early").rename(columns={
        "mk_h": "e_h", "mk_d": "e_d", "mk_a": "e_a", "mk_u25": "e_u25", "mk_o25": "e_o25"})
    raw = wf.raw_odds()[["Date", "Home", "Away", "MaxD", "Max<2.5"]]
    lay = (base.merge(var, on=["Date", "Home", "Away"])
               .merge(wf.market_probs(), on=["Date", "Home", "Away"], how="left")
               .merge(early[["Date", "Home", "Away", "e_d", "e_u25"]],
                      on=["Date", "Home", "Away"], how="left")
               .merge(raw, on=["Date", "Home", "Away"], how="left"))
    lay["Season"] = lay["Season"].astype(str)
    mask = ((lay["Season"] >= wf.HEADLINE_FROM) & lay["mk_d"].notna()).to_numpy()
    seasons = sorted(lay.loc[mask, "Season"].unique())
    y = np.column_stack([(lay["FTR"] == k).astype(float) for k in "HDA"])
    yd, yu = y[:, 1], (lay["goals"] <= 2).to_numpy(float)
    mk_d, mk_u = lay["mk_d"].to_numpy(float), lay["mk_u25"].to_numpy(float)
    e_d, e_u = lay["e_d"].to_numpy(float), lay["e_u25"].to_numpy(float)
    max_d = pd.to_numeric(lay["MaxD"], errors="coerce").to_numpy(float)
    max_u = pd.to_numeric(lay["Max<2.5"], errors="coerce").to_numpy(float)

    def bll(p, t):
        p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
        return -(t * np.log(p) + (1 - t) * np.log(1 - p))

    def ensemble(dc_cols, ddc_col):
        """Live recipe with the given Dixon-Coles and draw-DC layers."""
        dc = lay[dc_cols].to_numpy(float)
        db = 0.85 * dc + 0.15 * lay[["xgb_h", "xgb_d", "xgb_a"]].to_numpy(float)
        db = db / db.sum(1, keepdims=True)
        spec = 0.5 * lay[ddc_col].to_numpy(float) + 0.5 * lay["dxgb"].to_numpy(float)
        d = 0.65 * db[:, 1] + 0.35 * spec
        scale = np.maximum(1 - d, 0.01) / (db[:, 0] + db[:, 2])
        return np.column_stack([db[:, 0] * scale, d, db[:, 2] * scale])

    cands = {"live (xG, 14 weeks)": (["dc_h", "dc_d", "dc_a"], "ddc3", "p_over25")}
    for d in DECAYS:
        cols = [f"s{d}_h", f"s{d}_d", f"s{d}_a"]
        cands[f"scaled {d}w, draw layer live"] = (cols, "ddc3", f"s{d}_o25")
        for dd in DRAW_DECAYS:
            if dd == d:
                cands[f"scaled {d}w, draw layer {dd}w"] = (cols, f"ddc_s{dd}", f"s{d}_o25")

    live3 = wf._scores(ensemble(*cands["live (xG, 14 weeks)"][:2]), y)["logloss"]
    live_dc3 = wf._scores(lay[["dc_h", "dc_d", "dc_a"]].to_numpy(float), y)["logloss"]
    live_d = ensemble(*cands["live (xG, 14 weeks)"][:2])[:, 1]
    mk3 = wf._scores(lay[["mk_h", "mk_d", "mk_a"]].to_numpy(float), y)["logloss"]
    report = {"run_at": datetime.now().isoformat(timespec="seconds"), "n": int(mask.sum()),
              "actual": {"draw": round(float(yd[mask].mean()), 4),
                         "under25": round(float(yu[mask].mean()), 4)},
              "market_close": {"draw": round(float(mk_d[mask].mean()), 4),
                               "under25": round(float(mk_u[mask].mean()), 4),
                               "ll3": round(float(mk3[mask].mean()), 4),
                               "ll_under": round(float(bll(mk_u, yu)[mask].mean()), 4)},
              "candidates": {}}
    rows = []
    for name, (dc_cols, ddc_col, o25_col) in cands.items():
        p3 = ensemble(dc_cols, ddc_col)
        dc3 = wf._scores(lay[dc_cols].to_numpy(float), y)["logloss"]
        e3 = wf._scores(p3, y)["logloss"]
        pd_, pu = p3[:, 1], 1 - lay[o25_col].to_numpy(float)
        by_season = {s: round(float((e3 - live3)[mask & (lay["Season"] == s).to_numpy()].mean()), 5)
                     for s in seasons}
        zone = mask & (pd_ >= 0.30)
        # live rules at early best prices, flat stakes (raw probability as calibrated)
        draw_sel = mask & (pd_ >= 0.30) & (pd_ / e_d - 1 >= 0.23) & np.isfinite(max_d)
        und_sel = mask & (pu >= 0.50) & (pu / e_u - 1 >= 0.05) & np.isfinite(max_u)
        rep = {
            "dc_ll3": round(float(dc3[mask].mean()), 4),
            "dc_vs_live_dc": wf._boot_diff(dc3[mask], live_dc3[mask]),
            "ens_ll3": round(float(e3[mask].mean()), 4),
            "ens_vs_live": wf._boot_diff(e3[mask], live3[mask]),
            "ens_vs_live_by_season": by_season,
            "ens_vs_market": wf._boot_diff(e3[mask], mk3[mask]),
            "draw_mean": round(float(pd_[mask].mean()), 4),
            "draw_ll": round(float(bll(pd_, yd)[mask].mean()), 4),
            "draw_ll_vs_live": wf._boot_diff(bll(pd_, yd)[mask], bll(live_d, yd)[mask]),
            "draw_adds_info_close": wf._adds_info(pd_[mask], mk_d[mask], yd[mask]),
            "draw_adds_info_early": wf._adds_info(pd_[mask], e_d[mask], yd[mask]),
            "bet_zone": {"n": int(zone.sum()), "model": round(float(pd_[zone].mean()), 3),
                         "market": round(float(mk_d[zone].mean()), 3),
                         "actual": round(float(yd[zone].mean()), 3)},
            "under_mean": round(float(pu[mask].mean()), 4),
            "under_ll": round(float(bll(pu, yu)[mask].mean()), 4),
            "under_vs_market": wf._boot_diff(bll(pu, yu)[mask], bll(mk_u, yu)[mask]),
            "under_adds_info_close": wf._adds_info(pu[mask], mk_u[mask], yu[mask]),
            "under_adds_info_early": wf._adds_info(pu[mask], e_u[mask], yu[mask]),
            "draw_rule_flat": _roi(yd, max_d, draw_sel),
            "draw_rule_by_season": {s: _roi(yd, max_d, draw_sel & (lay["Season"] == s).to_numpy())
                                    for s in seasons},
            "under_rule_flat": _roi(yu, max_u, und_sel),
            "under_rule_by_season": {s: _roi(yu, max_u, und_sel & (lay["Season"] == s).to_numpy())
                                     for s in seasons},
        }
        report["candidates"][name] = rep
        rows.append({"candidate": name, "dc_ll3": rep["dc_ll3"], "ens_ll3": rep["ens_ll3"],
                     "ens_vs_live": rep["ens_vs_live"]["diff"],
                     "lo": rep["ens_vs_live"]["lo"], "hi": rep["ens_vs_live"]["hi"],
                     "worst": max(by_season.values()), "draw_ll": rep["draw_ll"],
                     "d_info": rep["draw_adds_info_close"]["coef_model"],
                     "d_p": rep["draw_adds_info_close"]["p_model"],
                     "und_mean": rep["under_mean"], "und_ll": rep["under_ll"],
                     "u_info": rep["under_adds_info_close"]["coef_model"],
                     "u_p": rep["under_adds_info_close"]["p_model"]})
    pd.set_option("display.width", 250)
    print(json.dumps({k: v for k, v in report.items() if k != "candidates"}))
    print(pd.DataFrame(rows).to_string(index=False))
    for name, rep in report["candidates"].items():
        print(f"\n{name}\n  by season vs live: {rep['ens_vs_live_by_season']}"
              f"\n  bet zone: {rep['bet_zone']}  early info: {rep['draw_adds_info_early']}"
              f"\n  draw rule: {rep['draw_rule_flat']}  "
              f"{ {s: (v.get('bets'), v.get('roi')) for s, v in rep['draw_rule_by_season'].items()} }"
              f"\n  under rule: {rep['under_rule_flat']}  "
              f"{ {s: (v.get('bets'), v.get('roi')) for s, v in rep['under_rule_by_season'].items()} }"
              f"\n  under early info: {rep['under_adds_info_early']}")
    out = wf.DIAG / f"dc_confirm_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=1, default=str))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    {"build": build, "run": run}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
