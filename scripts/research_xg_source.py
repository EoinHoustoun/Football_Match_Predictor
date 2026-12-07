"""Research: is the FotMob xG fallback on the same scale as Understat?

Since 3 Nov 2026 Understat has been down and every 2025-26 and 2026-27 match
carries FotMob (Opta) xG mapped with `Understat ~= 1.02 * FotMob + 0.10`, a fit
on 84 team-matches of 2024-25. This script checks that mapping on two full
seasons where both sources exist (2023-24 is out of sample for the fit):

  * level:  mean(mapped FotMob) vs mean(Understat), per season
  * shape:  slope, intercept, correlation, RMSE of a fresh fit
  * teams:  per-team bias (a team-specific bias would skew form features)
  * model:  xG per goal by season in the frame the live model trains on

Read-only for the app: FotMob numbers are stored compactly in
data/research/fotmob_xg_<season>.json, not in the live data/fotmob cache.

Run: .venv/bin/python scripts/research_xg_source.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import data as D  # noqa: E402

OUT_DIR = ROOT / "data" / "research"
SEASONS = ["2023-24", "2024-25"]


def fotmob_raw(season: str, fd_names: set[str]) -> pd.DataFrame:
    """Unmapped FotMob team xG for one finished season, cached compactly."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = OUT_DIR / f"fotmob_xg_{season}.json"
    if cache.exists():
        return pd.DataFrame(json.loads(cache.read_text()))
    start = int(season[:4])
    headers = {"User-Agent": D._FM_UA}
    lg = requests.get("https://www.fotmob.com/api/data/leagues",
                      params={"id": D._FM_LEAGUE_ID, "season": f"{start}/{start + 1}"},
                      headers=headers, timeout=20).json()
    matches = [m for m in lg["fixtures"]["allMatches"] if m["status"].get("finished")]
    rows, failed = [], 0
    for i, m in enumerate(matches):
        try:
            mid = int(m["id"])
            live = ROOT / "data" / "fotmob" / f"{mid}.json"
            if live.exists():
                detail = json.loads(live.read_text())
            else:
                detail = requests.get("https://www.fotmob.com/api/data/matchDetails",
                                      params={"matchId": mid}, headers=headers,
                                      timeout=20).json()
                time.sleep(0.25)
            xg = D._fm_match_xg(detail)
            if not xg:
                failed += 1
                continue
            rows.append({
                "HomeTeam": D._fm_to_fd_name(m["home"]["name"], fd_names),
                "AwayTeam": D._fm_to_fd_name(m["away"]["name"], fd_names),
                "Date": detail["general"]["matchTimeUTCDate"][:10],
                "fm_h": xg[0], "fm_a": xg[1],
            })
        except Exception as e:  # keep going; report the count
            failed += 1
            if failed <= 3:
                print(f"  match failed: {e}")
        if (i + 1) % 100 == 0:
            print(f"  {season}: {i + 1}/{len(matches)}", flush=True)
    print(f"  {season}: {len(rows)} matches with xG, {failed} without")
    if len(rows) >= 300:   # only cache a near-complete season
        cache.write_text(json.dumps(rows))
    return pd.DataFrame(rows)


def main() -> None:
    # Keep the live CSVs untouched: no delete-and-redownload for this read.
    D._LIVE_SEASONS = type(D._LIVE_SEASONS)()
    df = D.load_data()
    fd_names = set(df["HomeTeam"]) | set(df["AwayTeam"])

    us = D._fetch_understat_xg()
    us["Date"] = pd.to_datetime(us["Date"]).dt.tz_localize(None).dt.normalize()

    report: dict = {"run_at": datetime.now().isoformat(timespec="seconds"),
                    "live_mapping": {"slope": D._FM_TO_US_SLOPE, "intercept": D._FM_TO_US_ICPT},
                    "seasons": {}}
    pooled = []
    for season in SEASONS:
        fm = fotmob_raw(season, fd_names)
        if fm.empty:
            print(f"{season}: no FotMob data")
            continue
        fm["Date"] = pd.to_datetime(fm["Date"])
        # Understat stamps kickoff in its own timezone: allow a one-day slip.
        m = fm.merge(us, on=["HomeTeam", "AwayTeam"], suffixes=("", "_us"))
        m = m[(m["Date"] - m["Date_us"]).abs() <= pd.Timedelta(days=1)]
        long = pd.DataFrame({
            "team": pd.concat([m["HomeTeam"], m["AwayTeam"]]),
            "fm": pd.concat([m["fm_h"], m["fm_a"]]),
            "us": pd.concat([m["xg_h_us"], m["xg_a_us"]]),
        }).reset_index(drop=True)
        long["season"] = season
        long["mapped"] = D._FM_TO_US_SLOPE * long["fm"] + D._FM_TO_US_ICPT
        pooled.append(long)
        slope, icpt = np.polyfit(long["fm"], long["us"], 1)
        err = long["mapped"] - long["us"]
        team_bias = (long.assign(err=err).groupby("team")["err"]
                     .agg(["mean", "count"]).sort_values("mean"))
        rep = {
            "matches": int(len(m)), "team_matches": int(len(long)),
            "mean_understat": round(float(long["us"].mean()), 4),
            "mean_fotmob_raw": round(float(long["fm"].mean()), 4),
            "mean_fotmob_mapped": round(float(long["mapped"].mean()), 4),
            "level_bias": round(float(err.mean()), 4),
            "level_bias_pct": round(float(err.mean() / long["us"].mean() * 100), 2),
            "rmse_mapped": round(float(np.sqrt((err ** 2).mean())), 4),
            "corr": round(float(long["fm"].corr(long["us"])), 4),
            "fresh_fit": {"slope": round(float(slope), 4), "intercept": round(float(icpt), 4)},
            "team_bias_min": {team_bias.index[0]: round(float(team_bias["mean"].iloc[0]), 3)},
            "team_bias_max": {team_bias.index[-1]: round(float(team_bias["mean"].iloc[-1]), 3)},
            "team_bias_sd": round(float(team_bias["mean"].std()), 4),
            # what pure match-to-match noise would give for a 38-game team mean
            "team_bias_sd_if_noise": round(float(err.std() / np.sqrt(38)), 4),
        }
        report["seasons"][season] = rep
        print(f"\n{season}: {json.dumps(rep, indent=1)}")
        print(team_bias.round(3).to_string())

    if pooled:
        allp = pd.concat(pooled)
        slope, icpt = np.polyfit(allp["fm"], allp["us"], 1)
        report["pooled_fit"] = {"slope": round(float(slope), 4),
                                "intercept": round(float(icpt), 4),
                                "n": int(len(allp))}
        # is the relationship non-linear? bias by FotMob xG band
        allp["band"] = pd.cut(allp["fm"], [0, 0.5, 1, 1.5, 2, 2.5, 10])
        band = allp.assign(err=allp["mapped"] - allp["us"]).groupby(
            "band", observed=True)["err"].agg(["mean", "count"]).round(3)
        report["bias_by_band"] = {str(k): v for k, v in band.to_dict("index").items()}
        print("\npooled fit", report["pooled_fit"])
        print(band.to_string())

    # What the live model actually trains on: xG per goal, by season and source.
    g = df.groupby("Season").apply(lambda x: pd.Series({
        "matches": len(x),
        "goals_pg": (x["FTHG"].sum() + x["FTAG"].sum()) / len(x),
        "xg_pg": (x["xg_h"].sum() + x["xg_a"].sum()) / len(x),
        "fotmob_share": (x["xg_src"] == "fotmob").mean() if "xg_src" in x else np.nan,
    }))
    g["xg_per_goal"] = g["xg_pg"] / g["goals_pg"]
    print("\nlive frame, by season\n", g.round(3).to_string())
    report["live_frame"] = {str(k): {a: round(float(b), 4) for a, b in v.items()}
                            for k, v in g.to_dict("index").items()}

    out = ROOT / "data" / "diagnostics" / f"xg_source_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
