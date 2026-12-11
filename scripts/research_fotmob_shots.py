"""Pre-match team shot-quality features from the cached FotMob match files.

Research only (red/blue challenger `fotmob_shot_quality`). Every feature for a
match on date D is built from each team's PREVIOUS Premier League matches in
the cache, strictly before D. Exponentially weighted over matches (half-life
HALF_LIFE matches); a team needs MIN_PREV earlier matches or the match gets no
features (NaN).

Per finished match and side, from content.shotmap.shots (own goals dropped,
penalties dropped) and content.stats (big_chance only):
  op_xg   open-play xG  (RegularPlay, FastBreak, IndividualPlay)
  sp_xg   set-piece xG  (FromCorner, SetPiece, ThrowInSetPiece, FreeKick)
  npxg    op_xg + sp_xg
  shots   non-penalty shots
  bc      big chances

Never read: content.lineup.*.unavailable, any expectedReturn field (fetched
long after kickoff, possibly rewritten). The JSON files are parsed with json
only; nothing in them is executed.

Usage:
  .venv/bin/python scripts/research_fotmob_shots.py         # build + coverage
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FOTMOB_DIR = ROOT / "data" / "fotmob"
DIAG = ROOT / "data" / "diagnostics"
OUT = DIAG / "fotmob_shot_features.pkl"
LAYERS = DIAG / "wf_layers.pkl"

HALF_LIFE = 5.0          # matches
MIN_PREV = 3             # earlier matches each team needs
OPEN_PLAY = {"RegularPlay", "FastBreak", "IndividualPlay"}
SET_PIECE = {"FromCorner", "SetPiece", "ThrowInSetPiece", "FreeKick"}
SIDE_COLS = ["op_xg", "sp_xg", "npxg", "shots", "bc"]
# the pre-registered stack inputs (match level)
STACK_FEATURES = ["tot_op_xg", "op_gap", "xgps_asym", "tot_bc", "sp_share"]


# ── parsing ──────────────────────────────────────────────────────────────────
def _stat(detail: dict, key: str):
    try:
        groups = detail["content"]["stats"]["Periods"]["All"]["stats"]
    except (KeyError, TypeError):
        return None
    for g in groups or []:
        for s in g.get("stats") or []:
            if s.get("key") == key and s.get("stats") and None not in s["stats"]:
                return s["stats"]
    return None


def parse_match(detail: dict, to_fd=lambda n: n) -> dict | None:
    """One finished match -> {Date, Home, Away, h_*, a_*} or None."""
    try:
        gen = detail["general"]
        date = pd.Timestamp(gen["matchTimeUTCDate"][:10])
        hid, aid = gen["homeTeam"]["id"], gen["awayTeam"]["id"]
        home, away = gen["homeTeam"]["name"], gen["awayTeam"]["name"]
        shots = detail["content"]["shotmap"]["shots"]
    except (KeyError, TypeError):
        return None
    if not shots:
        return None
    side = {hid: dict.fromkeys(SIDE_COLS, 0.0), aid: dict.fromkeys(SIDE_COLS, 0.0)}
    for s in shots:
        t = s.get("teamId")
        if t not in side or s.get("isOwnGoal") or s.get("situation") == "Penalty":
            continue
        xg = float(s.get("expectedGoals") or 0.0)
        sit = s.get("situation")
        if sit in OPEN_PLAY:
            side[t]["op_xg"] += xg
        elif sit in SET_PIECE:
            side[t]["sp_xg"] += xg
        else:
            continue                                  # unknown situation: skip
        side[t]["npxg"] += xg
        side[t]["shots"] += 1
    bc = _stat(detail, "big_chance")
    side[hid]["bc"] = float(bc[0]) if bc else np.nan
    side[aid]["bc"] = float(bc[1]) if bc else np.nan
    row = {"Date": date, "Home": to_fd(home), "Away": to_fd(away)}
    for pre, tid in (("h_", hid), ("a_", aid)):
        row.update({pre + k: v for k, v in side[tid].items()})
    return row


def load_matches(fd_names: set[str] | None = None) -> pd.DataFrame:
    import data as D
    to_fd = (lambda n: D._fm_to_fd_name(n, fd_names)) if fd_names else (lambda n: n)
    rows = []
    for path in sorted(FOTMOB_DIR.glob("*.json")):
        try:
            detail = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        r = parse_match(detail, to_fd)
        if r:
            rows.append(r)
    m = pd.DataFrame(rows)
    return m.drop_duplicates(["Date", "Home", "Away"]).sort_values("Date").reset_index(drop=True)


# ── features ─────────────────────────────────────────────────────────────────
def team_long(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match: what it made (for) and conceded (ag)."""
    parts = []
    for me, op in (("h_", "a_"), ("a_", "h_")):
        t = pd.DataFrame({"Date": matches["Date"],
                          "Team": matches["Home" if me == "h_" else "Away"]})
        for k in SIDE_COLS:
            t[k + "_for"] = matches[me + k].to_numpy(float)
            t[k + "_ag"] = matches[op + k].to_numpy(float)
        parts.append(t)
    return pd.concat(parts, ignore_index=True).sort_values(["Team", "Date"])


def team_state(hist: pd.DataFrame) -> dict:
    """EW summary of a team's earlier matches (hist sorted by date, oldest first)."""
    n = len(hist)
    if n < MIN_PREV:
        return {"n_prev": n}
    w = 0.5 ** (np.arange(n)[::-1] / HALF_LIFE)       # newest match weight 1

    def ew(c):
        v = hist[c].to_numpy(float)
        ok = np.isfinite(v)
        return float((w[ok] * v[ok]).sum() / w[ok].sum()) if ok.any() else np.nan

    e = {c: ew(c) for c in hist.columns if c.endswith(("_for", "_ag"))}
    return {
        "n_prev": n,
        "op_for": e["op_xg_for"], "op_ag": e["op_xg_ag"],
        "sp_share": e["sp_xg_for"] / e["npxg_for"] if e["npxg_for"] > 0 else np.nan,
        "xgps_for": e["npxg_for"] / e["shots_for"] if e["shots_for"] > 0 else np.nan,
        "xgps_ag": e["npxg_ag"] / e["shots_ag"] if e["shots_ag"] > 0 else np.nan,
        "bc_for": e["bc_for"], "bc_ag": e["bc_ag"],
        "shots_for": e["shots_for"], "shots_ag": e["shots_ag"],
    }


def build_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Pre-match features for every match in `matches`, each from the teams'
    matches STRICTLY before its date (same-day matches excluded)."""
    long = team_long(matches)
    by_team = {t: g.reset_index(drop=True) for t, g in long.groupby("Team")}
    rows = []
    for _, r in matches.iterrows():
        out = {"Date": r["Date"], "Home": r["Home"], "Away": r["Away"]}
        for pre, team in (("h_", r["Home"]), ("a_", r["Away"])):
            g = by_team[team]
            st = team_state(g[g["Date"] < r["Date"]])
            out.update({pre + k: v for k, v in st.items()})
        rows.append(out)
    f = pd.DataFrame(rows)
    for c in ["op_for", "op_ag", "sp_share", "xgps_for", "xgps_ag", "bc_for", "bc_ag",
              "shots_for", "shots_ag"]:
        for p in ("h_", "a_"):
            if p + c not in f:
                f[p + c] = np.nan
    # match-level combined terms
    f["tot_op_xg"] = 0.5 * (f["h_op_for"] + f["a_op_ag"]) + 0.5 * (f["a_op_for"] + f["h_op_ag"])
    f["op_gap"] = ((f["h_op_for"] - f["h_op_ag"]) - (f["a_op_for"] - f["a_op_ag"])).abs()
    f["xgps_asym"] = ((f["h_xgps_for"] - f["h_xgps_ag"])
                      - (f["a_xgps_for"] - f["a_xgps_ag"])).abs()
    f["tot_bc"] = 0.5 * (f["h_bc_for"] + f["a_bc_ag"]) + 0.5 * (f["a_bc_for"] + f["h_bc_ag"])
    f["sp_share"] = 0.5 * (f["h_sp_share"] + f["a_sp_share"])
    f["tot_shots"] = (0.5 * (f["h_shots_for"] + f["a_shots_ag"])
                      + 0.5 * (f["a_shots_for"] + f["h_shots_ag"]))
    f["has_feat"] = f[STACK_FEATURES].notna().all(axis=1)
    return f


def _layers() -> pd.DataFrame:
    # wf_layers.pkl is written by our own research_walk_forward.py on this
    # machine and never downloaded, so unpickling it is safe.
    done = pickle.loads(LAYERS.read_bytes())
    lay = pd.DataFrame([r for rows in done.values() for r in rows])
    lay["Season"] = lay["Season"].astype(str)
    return lay


def build() -> pd.DataFrame:
    lay = _layers()
    fd_names = set(lay["Home"]) | set(lay["Away"])
    matches = load_matches(fd_names)
    f = build_features(matches)
    OUT.write_bytes(pickle.dumps(f))
    unknown = sorted((set(matches["Home"]) | set(matches["Away"])) - fd_names)
    j = lay.merge(f[["Date", "Home", "Away", "has_feat"]], on=["Date", "Home", "Away"],
                  how="left", indicator=True)
    print(f"FotMob matches parsed: {len(matches)} ({matches['Date'].min().date()} to "
          f"{matches['Date'].max().date()}); names not in layers: {unknown or 'none'}")
    print(f"matches with all stack features: {int(f['has_feat'].sum())}")
    cov = (j.assign(joined=j["_merge"] == "both", feat=j["has_feat"].eq(True))
           .groupby("Season")[["joined", "feat"]].sum())
    cov["layers"] = j.groupby("Season").size()
    print("join with walk-forward layers (Date, Home, Away):")
    print(cov.to_string())
    miss = f.merge(lay[["Date", "Home", "Away"]], how="left", indicator=True)
    miss = miss[miss["_merge"] == "left_only"]
    print(f"FotMob matches with no layer row: {len(miss)}"
          + (f" e.g. {miss[['Date', 'Home', 'Away']].head(5).to_dict('records')}"
             if len(miss) else ""))
    print(f"written {OUT}")
    return f


if __name__ == "__main__":
    build()
