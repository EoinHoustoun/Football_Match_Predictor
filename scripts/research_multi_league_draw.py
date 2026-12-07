"""Research: does a MULTI-LEAGUE draw classifier price Premier League draws
better than a PL-only one?

What it tests
  The live draw specialist carries a binary draw XGBoost trained on about 2,000
  PL matches. This script asks whether training the same kind of model on many
  leagues (free football-data.co.uk CSVs, 2015-16 onward) gives better
  out-of-sample draw probabilities for PL matches, and whether any of them adds
  information to the market's no-margin draw price.

How
  1. download   fetch every league x season CSV once into
                data/research/multi_league/ (sequential, cached, and guarded
                against the football-data redirect trap: a file whose Div
                column is not the division asked for is refused).
  2. features   xG-free pre-match features per match from football-data columns
                only: EWM form (goals, points, shots, shots on target, corners,
                cards), venue form, draw rates, days rest, per-division Elo,
                league draw rate and goal level. Every feature is shifted so a
                match never sees its own result (self-checked by a truncation
                test on every run).
  3. walk       for each PL test season (2023-24 to the played part of
                2026-27) refit at the start of every calendar month on matches
                dated strictly before that month's first PL match, then price
                the month's PL matches. Plain logloss objective, no
                scale_pos_weight, so outputs are probabilities.
  4. score      binary draw log loss and mean predicted vs actual draw rate,
                pooled and per season, against the no-margin market draw price
                (CLOSING: PSCH/D/A, else BFECH/D/A, else AvgCH/D/A; and, labelled
                separately, the EARLY bettable price PSH/D/A, else AvgH/D/A);
                paired bootstrap intervals; and the adds-information logit
                regression draw ~ logit(market) + logit(model).
  Own-match prices as features appear only in clearly named variants:
  *_withearly (early price, deployable) and *_withclose (closing price, a
  ceiling that could not be bet).

Nothing here touches the live model, the portfolios or their settings.

Usage (one process at a time, this is an 8 GB machine):
  nice -n 10 .venv/bin/python scripts/research_multi_league_draw.py download
  nice -n 10 .venv/bin/python scripts/research_multi_league_draw.py walk
  nice -n 10 .venv/bin/python scripts/research_multi_league_draw.py score
  (or `all` to run the three in order; `walk` is resumable)
"""
from __future__ import annotations

import io
import json
import pickle
import sys
import time
from datetime import datetime
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "research" / "multi_league"
DIAG = ROOT / "data" / "diagnostics"
CKPT = CACHE / "_walk_checkpoint.pkl"      # written by this script only
PREDS = CACHE / "_oos_predictions.csv"

URL = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
SEASONS = ["1516", "1617", "1718", "1819", "1920", "2021", "2122", "2223",
           "2324", "2425", "2526", "2627"]
# division -> tier
DIVS = {"E0": 1, "E1": 2, "E2": 3, "D1": 1, "D2": 2, "SP1": 1, "SP2": 2,
        "I1": 1, "I2": 2, "F1": 1, "F2": 2, "N1": 1, "P1": 1, "SC0": 1, "B1": 1}
LEAGUE_SETS = {
    "PL": ["E0"],
    "ENG": ["E0", "E1", "E2"],
    "TOP": [d for d, t in DIVS.items() if t == 1],
    "ALL": list(DIVS),
}
TEST_SEASONS = ["2023-24", "2024-25", "2025-26", "2026-27"]
N_JOBS = 2
SPAN = 5                                   # same EWM span as data.add_rolling_features

HPS = {
    "d2_t300": dict(max_depth=2, n_estimators=300, learning_rate=0.03, min_child_weight=20),
    "d3_t300": dict(max_depth=3, n_estimators=300, learning_rate=0.03, min_child_weight=20),
    "d5_t300": dict(max_depth=5, n_estimators=300, learning_rate=0.04, min_child_weight=5),
}
DEFAULT_HP = "d3_t300"

RAW_KEEP = ["Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
            "HS", "AS", "HST", "AST", "HC", "AC", "HY", "AY", "HR", "AR",
            # early prices (collected Friday / Tuesday afternoon, bettable)
            "PSH", "PSD", "PSA", "AvgH", "AvgD", "AvgA",
            # closing prices (the C columns; not known when a bet is placed)
            "PSCH", "PSCD", "PSCA", "BFECH", "BFECD", "BFECA", "AvgCH", "AvgCD", "AvgCA"]


def season_label(code: str) -> str:
    return f"20{code[:2]}-{code[2:]}"


# ── 1. download ──────────────────────────────────────────────────────────────
def _read_csv_bytes(raw: bytes) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=enc, on_bad_lines="skip")
            break
        except UnicodeDecodeError:
            continue
    df.columns = [str(c).replace("﻿", "").replace("ï»¿", "").strip() for c in df.columns]
    return df


def _div_ok(df: pd.DataFrame, div: str) -> bool:
    """Redirect-trap guard: the file must be about the division we asked for."""
    if "Div" not in df.columns:
        return False
    vals = set(df["Div"].dropna().astype(str).str.strip().unique())
    return vals == {div}


def download() -> dict:
    import requests

    CACHE.mkdir(parents=True, exist_ok=True)
    log = {"fetched": [], "cached": [], "refused": [], "failed": []}
    sess = requests.Session()
    sess.headers["User-Agent"] = "research-script/1.0"
    for code in SEASONS:
        for div in DIVS:
            key = f"{div}_{code}"
            path = CACHE / f"{key}.csv"
            miss = CACHE / f"{key}.refused"
            if path.exists():
                log["cached"].append(key)
                continue
            if miss.exists():
                log["refused"].append(key)
                continue
            url = URL.format(season=code, div=div)
            try:
                r = sess.get(url, timeout=40)
                r.raise_for_status()
            except Exception as e:  # noqa: BLE001
                log["failed"].append(f"{key}: {e}")
                time.sleep(1.0)
                continue
            why = None
            if not r.url.rstrip("/").endswith(f"{code}/{div}.csv"):
                why = f"redirected to {r.url}"
            else:
                try:
                    df = _read_csv_bytes(r.content)
                    if not _div_ok(df, div):
                        why = "Div column is not " + div
                except Exception as e:  # noqa: BLE001
                    why = f"unreadable: {e}"
            if why:
                miss.write_text(f"{datetime.now().isoformat()} {why}\n")
                log["refused"].append(f"{key}: {why}")
            else:
                path.write_bytes(r.content)
                log["fetched"].append(key)
            time.sleep(0.8)                # be polite, one request at a time
    print(f"download: fetched {len(log['fetched'])}, cached {len(log['cached'])}, "
          f"refused {len(log['refused'])}, failed {len(log['failed'])}")
    for k in log["refused"] + log["failed"]:
        print("  not used:", k)
    return log


# ── 2. frame + features ──────────────────────────────────────────────────────
def _parse_dates(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    long_ = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    short = pd.to_datetime(s, format="%d/%m/%y", errors="coerce")
    return long_.fillna(short)


def load_frame() -> tuple[pd.DataFrame, dict]:
    frames, loaded = [], {}
    for code in SEASONS:
        for div in DIVS:
            path = CACHE / f"{div}_{code}.csv"
            if not path.exists():
                continue
            df = _read_csv_bytes(path.read_bytes())
            if not _div_ok(df.dropna(subset=["HomeTeam"]) if "HomeTeam" in df else df, div):
                print(f"  [guard] {path.name} fails the Div check, dropped")
                continue
            df = df[[c for c in RAW_KEEP if c in df.columns]].copy()
            df["Date"] = _parse_dates(df["Date"])
            df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam"])
            df = df[df["FTR"].isin(["H", "D", "A"])]
            df["Season"] = season_label(code)
            for c in RAW_KEEP[4:]:
                if c in df.columns and c != "FTR":
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            frames.append(df)
            loaded[f"{div}_{season_label(code)}"] = int(len(df))
    out = pd.concat(frames, ignore_index=True, sort=False)
    for c in RAW_KEEP:
        if c not in out.columns:
            out[c] = np.nan
    out = out.drop_duplicates(subset=["Div", "Date", "HomeTeam", "AwayTeam"])
    out = out.sort_values(["Date", "Div", "HomeTeam"]).reset_index(drop=True)
    out["tier"] = out["Div"].map(DIVS).astype(float)
    return out, loaded


def _chain(df: pd.DataFrame, pre: str, chain) -> pd.DataFrame:
    df[[pre + "_h", pre + "_d", pre + "_a"]] = np.nan
    df[pre + "_src"] = None
    for src, cols in chain:
        o = df[cols].to_numpy(float)
        ok = np.isfinite(o).all(1) & (o > 1).all(1) & df[pre + "_src"].isna().to_numpy()
        inv = 1 / o[ok]
        df.loc[ok, [pre + "_h", pre + "_d", pre + "_a"]] = inv / inv.sum(1, keepdims=True)
        df.loc[ok, pre + "_src"] = src
    return df


def add_market(df: pd.DataFrame) -> pd.DataFrame:
    """No-margin H/D/A (proportional), two flavours.
    ck_* CLOSING: Pinnacle close, else Betfair Exchange close, else panel average
         close. This is the benchmark. Not known when a bet is placed.
    ek_* EARLY:   Pinnacle early, else panel average early. Bettable, so it is
         the only own-match price a deployable model may use as a feature."""
    df = df.copy()
    df = _chain(df, "ck", (("pinnacle_close", ["PSCH", "PSCD", "PSCA"]),
                           ("betfair_close", ["BFECH", "BFECD", "BFECA"]),
                           ("panel_avg_close", ["AvgCH", "AvgCD", "AvgCA"])))
    df = _chain(df, "ek", (("pinnacle_early", ["PSH", "PSD", "PSA"]),
                           ("panel_avg_early", ["AvgH", "AvgD", "AvgA"])))
    return df


def _elo(df: pd.DataFrame, k: float = 20.0, hfa: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    """Per-division Elo, rating BEFORE each match. New entrants to a top tier
    start at the mean of the three weakest active sides; elsewhere at the median."""
    he, ae = np.full(len(df), np.nan), np.full(len(df), np.nan)
    for div, g in df.groupby("Div", sort=False):
        elo: dict[str, float] = {}
        seen: dict[str, pd.Timestamp] = {}
        top = DIVS[div] == 1
        first = g["Date"].iloc[0]

        def entry(when):
            if (when - first).days <= 60:
                return 1500.0
            act = sorted(r for t, r in elo.items() if (when - seen[t]).days <= 400)
            if len(act) < 6:
                return 1500.0
            return float(np.mean(act[:3])) if top else float(np.median(act))

        for i, d, h, a, r in zip(g.index, g["Date"], g["HomeTeam"], g["AwayTeam"], g["FTR"]):
            rh = elo[h] if h in elo else entry(d)
            ra = elo[a] if a in elo else entry(d)
            he[i], ae[i] = rh, ra
            e = 1.0 / (1.0 + 10.0 ** ((ra - rh - hfa) / 400.0))
            s = 1.0 if r == "H" else (0.5 if r == "D" else 0.0)
            elo[h], elo[a] = rh + k * (s - e), ra + k * (e - s)
            seen[h] = seen[a] = d
    return he, ae


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-match features. df must be sorted by Date with a clean RangeIndex."""
    df = add_market(df)
    df["is_draw"] = (df["FTR"] == "D").astype(float)
    mid = np.arange(len(df))

    def side(team, gf, ga, sf, sa, stf, sta, cf, ca, yf, rf, win, mkw, venue):
        o = pd.DataFrame({"mid": mid, "Div": df["Div"].values, "Date": df["Date"].values,
                          "Team": df[team].values, "Venue": venue,
                          "GF": df[gf].values, "GA": df[ga].values,
                          "SF": df[sf].values, "SA": df[sa].values,
                          "STF": df[stf].values, "STA": df[sta].values,
                          "CF": df[cf].values, "CA": df[ca].values,
                          "CARDS": df[yf].fillna(0).values + 2 * df[rf].fillna(0).values,
                          "MKW": df[mkw].values, "MKD": df["ek_d"].values})
        o.loc[df[yf].isna().values, "CARDS"] = np.nan
        o["PTS"] = np.where(df["FTR"].values == win, 3.0,
                            np.where(df["FTR"].values == "D", 1.0, 0.0))
        o["DRAW"] = df["is_draw"].values
        return o

    long = pd.concat([
        side("HomeTeam", "FTHG", "FTAG", "HS", "AS", "HST", "AST", "HC", "AC", "HY", "HR", "H", "ek_h", "H"),
        side("AwayTeam", "FTAG", "FTHG", "AS", "HS", "AST", "HST", "AC", "HC", "AY", "AR", "A", "ek_a", "A"),
    ], ignore_index=True).sort_values(["Div", "Team", "Date"]).reset_index(drop=True)

    def ewm(g, col):
        return g[col].transform(lambda x: x.shift(1).ewm(span=SPAN, min_periods=1).mean())

    g = long.groupby(["Div", "Team"], sort=False)
    names = {"GF": "roll_gf", "GA": "roll_ga", "PTS": "roll_pts", "DRAW": "draw_rate",
             "SF": "roll_sf", "SA": "roll_sa", "STF": "roll_stf", "STA": "roll_sta",
             "CF": "roll_cf", "CA": "roll_ca", "CARDS": "roll_cards",
             "MKW": "roll_mkwin", "MKD": "roll_mkdraw"}
    for col, nm in names.items():
        long[nm] = ewm(g, col)
    long["days_rest"] = g["Date"].diff().dt.days.clip(upper=30)
    gv = long.groupby(["Div", "Team", "Venue"], sort=False)
    vnames = {"GF": "venue_gf", "GA": "venue_ga", "PTS": "venue_pts", "DRAW": "venue_draw_rate"}
    for col, nm in vnames.items():
        long[nm] = ewm(gv, col)

    cols = list(names.values()) + ["days_rest"] + list(vnames.values())
    for venue, pre in (("H", "home_"), ("A", "away_")):
        part = long[long["Venue"] == venue].set_index("mid")[cols].add_prefix(pre)
        df = df.join(part)

    df["home_days_rest"] = df["home_days_rest"].fillna(7.0)
    df["away_days_rest"] = df["away_days_rest"].fillna(7.0)
    df["gf_diff"] = df["home_roll_gf"] - df["away_roll_ga"]
    df["ga_diff"] = df["away_roll_gf"] - df["home_roll_ga"]
    df["pts_diff"] = df["home_roll_pts"] - df["away_roll_pts"]
    # shots on target stand in for xG (no xG outside the PL in our data)
    df["sot_diff"] = df["home_roll_stf"] - df["away_roll_sta"]
    df["sota_diff"] = df["away_roll_stf"] - df["home_roll_sta"]
    df["sot_convergence"] = (df["home_roll_stf"] - df["away_roll_stf"]).abs()
    df["rest_diff"] = df["home_days_rest"] - df["away_days_rest"]
    df["home_elo"], df["away_elo"] = _elo(df)
    df["elo_diff"] = df["home_elo"] - df["away_elo"]
    df["elo_diff_abs"] = df["elo_diff"].abs()
    df["home_ha_score"] = df["home_venue_pts"] - df["home_roll_pts"]
    df["away_road_score"] = df["away_venue_pts"] - df["away_roll_pts"]
    df["home_fortress"] = df["home_venue_ga"] - df["home_roll_ga"]
    df["away_road_def"] = df["away_venue_ga"] - df["away_roll_ga"]
    df["draw_rate_sum"] = df["home_draw_rate"] + df["away_draw_rate"]
    df["both_draw_prone"] = df["home_draw_rate"] * df["away_draw_rate"]
    df["mkwin_diff"] = df["home_roll_mkwin"] - df["away_roll_mkwin"]
    df["mkwin_diff_abs"] = df["mkwin_diff"].abs()

    # league level: draw rate and goals per game over the previous 80 match days
    day = df.groupby(["Div", "Date"], sort=True).agg(
        n=("is_draw", "size"), d=("is_draw", "sum"),
        gl=("FTHG", "sum"), ga=("FTAG", "sum")).reset_index()
    gd = day.groupby("Div", sort=False)
    for c in ("n", "d", "gl", "ga"):
        day["r_" + c] = gd[c].transform(lambda x: x.shift(1).rolling(80, min_periods=15).sum())
    day["league_draw_rate"] = day["r_d"] / day["r_n"]
    day["league_goals"] = (day["r_gl"] + day["r_ga"]) / day["r_n"]
    df = df.merge(day[["Div", "Date", "league_draw_rate", "league_goals"]],
                  on=["Div", "Date"], how="left")
    df["is_pl"] = (df["Div"] == "E0").astype(float)
    return df


F_BASE = [
    "home_roll_gf", "home_roll_ga", "home_roll_pts", "away_roll_gf", "away_roll_ga", "away_roll_pts",
    "gf_diff", "ga_diff", "pts_diff",
    "home_roll_sf", "home_roll_sa", "home_roll_stf", "home_roll_sta",
    "away_roll_sf", "away_roll_sa", "away_roll_stf", "away_roll_sta",
    "sot_diff", "sota_diff", "sot_convergence",
    "home_roll_cf", "home_roll_ca", "away_roll_cf", "away_roll_ca",
    "home_roll_cards", "away_roll_cards",
    "home_days_rest", "away_days_rest", "rest_diff", "elo_diff", "elo_diff_abs",
    "home_venue_gf", "home_venue_ga", "home_venue_pts",
    "away_venue_gf", "away_venue_ga", "away_venue_pts",
    "home_ha_score", "away_road_score", "home_fortress", "away_road_def",
    "home_draw_rate", "away_draw_rate", "draw_rate_sum", "both_draw_prone",
    "home_venue_draw_rate", "away_venue_draw_rate",
    "league_draw_rate", "league_goals",
]
F_FLAG = F_BASE + ["is_pl", "tier"]
# past matches' EARLY prices only: a market-rated strength proxy, still pre-match
F_PAST = F_BASE + ["home_roll_mkwin", "away_roll_mkwin", "mkwin_diff", "mkwin_diff_abs",
                   "home_roll_mkdraw", "away_roll_mkdraw"]
# SEPARATE variants: the match's own no-margin market price as a feature.
# Early price: a legitimate pre-bet input. Closing price: a ceiling only.
F_EARLY = F_BASE + ["ek_h", "ek_d", "ek_a"]
F_CLOSE = F_BASE + ["ck_h", "ck_d", "ck_a"]


def leakage_check(raw: pd.DataFrame, feats: pd.DataFrame) -> dict:
    """Truncate the frame at a date, scramble that date's own results and stats,
    rebuild: features for that date's matches must not move."""
    out = {}
    pl = raw[(raw["Div"] == "E0")]
    for cutoff in (pl["Date"].quantile(0.75), pl["Date"].max()):
        cutoff = pl.loc[pl["Date"] <= cutoff, "Date"].max()
        tr = raw[raw["Date"] <= cutoff].copy().reset_index(drop=True)
        last = (tr["Date"] == cutoff).to_numpy()
        rng = np.random.default_rng(1)
        tr.loc[last, "FTR"] = rng.choice(["H", "D", "A"], last.sum())
        for c in ["FTHG", "FTAG", "HS", "AS", "HST", "AST", "HC", "AC", "HY", "AY", "HR", "AR"]:
            tr.loc[last, c] = rng.integers(0, 9, last.sum()).astype(float)
        ft = build_features(tr)
        a = ft.loc[last, F_PAST].to_numpy(float)
        key = ["Div", "Date", "HomeTeam", "AwayTeam"]
        b = (ft.loc[last, key].merge(feats[key + F_PAST], on=key, how="left"))[F_PAST].to_numpy(float)
        same = np.isclose(a, b, equal_nan=True)
        out[str(pd.Timestamp(cutoff).date())] = {
            "rows": int(last.sum()), "features_checked": len(F_PAST),
            "max_abs_diff": float(np.nanmax(np.abs(a - b))) if np.isfinite(a - b).any() else 0.0,
            "all_equal": bool(same.all())}
    return out


# ── 3. walk-forward ──────────────────────────────────────────────────────────
def variants() -> list[dict]:
    v = []
    for hp in HPS:
        v += [
            dict(name=f"pl_{hp}", divs="PL", feats=F_BASE, hp=hp),
            dict(name=f"pl5live_{hp}", divs="PL", feats=F_BASE, hp=hp, last_seasons=5, half_life=180),
            dict(name=f"eng_{hp}", divs="ENG", feats=F_BASE, hp=hp),
            dict(name=f"top_{hp}", divs="TOP", feats=F_BASE, hp=hp),
            dict(name=f"all_{hp}", divs="ALL", feats=F_BASE, hp=hp),
            dict(name=f"allflag_{hp}", divs="ALL", feats=F_FLAG, hp=hp, pl_weight=3.0),
        ]
    v += [
        dict(name="pl_pastearly", divs="PL", feats=F_PAST, hp=DEFAULT_HP),
        dict(name="all_pastearly", divs="ALL", feats=F_PAST, hp=DEFAULT_HP),
        dict(name="pl_withearly", divs="PL", feats=F_EARLY, hp=DEFAULT_HP),
        dict(name="all_withearly", divs="ALL", feats=F_EARLY, hp=DEFAULT_HP),
        dict(name="pl_withclose", divs="PL", feats=F_CLOSE, hp=DEFAULT_HP),
        dict(name="all_withclose", divs="ALL", feats=F_CLOSE, hp=DEFAULT_HP),
        dict(name="pl_logit", divs="PL", feats=F_BASE, hp=None),
        dict(name="all_logit", divs="ALL", feats=F_BASE, hp=None),
    ]
    return v


def _fit_predict(v: dict, tr: pd.DataFrame, te: pd.DataFrame) -> np.ndarray:
    tr = tr[tr["Div"].isin(LEAGUE_SETS[v["divs"]])]
    if v.get("last_seasons"):
        keep = sorted(tr["Season"].unique())[-v["last_seasons"]:]
        tr = tr[tr["Season"].isin(keep)]
    # a row needs at least basic form for both sides to be a training example
    tr = tr.dropna(subset=["home_roll_gf", "away_roll_gf"])
    X, y = tr[v["feats"]].to_numpy(np.float32), tr["is_draw"].to_numpy(int)
    w = np.ones(len(tr))
    if v.get("half_life"):
        days = (tr["Date"].max() - tr["Date"]).dt.days.to_numpy(float)
        w *= np.exp(-np.log(2) * days / v["half_life"])
    if v.get("pl_weight"):
        w *= np.where(tr["Div"].to_numpy() == "E0", v["pl_weight"], 1.0)
    Xt = te[v["feats"]].to_numpy(np.float32)
    if v["hp"] is None:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        mdl = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(C=0.05, max_iter=500))
        mdl.fit(X, y, logisticregression__sample_weight=w)
        return mdl.predict_proba(Xt)[:, 1]
    from xgboost import XGBClassifier
    mdl = XGBClassifier(subsample=0.8, colsample_bytree=0.8, objective="binary:logistic",
                        eval_metric="logloss", tree_method="hist", verbosity=0,
                        random_state=42, n_jobs=N_JOBS, **HPS[v["hp"]])
    mdl.fit(X, y, sample_weight=w)
    return mdl.predict_proba(Xt)[:, 1]


def walk() -> None:
    raw, loaded = load_frame()
    print(f"frame: {len(raw):,} matches, {raw['Div'].nunique()} divisions, "
          f"{raw['Date'].min().date()} to {raw['Date'].max().date()}")
    assert len(raw) < 100_000
    feats = build_features(raw)
    leak = leakage_check(raw, feats)
    print("leakage check:", leak)
    assert all(v["all_equal"] for v in leak.values()), "feature leakage detected"

    vs = variants()
    done = {}
    if CKPT.exists():
        blob = pickle.loads(CKPT.read_bytes())    # our own file, never downloaded
        if blob.get("n_raw", len(raw)) == len(raw):
            done = blob["done"]
    test = feats[(feats["Div"] == "E0") & feats["Season"].isin(TEST_SEASONS)]
    months = sorted(set(zip(test["Date"].dt.year, test["Date"].dt.month)))
    key = ["Date", "HomeTeam", "AwayTeam"]
    t0 = time.time()
    for ym in months:
        te = test[(test["Date"].dt.year == ym[0]) & (test["Date"].dt.month == ym[1])]
        cut = te["Date"].min()
        tr = feats[feats["Date"] < cut]           # strictly before the test block
        assert tr["Date"].max() < te["Date"].min()
        if ym in done:                            # resume: only fit missing variants
            out = done[ym]
            assert (out[key].to_numpy() == te[key].to_numpy()).all()
        else:
            out = te[["Div", "Season"] + key + ["FTR", "is_draw"]].copy()
            out["n_train_all"] = len(tr)
            out["const_pl_rate"] = tr.loc[tr["Div"] == "E0", "is_draw"].mean()
        todo = [v for v in vs if v["name"] not in out.columns]
        if not todo:
            continue
        for v in todo:
            out[v["name"]] = _fit_predict(v, tr, te)
        done[ym] = out
        CKPT.write_bytes(pickle.dumps({"n_raw": len(raw), "done": done}))
        print(f"  {ym[0]}-{ym[1]:02d}: {len(te):3d} PL matches, train {len(tr):,}, "
              f"{len(todo)} fits ({time.time() - t0:.0f}s)", flush=True)
    preds = pd.concat([done[k] for k in sorted(done)], ignore_index=True)
    preds.to_csv(PREDS, index=False)
    meta = {"loaded": loaded, "leakage_check": leak, "n_frame": int(len(raw)),
            "refits": len(months),
            "matches_by_div": raw["Div"].value_counts().to_dict(),
            "feature_coverage_train": {c: round(float(feats[c].notna().mean()), 3)
                                       for c in ("home_roll_stf", "home_roll_cf",
                                                 "home_roll_cards", "ek_d", "ck_d")},
            "early_source_all": feats["ek_src"].value_counts(dropna=False).to_dict(),
            "close_source_all": feats["ck_src"].value_counts(dropna=False).to_dict()}
    (CACHE / "_walk_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"wrote {PREDS}")


# ── 4. score ─────────────────────────────────────────────────────────────────
def _bll(p, y):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _boot_diff(a, b, n=4000, seed=7) -> dict:
    """Mean of (a - b), paired bootstrap 95% interval. Negative: a is better."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return {"diff": round(float(d.mean()), 5), "lo": round(float(np.percentile(means, 2.5)), 5),
            "hi": round(float(np.percentile(means, 97.5)), 5)}


def _adds_info(model_d, market_d, y) -> dict:
    """Newton fit of draw ~ logit(market) + logit(model) (same as
    research_walk_forward._adds_info; no statsmodels in the venv)."""
    X = np.column_stack([np.ones(len(y)), _logit(market_d), _logit(model_d)])
    beta = np.zeros(3)
    for _ in range(100):
        mu = 1 / (1 + np.exp(-X @ beta))
        hess = X.T @ (X * (mu * (1 - mu))[:, None])
        step = np.linalg.solve(hess, X.T @ (y - mu))
        beta += step
        if np.abs(step).max() < 1e-9:
            break
    se = np.sqrt(np.diag(np.linalg.inv(hess)))
    z = beta[2] / se[2]
    return {"coef_market": round(float(beta[1]), 3), "se_market": round(float(se[1]), 3),
            "coef_model": round(float(beta[2]), 3), "se_model": round(float(se[2]), 3),
            "z_model": round(float(z), 2),
            "p_model": round(float(erfc(abs(z) / sqrt(2))), 4), "n": int(len(y))}


SUPERSEDED = ("pl_pastmkt", "all_pastmkt", "pl_withmarket", "all_withmarket")
FAMILIES = ("pl", "pl5live", "eng", "top", "all", "allflag")


def score() -> None:
    p = pd.read_csv(PREDS, parse_dates=["Date"])
    meta = json.loads((CACHE / "_walk_meta.json").read_text())
    # market prices are re-derived here from the cached CSVs, so a change of
    # benchmark never needs a retrain
    raw, _ = load_frame()
    mk = add_market(raw[raw["Div"] == "E0"])
    p = p.drop(columns=[c for c in p.columns if c[:3] in ("mk_", "ck_", "ek_")]
               + [c for c in SUPERSEDED if c in p.columns])
    p = p.merge(mk[["Date", "HomeTeam", "AwayTeam", "ck_d", "ck_src", "ek_d", "ek_src"]],
                on=["Date", "HomeTeam", "AwayTeam"], how="left")
    models = [c for c in p.columns if c.split("_")[0] in FAMILIES]
    n_all = len(p)
    p = p[p["ck_d"].notna() & p["ek_d"].notna() & p[models].notna().all(1)].reset_index(drop=True)
    y = p["is_draw"].to_numpy(float)
    MK = {"market_close": "ck_d", "market_early": "ek_d"}
    cols = ["const_pl_rate"] + models + list(MK.values())
    ll = {c: _bll(p[c], y) for c in cols}
    report: dict = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "question": "multi-league vs PL-only draw classifier, PL matches, strictly out of sample",
        "benchmark": "ck_d = margin-free CLOSING draw price (PSC, else BFEC, else AvgC). "
                     "ek_d = margin-free EARLY draw price (PS, else Avg), the bettable one.",
        "market_feature_note": "*_withearly and *_pastearly use EARLY prices only (deployable). "
                               "*_withclose is fed the match's own CLOSING price: a ceiling, "
                               "not deployable.",
        "n_oos_pl_matches": int(len(p)), "n_dropped_no_market_or_pred": int(n_all - len(p)),
        "close_source_test_by_season": {s: g["ck_src"].value_counts().to_dict()
                                        for s, g in p.groupby("Season")},
        "early_source_test_by_season": {s: g["ek_src"].value_counts().to_dict()
                                        for s, g in p.groupby("Season")},
        "data": meta,
    }

    def block(mask):
        yy = y[mask]
        o = {"n": int(mask.sum()), "actual_draw_rate": round(float(yy.mean()), 4)}
        for c in cols:
            o[c] = {"logloss": round(float(ll[c][mask].mean()), 4),
                    "mean_pred": round(float(p.loc[mask, c].mean()), 4)}
        return o

    tab = {"pooled": block(np.ones(len(p), bool))}
    for s in TEST_SEASONS:
        m = (p["Season"] == s).to_numpy()
        if m.any():
            tab[s] = block(m)
    report["table"] = tab

    seasons = [s for s in TEST_SEASONS if s in tab]
    hdr = f"{'model':22s}" + "".join(f"{k[:8]:>17s}" for k in ["pooled"] + seasons)
    print(f"\nBinary draw log loss (mean predicted draw %) on n={len(p)} OOS PL matches")
    print("close:", report["close_source_test_by_season"])
    print("early:", report["early_source_test_by_season"])
    print(hdr)
    print(f"{'n / actual draw %':22s}" + "".join(
        f"{tab[k]['n']:>9d} ({100 * tab[k]['actual_draw_rate']:4.1f})" for k in ["pooled"] + seasons))
    for c in cols:
        print(f"{c:22s}" + "".join(
            f"{tab[k][c]['logloss']:>9.4f} ({100 * tab[k][c]['mean_pred']:4.1f})"
            for k in ["pooled"] + seasons))

    def vs(a, b):
        o = {"pooled": _boot_diff(ll[a], ll[b])}
        per = {}
        for s in seasons:
            m = (p["Season"] == s).to_numpy()
            per[s] = round(float((ll[a][m] - ll[b][m]).mean()), 5)
        o["per_season"] = per
        o["worst_season"] = max(per.items(), key=lambda kv: kv[1])
        return o

    report["minus_market_close"] = {c: vs(c, "ck_d") for c in ["const_pl_rate"] + models + ["ek_d"]}
    report["minus_market_early"] = {c: vs(c, "ek_d") for c in ["const_pl_rate"] + models}
    report["minus_constant"] = {c: vs(c, "const_pl_rate") for c in models + ["ck_d", "ek_d"]}
    twins = {}
    for c in models:
        fam, rest = c.split("_", 1)
        twin = f"pl_{rest}"
        if fam != "pl" and twin in ll:
            twins[f"{c} minus {twin}"] = vs(c, twin)
    report["multi_minus_pl_only"] = twins
    for lab, mc in MK.items():
        report[f"adds_info_vs_{lab}"] = {
            c: _adds_info(p[c].to_numpy(float), p[mc].to_numpy(float), y) for c in models}
    report["adds_info_early_vs_close"] = _adds_info(p["ek_d"].to_numpy(float),
                                                    p["ck_d"].to_numpy(float), y)
    head = [c for c in (f"pl_{DEFAULT_HP}", f"all_{DEFAULT_HP}", f"allflag_{DEFAULT_HP}",
                        "all_pastearly", "all_withearly", "all_withclose") if c in ll]
    report["adds_info_per_season_vs_market_close"] = {
        c: {s: _adds_info(p.loc[p["Season"] == s, c].to_numpy(float),
                          p.loc[p["Season"] == s, "ck_d"].to_numpy(float),
                          y[(p["Season"] == s).to_numpy()]) for s in seasons}
        for c in head}
    cal = {}
    for c in head + ["ck_d", "ek_d"]:
        q = pd.qcut(p[c], 4, labels=False, duplicates="drop")
        cal[c] = [{"n": int((q == b).sum()), "pred": round(float(p.loc[q == b, c].mean()), 3),
                   "actual": round(float(y[(q == b).to_numpy()].mean()), 3)}
                  for b in sorted(q.dropna().unique())]
    report["calibration_quartiles"] = cal
    report["corr_with_close_logit"] = {
        c: round(float(np.corrcoef(_logit(p[c]), _logit(p["ck_d"]))[0, 1]), 3) for c in models}
    report["pred_sd"] = {c: round(float(p[c].std()), 4) for c in cols}

    for lab in ("close", "early"):
        print(f"\nModel minus {lab.upper()} market, draw log loss (95% paired bootstrap), worst season:")
        for c, o in report[f"minus_market_{lab}"].items():
            b = o["pooled"]
            print(f"  {c:22s} {b['diff']:+.5f} [{b['lo']:+.5f}, {b['hi']:+.5f}]  worst {o['worst_season']}")
    print("\nMulti-league minus PL-only twin (negative: multi-league better):")
    for c, o in twins.items():
        b = o["pooled"]
        print(f"  {c:38s} {b['diff']:+.5f} [{b['lo']:+.5f}, {b['hi']:+.5f}]  worst {o['worst_season']}")
    print("\nModel minus constant PL draw rate:")
    for c, o in report["minus_constant"].items():
        b = o["pooled"]
        print(f"  {c:22s} {b['diff']:+.5f} [{b['lo']:+.5f}, {b['hi']:+.5f}]  worst {o['worst_season']}")
    for lab in MK:
        print(f"\nAdds information: draw ~ logit({lab}) + logit(model)")
        for c, o in report[f"adds_info_vs_{lab}"].items():
            print(f"  {c:22s} model {o['coef_model']:+.3f} (se {o['se_model']:.3f}, "
                  f"p {o['p_model']:.4f})  market {o['coef_market']:+.3f}")
    print("\nearly price given close:", report["adds_info_early_vs_close"])
    print("\nper-season adds-info vs close:")
    for c, d in report["adds_info_per_season_vs_market_close"].items():
        print(f"  {c:18s}", {s: (o["coef_model"], o["se_model"]) for s, o in d.items()})
    print("\nCalibration quartiles:")
    for c, rows in cal.items():
        print(f"  {c:18s}", [(r["pred"], r["actual"]) for r in rows])
    print("\nprediction sd:", report["pred_sd"])

    DIAG.mkdir(parents=True, exist_ok=True)
    out = DIAG / f"multi_league_draw_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=1, default=str))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("download", "all"):
        download()
    if cmd in ("walk", "all"):
        walk()
    if cmd in ("score", "all"):
        score()
