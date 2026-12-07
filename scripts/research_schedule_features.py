"""Do schedule and motivation features know anything the model and the market do not?

Research only. Nothing here touches the live model, the portfolios or settings.

What it tests
-------------
For every Premier League match (2021-22 to 2026-27) it builds pre-kickoff
features from each club's full fixture list in ALL competitions (league, FA Cup,
League Cup, Champions League, Europa League, Conference League, plus the
Community Shield, Super Cup and Club World Cup):

  1. rest days since the previous competitive match, per side and the difference
  2. European midweek flags: Europe in the 4 days before, Europe in the 4 days
     after (rotation risk, known in advance from the fixture list), and whether
     the tie before was away from England (travel)
  3. congestion: competitive matches in the previous 14 and 21 days
  4. motivation states from data.add_motivation_features (table at kickoff)

The key test is incremental information. For each feature and each outcome
(draw, under 2.5 goals, home win) it fits

    outcome ~ logit(market prob) + logit(model prob) + feature

and reports the feature coefficient, standard error and p-value, then a
walk-forward by season (fit on earlier seasons, score the next; 2023-24 on)
with the out-of-sample log-loss change and a paired bootstrap 95% interval.
Because many features are tested, it applies Benjamini-Hochberg and a
per-season direction check, and writes descriptive bucket tables.

Model probabilities come from data/diagnostics/wf_layers.pkl (the weekly-refit
walk-forward written by scripts/research_walk_forward.py). This script never
refits a model.

Data source for non-league fixtures: ESPN's public team schedule endpoint
(soccer/all/teams/<id>/schedule?season=YYYY), one request per club per season,
cached compactly in data/research/schedule/ and never refetched once cached
(the current season is refetched only with --refresh-current).

How to run (one process, low priority)
--------------------------------------
    nice -n 10 .venv/bin/python scripts/research_schedule_features.py fetch
    nice -n 10 .venv/bin/python scripts/research_schedule_features.py features
    nice -n 10 .venv/bin/python scripts/research_schedule_features.py analyse
    nice -n 10 .venv/bin/python scripts/research_schedule_features.py all

Outputs
-------
    data/research/schedule/<season>_<teamid>.json     cached fixture lists
    data/research/schedule_features.csv               one row per PL match
    data/diagnostics/schedule_features_<ts>.json      all test results
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import urllib.request
import gzip
from datetime import datetime
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import data as D  # noqa: E402

CACHE = ROOT / "data" / "research" / "schedule"
FEATURES_CSV = ROOT / "data" / "research" / "schedule_features.csv"
DIAG = ROOT / "data" / "diagnostics"
LAYERS = DIAG / "wf_layers.pkl"   # written by our own script on this machine

ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer"
ANCHOR_TEAM_ID = "359"            # Arsenal: in the league every season studied
SEASON_YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
TEST_SEASONS = ["2023-24", "2024-25", "2025-26", "2026-27"]

# Competitive competitions that count toward rest and congestion.
EURO = {"uefa.champions", "uefa.europa", "uefa.europa.conf",
        "uefa.champions_qual", "uefa.europa_qual", "uefa.europa.conf_qual"}
COMPETITIVE = EURO | {"eng.1", "eng.fa", "eng.league_cup", "eng.charity",
                      "uefa.super_cup", "fifa.cwc"}
DEAD_STATUS = {"STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_ABANDONED"}
REST_CAP = 8                      # days; beyond a week extra rest is not "more"


# ── 1. fetch ─────────────────────────────────────────────────────────────────
def _get(url: str) -> dict | None:
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "research-client", "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=20) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            print(f"   retry {attempt + 1} for {url}: {exc}")
            time.sleep(2 + 2 * attempt)
    return None


def _compact(events: list[dict]) -> list[dict]:
    out = []
    for ev in events:
        try:
            comp = ev["competitions"][0]
            sides = {c["homeAway"]: c["team"] for c in comp["competitors"]}
            out.append({
                "id": ev["id"], "date": ev["date"],
                "slug": (ev.get("league") or {}).get("slug"),
                "status": comp["status"]["type"]["name"],
                "home_id": sides["home"]["id"], "home": sides["home"]["displayName"],
                "away_id": sides["away"]["id"], "away": sides["away"]["displayName"],
                "country": ((comp.get("venue") or {}).get("address") or {}).get("country"),
                "neutral": bool(comp.get("neutralSite", False)),
            })
        except (KeyError, IndexError):
            continue
    return out


def _team_season(team_id: str, year: int, refresh: bool = False) -> list[dict] | None:
    """Every fixture (all competitions) for one club in one season, cached."""
    path = CACHE / f"{year}_{team_id}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    base = f"{ESPN}/all/teams/{team_id}/schedule?season={year}"
    page = _get(base)
    time.sleep(0.6)
    if page is None:
        return None
    rows = _compact(page.get("events", []))
    if year == SEASON_YEARS[-1]:          # unplayed fixtures need a second call
        fut = _get(base + "&fixture=true")
        time.sleep(0.6)
        if fut is not None:
            seen = {r["id"] for r in rows}
            rows += [r for r in _compact(fut.get("events", [])) if r["id"] not in seen]
    path.write_text(json.dumps(rows, separators=(",", ":")))
    return rows


def fetch(refresh_current: bool = False) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    n_req = 0
    for year in SEASON_YEARS:
        ref = refresh_current and year == SEASON_YEARS[-1]
        anchor = _team_season(ANCHOR_TEAM_ID, year, ref)
        if anchor is None:
            print(f"{year}: anchor fetch failed, season skipped")
            continue
        ids = {ANCHOR_TEAM_ID}
        for ev in anchor:
            if ev["slug"] == "eng.1":
                ids.update([ev["home_id"], ev["away_id"]])
        got = 0
        for tid in sorted(ids):
            fresh = not (CACHE / f"{year}_{tid}.json").exists()
            rows = _team_season(tid, year, ref and tid != ANCHOR_TEAM_ID)
            n_req += int(fresh)
            got += int(rows is not None)
        print(f"{year}: {len(ids)} league clubs, {got} schedules cached")
    print(f"new requests this run: about {n_req}")


# ── 2. features ──────────────────────────────────────────────────────────────
def load_frame() -> pd.DataFrame:
    # Read the CSVs on disk; the live loader would delete and re-download them.
    D._LIVE_SEASONS = type(D._LIVE_SEASONS)()
    return D.load_data().sort_values("Date").reset_index(drop=True)


def _all_events(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Long table: one row per (club, fixture) for league clubs, FD names."""
    rows, cover = [], {}
    for year in SEASON_YEARS:
        season = f"{year}-{str(year + 1)[-2:]}"
        fd_teams = set(df.loc[df["Season"] == season, "HomeTeam"])
        files = sorted(CACHE.glob(f"{year}_*.json"))
        id_name: dict[str, str] = {}
        per_team = {}
        for f in files:
            tid = f.stem.split("_")[1]
            evs = json.loads(f.read_text())
            per_team[tid] = evs
            for ev in evs:
                if ev["home_id"] == tid:
                    id_name[tid] = ev["home"]
                elif ev["away_id"] == tid:
                    id_name[tid] = ev["away"]
        resolved = {tid: D._resolve_team_name(nm) for tid, nm in id_name.items()}
        missing = fd_teams - set(resolved.values())
        cover[season] = {"clubs_cached": len(files),
                         "clubs_unresolved": sorted(missing)}
        for tid, evs in per_team.items():
            team = resolved.get(tid)
            if team not in fd_teams:
                continue
            for ev in evs:
                if ev["status"] in DEAD_STATUS or ev["slug"] not in COMPETITIVE:
                    continue
                is_home = ev["home_id"] == tid
                when = pd.Timestamp(ev["date"]).tz_convert("Europe/London")
                rows.append({
                    "Season": season, "team": team,
                    "date": when.tz_localize(None).normalize(),
                    "slug": ev["slug"], "is_home": is_home,
                    "opp": ev["away"] if is_home else ev["home"],
                    "abroad": (ev.get("country") not in (None, "England", "Wales")),
                    "status": ev["status"],
                })
    ev = pd.DataFrame(rows).drop_duplicates(["team", "date", "slug", "opp"])
    return ev.sort_values(["team", "date"]).reset_index(drop=True), cover


def _side_features(dates: np.ndarray, euro: np.ndarray, euro_away: np.ndarray,
                   cup: np.ndarray, when: np.datetime64) -> dict:
    """Features for one club at one league match, from its sorted fixture list."""
    delta = (dates - when) / np.timedelta64(1, "D")
    before, after = delta < 0, delta > 0
    rest = float(-delta[before].max()) if before.any() else np.nan
    return {
        "rest": rest,
        "n14": int(((delta < 0) & (delta >= -14)).sum()),
        "n21": int(((delta < 0) & (delta >= -21)).sum()),
        "euro_before": int((euro & before & (delta >= -4)).any()),
        "euro_away_before": int((euro_away & before & (delta >= -4)).any()),
        "euro_after": int((euro & after & (delta <= 4)).any()),
        "cup_after": int((cup & after & (delta <= 4)).any()),
        "any_after4": int((after & (delta <= 4)).any()),
    }


def features() -> pd.DataFrame:
    df = load_frame()
    ev, cover = _all_events(df)

    # coverage check: every league match in the frame should be in ESPN too
    lg = ev[(ev["slug"] == "eng.1") & ev["is_home"]]
    espn_keys = set(zip(lg["Season"], lg["team"], lg["date"]))
    hit = [any((s, h, d + pd.Timedelta(days=k)) in espn_keys for k in (0, -1, 1))
           for s, h, d in zip(df["Season"], df["HomeTeam"], df["Date"])]
    df["espn_match"] = hit

    by_team = {}
    for (season, team), g in ev.groupby(["Season", "team"]):
        g = g.drop_duplicates(["date"])
        slug = g["slug"].to_numpy()
        is_euro = np.isin(slug, list(EURO))
        by_team[(season, team)] = (
            g["date"].to_numpy("datetime64[ns]"), is_euro,
            is_euro & g["abroad"].to_numpy() & ~g["is_home"].to_numpy(),
            slug != "eng.1")
    # the previous season's last match gives rest for opening day; treat as long
    out = []
    for season, home, away, when in zip(df["Season"], df["HomeTeam"],
                                         df["AwayTeam"], df["Date"]):
        row = {}
        for side, team in (("h", home), ("a", away)):
            pack = by_team.get((season, team))
            if pack is None:
                feats = {k: np.nan for k in ("rest", "n14", "n21", "euro_before",
                                             "euro_away_before", "euro_after",
                                             "cup_after", "any_after4")}
            else:
                feats = _side_features(*pack, np.datetime64(when, "ns"))
            row.update({f"{side}_{k}": v for k, v in feats.items()})
        out.append(row)
    ft = pd.concat([df[["Date", "Season", "HomeTeam", "AwayTeam", "FTR", "FTHG",
                        "FTAG", "espn_match", "home_days_rest", "away_days_rest"]],
                    pd.DataFrame(out)], axis=1)

    # raw rest kept; capped copies feed the regressions (no previous match: cap)
    for s in ("h", "a"):
        ft[f"{s}_rest_raw"] = ft[f"{s}_rest"]
        ft[f"{s}_rest"] = ft[f"{s}_rest"].fillna(REST_CAP).clip(upper=REST_CAP)
        ft[f"{s}_short"] = (ft[f"{s}_rest"] <= 3).astype(int)
    ft["rest_diff"] = ft["h_rest"] - ft["a_rest"]
    ft["abs_rest_diff"] = ft["rest_diff"].abs()
    ft["min_rest"] = ft[["h_rest", "a_rest"]].min(axis=1)
    ft["any_short"] = ft[["h_short", "a_short"]].max(axis=1)
    for k in ("euro_before", "euro_after"):
        ft[f"any_{k}"] = ft[[f"h_{k}", f"a_{k}"]].max(axis=1)
        ft[f"{k}_diff"] = ft[f"h_{k}"] - ft[f"a_{k}"]
    ft["any_cup_after"] = ft[["h_cup_after", "a_cup_after"]].max(axis=1)
    for k in ("n14", "n21"):
        ft[f"{k}_diff"] = ft[f"h_{k}"] - ft[f"a_{k}"]
        ft[f"{k}_sum"] = ft[f"h_{k}"] + ft[f"a_{k}"]

    # motivation: the classifier already in data.py, table strictly before kickoff
    mot = D.add_motivation_features(df[["Date", "HomeTeam", "AwayTeam"]].copy(), df)
    ft["h_motivation"] = mot["h_motivation"].to_numpy()
    ft["a_motivation"] = mot["a_motivation"].to_numpy()
    ft["h_games_remaining"] = mot["h_games_remaining"].to_numpy()
    for short, state in (("title", "title_race"), ("europe", "europe_race"),
                         ("survival", "survival"), ("dead", "dead_rubber")):
        for s in ("h", "a"):
            ft[f"{s}_{short}"] = (ft[f"{s}_motivation"] == state).astype(int)
        ft[f"any_{short}"] = ft[[f"h_{short}", f"a_{short}"]].max(axis=1)
    stakes = {"title_race", "europe_race", "survival"}
    hs, as_ = ft["h_motivation"].isin(stakes), ft["a_motivation"].isin(stakes)
    ft["both_stakes"] = (hs & as_).astype(int)
    ft["mot_mismatch"] = ((hs & (ft["a_dead"] == 1)) | (as_ & (ft["h_dead"] == 1))).astype(int)
    ft["stakes_diff"] = hs.astype(int) - as_.astype(int)

    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    ft.to_csv(FEATURES_CSV, index=False)
    comp = ev.drop_duplicates(["Season", "date", "slug", "team", "opp"])
    nonlg = comp[comp["slug"] != "eng.1"]
    summary = {
        "frame_matches": int(len(ft)),
        "frame_matches_found_in_espn": int(ft["espn_match"].sum()),
        "by_season_found": ft.groupby("Season")["espn_match"].agg(["sum", "size"]).to_dict("index"),
        "club_coverage": cover,
        "non_league_club_fixtures": int(len(nonlg)),
        "non_league_by_season_and_competition":
            nonlg.groupby(["Season", "slug"]).size().unstack(fill_value=0).to_dict("index"),
    }
    (CACHE / "_coverage.json").write_text(json.dumps(summary, indent=1, default=int))
    print(json.dumps(summary, indent=1, default=int))
    print(f"saved {FEATURES_CSV}")
    return ft


# ── 3. analysis ──────────────────────────────────────────────────────────────
FEATURE_FAMILIES = {
    "rest": ["h_rest", "a_rest", "rest_diff", "abs_rest_diff", "min_rest",
             "h_short", "a_short", "any_short"],
    "europe": ["h_euro_before", "a_euro_before", "any_euro_before", "euro_before_diff",
               "h_euro_away_before", "a_euro_away_before",
               "h_euro_after", "a_euro_after", "any_euro_after", "euro_after_diff",
               "any_cup_after"],
    "congestion": ["h_n14", "a_n14", "n14_diff", "n14_sum",
                   "h_n21", "a_n21", "n21_diff", "n21_sum"],
    "motivation": ["h_title", "a_title", "any_title", "h_europe", "a_europe", "any_europe",
                   "h_survival", "a_survival", "any_survival", "h_dead", "a_dead", "any_dead",
                   "both_stakes", "mot_mismatch", "stakes_diff"],
}
ALL_FEATURES = [f for fam in FEATURE_FAMILIES.values() for f in fam]
# One compact set per family for the joint walk-forward test.
FAMILY_SETS = {
    "rest": ["h_rest", "a_rest"],
    "europe": ["h_euro_before", "a_euro_before", "h_euro_after", "a_euro_after"],
    "congestion": ["h_n21", "a_n21"],
    "motivation": ["any_title", "any_europe", "any_survival", "any_dead"],
}
RIDGE = 1e-3     # tiny penalty on slopes so rare flags cannot blow up a fit
MIN_FLAG_COUNT = 20   # a 0/1 flag seen fewer times than this is reported, not tested


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Logistic regression by Newton steps (no statsmodels in .venv).
    X already has the intercept column first. Returns (beta, standard errors)."""
    pen = np.eye(X.shape[1]) * RIDGE
    pen[0, 0] = 0.0
    beta = np.zeros(X.shape[1])
    for _ in range(60):
        mu = 1 / (1 + np.exp(-X @ beta))
        hess = X.T @ (X * (mu * (1 - mu))[:, None]) + pen
        step = np.linalg.solve(hess, X.T @ (y - mu) - pen @ beta)
        beta += step
        if np.abs(step).max() < 1e-9:
            break
    return beta, np.sqrt(np.diag(np.linalg.inv(hess)))


def _ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _pred(X, beta):
    return 1 / (1 + np.exp(-X @ beta))


def _boot(d: np.ndarray, n: int = 2000, seed: int = 7) -> dict:
    """Mean paired difference with a bootstrap 95% interval (negative = better)."""
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return {"diff": round(float(d.mean()), 5),
            "lo": round(float(np.percentile(means, 2.5)), 5),
            "hi": round(float(np.percentile(means, 97.5)), 5)}


def _pval(coef, se):
    return float(erfc(abs(coef / se) / sqrt(2))) if se > 0 else 1.0


def _walk_forward(base: np.ndarray, extra: np.ndarray, y: np.ndarray,
                  season: np.ndarray) -> dict:
    """Fit on earlier seasons, score the next. Returns per-row loss difference
    (with feature minus without) on the concatenated test seasons."""
    diffs, per = [], {}
    for test in TEST_SEASONS:
        tr, te = season < test, season == test
        if tr.sum() < 200 or te.sum() < 30:
            continue
        full = np.column_stack([base, extra])
        ok = extra[tr].std(0).min() > 0 if extra.ndim > 1 else extra[tr].std() > 0
        b0, _ = _fit(base[tr], y[tr])
        if not ok:
            d = np.zeros(int(te.sum()))
        else:
            b1, _ = _fit(full[tr], y[tr])
            d = _ll(_pred(full[te], b1), y[te]) - _ll(_pred(base[te], b0), y[te])
        per[test] = round(float(d.mean()), 5)
        diffs.append(d)
    d = np.concatenate(diffs) if diffs else np.zeros(1)
    return {"oos": _boot(d), "oos_by_season": per, "n_oos": int(len(d))}


def _bh(pvals: list[float], q: float = 0.10) -> list[bool]:
    """Benjamini-Hochberg: which tests survive a false discovery rate of q."""
    p = np.asarray(pvals)
    order = np.argsort(p)
    thresh = q * (np.arange(1, len(p) + 1) / len(p))
    passed = p[order] <= thresh
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    keep = np.zeros(len(p), bool)
    keep[order[:k]] = True
    return keep.tolist()


def _buckets(tab: pd.DataFrame, col: str, y: str, model: str, market: str) -> list[dict]:
    """Outcome rate with n and standard error per feature bucket, against what
    the model and the market expected in that bucket."""
    v = tab[col]
    if v.nunique() <= 6:
        groups = [(str(int(k)) if float(k).is_integer() else str(k), v == k)
                  for k in sorted(v.unique())]
    else:
        edges = np.unique(np.quantile(v, [0, 0.25, 0.5, 0.75, 1.0]))
        groups = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            last = hi == edges[-1]
            groups.append((f"{lo:g} to {hi:g}",
                           (v >= lo) & ((v <= hi) if last else (v < hi))))
    out = []
    for label, mask in groups:
        g = tab[mask]
        if len(g) == 0:
            continue
        rate = g[y].mean()
        out.append({"bucket": label, "n": int(len(g)),
                    "actual": round(float(rate), 3),
                    "se": round(float(np.sqrt(rate * (1 - rate) / len(g))), 3),
                    "model": round(float(g[model].mean()), 3),
                    "market": round(float(g[market].mean()), 3),
                    "model_minus_actual": round(float(g[model].mean() - rate), 3),
                    "market_minus_actual": round(float(g[market].mean() - rate), 3)})
    return out


def analyse() -> None:
    """Run every test twice: against the CLOSING market (headline, the stricter
    benchmark) and against the EARLY market (Friday/Tuesday collection, closer
    to the price the model bets at)."""
    out = {"run_at": datetime.now().isoformat(timespec="seconds"),
           "headline_benchmark": "close",
           "coverage": json.loads((CACHE / "_coverage.json").read_text())}
    for kind in ("close", "early"):
        print(f"\n################ market benchmark: {kind.upper()} ################")
        out[kind] = _analyse_kind(kind)
    path = DIAG / f"schedule_features_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(out, indent=1, default=str))
    print(f"\nsaved {path}")


def _analyse_kind(kind: str) -> dict:
    from research_walk_forward import market_probs

    ft = pd.read_csv(FEATURES_CSV, parse_dates=["Date"])
    # Written by our own walk-forward script on this machine, never downloaded.
    done = pickle.loads(LAYERS.read_bytes())
    lay = pd.DataFrame([r for rows in done.values() for r in rows])
    lay["Season"] = lay["Season"].astype(str)
    mk = market_probs(kind=kind).rename(columns={"mk_u25": "mk_u", "mk_ou_src": "ou_src"})
    tab = (lay.merge(mk, on=["Date", "Home", "Away"], how="left")
              .merge(ft.drop(columns=["Season", "FTR"]).rename(
                     columns={"HomeTeam": "Home", "AwayTeam": "Away"}),
                     on=["Date", "Home", "Away"], how="left"))
    tab["y_draw"] = (tab["FTR"] == "D").astype(float)
    tab["y_home"] = (tab["FTR"] == "H").astype(float)
    tab["y_under"] = (tab["goals"] <= 2).astype(float)
    tab["mo_u"] = 1 - tab["p_over25"]
    tab = tab[tab["espn_match"].fillna(False).astype(bool)].reset_index(drop=True)

    outcomes = {"draw": ("y_draw", "fin_d", "mk_d"),
                "under25": ("y_under", "mo_u", "mk_u"),
                "home_win": ("y_home", "fin_h", "mk_h")}
    report: dict = {
        "market_benchmark": kind,
        "layer_blocks": len(done), "layer_matches": int(len(lay)),
        "layer_span": [str(min(done))[:10], str(max(done))[:10]],
        "matches_used": int(len(tab)),
        "matches_by_season": tab["Season"].value_counts().sort_index().to_dict(),
        "market_source_1x2": tab["mk_src"].value_counts(dropna=False).to_dict(),
        "market_source_ou": tab["ou_src"].value_counts(dropna=False).to_dict(),
        "features_tested": len(ALL_FEATURES), "outcomes": list(outcomes),
        "tests_total": len(ALL_FEATURES) * len(outcomes),
        "feature_prevalence": {f: round(float(tab[f].mean()), 3) for f in ALL_FEATURES},
        "tests": {}, "family_joint": {}, "buckets": {},
    }
    print(f"layers: {len(done)} blocks, {len(lay)} matches; used {len(tab)}")
    print(tab["Season"].value_counts().sort_index().to_string())

    flat = []
    for oname, (ycol, mcol, kcol) in outcomes.items():
        t = tab.dropna(subset=[mcol, kcol]).reset_index(drop=True)
        y = t[ycol].to_numpy(float)
        season = t["Season"].to_numpy(str)
        base = np.column_stack([np.ones(len(t)), _logit(t[kcol]), _logit(t[mcol])])
        base_model = base[:, [0, 2]]
        b0, se0 = _fit(base, y)
        report["tests"][oname] = {"n": int(len(t)), "base": {
            "coef_market": round(float(b0[1]), 3), "se_market": round(float(se0[1]), 3),
            "coef_model": round(float(b0[2]), 3), "se_model": round(float(se0[2]), 3)},
            "features": {}}
        for f in ALL_FEATURES:
            x = t[f].to_numpy(float)
            b, se = _fit(np.column_stack([base, x]), y)
            bm, sem = _fit(np.column_stack([base_model, x]), y)
            binary = set(np.unique(x)) <= {0.0, 1.0}
            sparse = binary and min(x.sum(), (1 - x).sum()) < MIN_FLAG_COUNT
            by_season = {}
            for s in sorted(set(season)):
                m = season == s
                thin = binary and min(x[m].sum(), (1 - x[m]).sum()) < 5
                if m.sum() < 80 or x[m].std() == 0 or thin:
                    by_season[s] = None
                    continue
                bs, _ = _fit(np.column_stack([base[m], x[m]]), y[m])
                by_season[s] = round(float(bs[3]), 3)
            wf = _walk_forward(base, x, y, season)
            signs = [np.sign(v) for s, v in by_season.items()
                     if v is not None and s in TEST_SEASONS]
            res = {
                "family": next(k for k, v in FEATURE_FAMILIES.items() if f in v),
                "n_flagged": int(x.sum()) if binary else None,
                "too_sparse": bool(sparse),
                "coef": round(float(b[3]), 4), "se": round(float(se[3]), 4),
                "p": round(_pval(b[3], se[3]), 4),
                "coef_per_sd": round(float(b[3] * x.std()), 4),
                "p_vs_model_only": round(_pval(bm[2], sem[2]), 4),
                "coef_by_season": by_season,
                "same_sign_all_test_seasons": bool(
                    len(signs) == len(TEST_SEASONS) and abs(sum(signs)) == len(signs)),
                "test_seasons_with_sign_of_pooled": int(sum(
                    s == np.sign(b[3]) for s in signs)),
                "test_seasons_estimable": len(signs),
                **wf,
            }
            res["worst_season_oos"] = (max(wf["oos_by_season"].items(), key=lambda kv: kv[1])
                                       if wf["oos_by_season"] else None)
            report["tests"][oname]["features"][f] = res
            if not sparse:
                flat.append((oname, f, res["p"]))
        # joint family models
        report["family_joint"][oname] = {}
        for fam, cols in FAMILY_SETS.items():
            wf = _walk_forward(base, t[cols].to_numpy(float), y, season)
            report["family_joint"][oname][fam] = {"features": cols, **wf}
        wf = _walk_forward(base, t[[c for v in FAMILY_SETS.values() for c in v]].to_numpy(float),
                           y, season)
        report["family_joint"][oname]["all_families"] = wf
        report["buckets"][oname] = {f: _buckets(t, f, ycol, mcol, kcol) for f in ALL_FEATURES}

    # multiple testing
    pv = [p for _, _, p in flat]
    keep = _bh(pv, 0.10)
    for (o, f, _), k in zip(flat, keep):
        report["tests"][o]["features"][f]["bh_fdr10_pass"] = bool(k)
    n05 = int(sum(p < 0.05 for p in pv))
    oos_better = [(o, f) for o, f, _ in flat
                  if report["tests"][o]["features"][f]["oos"]["hi"] < 0]
    report["multiple_testing"] = {
        "tests": len(pv), "too_sparse_to_test": sorted({
            f"{o}:{f}" for o in outcomes for f in ALL_FEATURES
            if report["tests"][o]["features"][f]["too_sparse"]}),
        "p_below_0.05": n05,
        "expected_by_chance_at_0.05": round(0.05 * len(pv), 1),
        "p_below_0.01": int(sum(p < 0.01 for p in pv)),
        "min_p": round(float(min(pv)), 4),
        "bonferroni_threshold": round(0.05 / len(pv), 5),
        "bh_fdr10_survivors": [(o, f) for (o, f, _), k in zip(flat, keep) if k],
        "oos_interval_entirely_better": oos_better,
        "note": "features overlap heavily, so the effective number of independent "
                "tests is smaller than the count; chance expectation is a guide only",
    }

    # print the tables the owner will read
    for oname in outcomes:
        feats = report["tests"][oname]["features"]
        print(f"\n== [{kind}] {oname}: outcome ~ logit(market) + logit(model) + feature "
              f"(n={report['tests'][oname]['n']}, base {report['tests'][oname]['base']})")
        rows = [{"feature": f, "n1": r["n_flagged"], "coef": r["coef"], "se": r["se"], "p": r["p"],
                 "p_model_only": r["p_vs_model_only"],
                 "oos_dLL": r["oos"]["diff"], "lo": r["oos"]["lo"], "hi": r["oos"]["hi"],
                 "sign_ok": f"{r['test_seasons_with_sign_of_pooled']}/{r['test_seasons_estimable']}",
                 "worst": f"{r['worst_season_oos'][0]} {r['worst_season_oos'][1]:+.4f}"
                          if r["worst_season_oos"] else ""}
                for f, r in feats.items() if not r["too_sparse"]]
        print(pd.DataFrame(rows).sort_values("p").to_string(index=False))
        print(" family joint OOS:", {k: (v["oos"], v["oos_by_season"])
                                     for k, v in report["family_joint"][oname].items()})
    print("\nmultiple testing:", json.dumps(report["multiple_testing"], indent=1))

    return report


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("fetch", "all"):
        fetch(refresh_current="--refresh-current" in sys.argv)
    if cmd in ("features", "all"):
        features()
    if cmd in ("analyse", "all"):
        analyse()
