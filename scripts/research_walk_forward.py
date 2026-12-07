"""Research harness: weekly-refit walk-forward, scored on probabilities.

Why. Every validation so far trains ONCE per season (cutoff 40 weeks before the
season ends) and prices the whole season from frozen ratings and frozen team
stats, then judges ideas on ~62 bets of profit. Live refits every hour. This
harness refits before every gameweek, as live does, and scores every match
(~1,500) on log loss, Brier and RPS against the market, so a model idea can be
judged with real statistical power before any betting simulation.

  build   refit before each gameweek block, store every layer per match
          (resumable: checkpoints to data/diagnostics/wf_layers.pkl)
  run     score the layers: model vs market, weekly refit vs frozen season,
          draw calibration by bucket, and whether the model adds information
          to the market price

Nothing here touches the live model, the portfolios or their settings.

Usage:
  .venv/bin/python scripts/research_walk_forward.py build
  .venv/bin/python scripts/research_walk_forward.py run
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

import data as D  # noqa: E402
import models as m  # noqa: E402

DIAG = ROOT / "data" / "diagnostics"
LAYERS = DIAG / "wf_layers.pkl"
FROZEN = DIAG / "draw_fix_layers.pkl"     # per-season frozen refits (17 Oct study)
# Both pickles are written by our own research scripts on this machine; they are
# never downloaded, so loading them is safe.
FIRST_TEST_SEASON = "2022-23"             # 2021-22 is training only
HEADLINE_FROM = "2023-24"                 # 2022-23 trains on one season: warm-up
EPS = 1e-6


# ── data ─────────────────────────────────────────────────────────────────────
def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    # Read the CSVs already on disk; the live loader deletes and re-downloads.
    D._LIVE_SEASONS = type(D._LIVE_SEASONS)()
    df = D.load_data().sort_values("Date").reset_index(drop=True)
    return df, D.add_rolling_features(df)


def gameweek_blocks(dates: list[pd.Timestamp]) -> list[list[pd.Timestamp]]:
    """Consecutive match days form one block; a 2-day gap or a 4-day span ends it."""
    blocks: list[list[pd.Timestamp]] = []
    for d in sorted(dates):
        if (blocks and (d - blocks[-1][-1]).days < 2
                and (d - blocks[-1][0]).days <= 4):
            blocks[-1].append(d)
        else:
            blocks.append([d])
    return blocks


# ── build ────────────────────────────────────────────────────────────────────
def price_block(train_df, train_ft, block_df) -> list[dict]:
    """Every layer of the live ensemble for one block, trained strictly before it."""
    names = sorted(set(block_df["HomeTeam"]) | set(block_df["AwayTeam"]))
    dc_r = m.seed_promoted_teams(m.compute_dixon_coles_ratings(train_df), names)
    ddc_r = m.seed_promoted_teams(m.compute_draw_dc_ratings(train_df), names)
    xgb_m, fc = m.train_xgb(train_ft)
    dxgb_m, dfc = m.train_draw_xgb(train_ft)
    elo = D.get_current_elo(train_df, entry_offsets=m.promoted_elo_offsets(names))
    cur = train_df[train_df["Season"] == block_df["Season"].iloc[0]]
    elo = m.seed_promoted_elo(elo, names, active=set(cur["HomeTeam"]))

    rows = []
    for _, r in block_df.iterrows():
        h, a = r["HomeTeam"], r["AwayTeam"]
        hs = D.get_current_stats(train_df, h, elo_dict=elo)
        as_ = D.get_current_stats(train_df, a, elo_dict=elo)
        dc = m.predict_dixon_coles(h, a, dc_r)
        xg = m.predict_xgb(xgb_m, fc, hs, as_)
        db = m.blend_dc(dc, xg)
        dx = m.predict_draw_xgb(dxgb_m, dfc, hs, as_)
        fin = m.blend_draw_specialist(db, ddc_r, dx, h, a)
        rows.append({
            "Date": r["Date"], "Season": r["Season"], "Home": h, "Away": a,
            "FTR": r["FTR"], "goals": int(r["FTHG"]) + int(r["FTAG"]),
            "dc_h": dc["home_win"], "dc_d": dc["draw"], "dc_a": dc["away_win"],
            "xgb_h": xg["home_win"] if xg else np.nan,
            "xgb_d": xg["draw"] if xg else np.nan,
            "xgb_a": xg["away_win"] if xg else np.nan,
            "db_h": db["home_win"], "db_d": db["draw"], "db_a": db["away_win"],
            "ddc3": m.predict_dixon_coles(h, a, ddc_r)["draw"], "dxgb": dx,
            "fin_h": fin["home_win"], "fin_d": fin["draw"], "fin_a": fin["away_win"],
            "p_over25": dc.get("over_25", np.nan),
            "n_train": len(train_df),
        })
    return rows


def build() -> None:
    df, ftr = load()
    test = df[df["Season"].astype(str) >= FIRST_TEST_SEASON]
    blocks = gameweek_blocks(list(test["Date"].unique()))
    done: dict = pickle.loads(LAYERS.read_bytes()) if LAYERS.exists() else {}
    print(f"{len(blocks)} gameweek blocks, {len(test)} matches, "
          f"{len(done)} blocks already built", flush=True)
    t0 = time.time()
    for i, block in enumerate(blocks):
        key = block[0]
        if key in done:
            continue
        train_df = df[df["Date"] < key]
        train_ft = ftr[ftr["Date"] < key]
        block_df = df[df["Date"].isin(block)]
        done[key] = price_block(train_df, train_ft, block_df)
        if (i + 1) % 10 == 0 or i == len(blocks) - 1:
            LAYERS.write_bytes(pickle.dumps(done))
            print(f"  block {i + 1}/{len(blocks)} {key.date()} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    LAYERS.write_bytes(pickle.dumps(done))
    print(f"Written {LAYERS}")


# ── scoring ──────────────────────────────────────────────────────────────────
def raw_odds() -> pd.DataFrame:
    """Every odds column straight from the season CSVs.

    `data.load_data` keeps only the plain columns (PSH, AvgH, P>2.5 ...), which
    football-data collects on Friday or Tuesday afternoon: they are EARLY
    prices. The true closing prices carry a C (PSCH, BFECH, AvgCH, PC>2.5 ...)
    and are not loaded by the app, so read them here.
    """
    frames = []
    for path in sorted((ROOT / "data").glob("20[0-9][0-9][0-9][0-9].csv")):
        try:
            raw = pd.read_csv(path, encoding="utf-8-sig")   # files carry a BOM
        except UnicodeDecodeError:
            raw = pd.read_csv(path, encoding="latin-1")
        raw.columns = [str(c).lstrip("\ufeff").replace("ï»¿", "") for c in raw.columns]
        raw = raw[raw["Div"] == "E0"].copy()
        raw["Date"] = pd.to_datetime(raw["Date"], dayfirst=True, errors="coerce")
        cols = [c for c in raw.columns
                if c.startswith(("PS", "PC", "P>", "P<", "BFE", "Avg", "Max"))]
        frames.append(raw[["Date", "HomeTeam", "AwayTeam"] + cols])
    out = pd.concat(frames, ignore_index=True).rename(
        columns={"HomeTeam": "Home", "AwayTeam": "Away"})
    return out.dropna(subset=["Date"])


_CHAINS = {
    # sharpest first; "close" is the honest benchmark for information tests,
    # "early" is roughly the price the runner can actually bet at.
    "close": [("pinnacle_close", ["PSCH", "PSCD", "PSCA"]),
              ("betfair_close", ["BFECH", "BFECD", "BFECA"]),
              ("avg_close", ["AvgCH", "AvgCD", "AvgCA"])],
    "early": [("pinnacle_early", ["PSH", "PSD", "PSA"]),
              ("betfair_early", ["BFEH", "BFED", "BFEA"]),
              ("avg_early", ["AvgH", "AvgD", "AvgA"])],
}
_OU_CHAINS = {
    "close": [("pinnacle_close", ["PC>2.5", "PC<2.5"]),
              ("betfair_close", ["BFEC>2.5", "BFEC<2.5"]),
              ("avg_close", ["AvgC>2.5", "AvgC<2.5"])],
    "early": [("pinnacle_early", ["P>2.5", "P<2.5"]),
              ("avg_early", ["Avg>2.5", "Avg<2.5"])],
}


def _devig(raw: pd.DataFrame, chain, names: list[str], src_col: str) -> pd.DataFrame:
    out = raw[["Date", "Home", "Away"]].copy()
    for n in names:
        out[n] = np.nan
    out[src_col] = None
    for src, cols in chain:
        if not all(c in raw.columns for c in cols):
            continue
        o = raw[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        ok = np.isfinite(o).all(1) & (o > 1).all(1) & out[src_col].isna().to_numpy()
        inv = 1 / o[ok]
        out.loc[ok, names] = inv / inv.sum(1, keepdims=True)
        out.loc[ok, src_col] = src
    return out


def market_probs(df: pd.DataFrame | None = None, kind: str = "close") -> pd.DataFrame:
    """Margin-free market H/D/A (mk_h, mk_d, mk_a, mk_src) and over/under 2.5
    (mk_o25, mk_u25, mk_ou_src) per match, from the sharpest price available.

    kind="close" uses true closing prices; kind="early" the Friday/Tuesday
    collection. `df` is accepted for backward compatibility and ignored.
    """
    raw = raw_odds()
    out = _devig(raw, _CHAINS[kind], ["mk_h", "mk_d", "mk_a"], "mk_src")
    ou = _devig(raw, _OU_CHAINS[kind], ["mk_o25", "mk_u25"], "mk_ou_src")
    return out.merge(ou, on=["Date", "Home", "Away"])


def _scores(p: np.ndarray, y: np.ndarray) -> dict:
    """p, y: (n, 3) in H, D, A order. Lower is better for all three."""
    p = np.clip(p, EPS, 1)
    p = p / p.sum(1, keepdims=True)
    ll = -np.log((p * y).sum(1))
    brier = ((p - y) ** 2).sum(1)
    cp, cy = np.cumsum(p, 1)[:, :2], np.cumsum(y, 1)[:, :2]
    rps = ((cp - cy) ** 2).sum(1) / 2
    return {"logloss": ll, "brier": brier, "rps": rps}


def _boot_diff(a: np.ndarray, b: np.ndarray, n: int = 4000, seed: int = 7) -> dict:
    """Mean of (a - b) with a paired bootstrap 95% interval. Negative: a better."""
    d = a - b
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return {"diff": round(float(d.mean()), 5),
            "lo": round(float(np.percentile(means, 2.5)), 5),
            "hi": round(float(np.percentile(means, 97.5)), 5)}


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _adds_info(model_d, market_d, y_d) -> dict:
    """Logistic fit of draw on logit(market) + logit(model). A model coefficient
    clearly above zero means the model knows something the price does not."""
    X = np.column_stack([np.ones(len(y_d)), _logit(market_d), _logit(model_d)])
    beta = np.zeros(3)
    for _ in range(50):                      # Newton steps; no statsmodels in .venv
        mu = 1 / (1 + np.exp(-X @ beta))
        hess = X.T @ (X * (mu * (1 - mu))[:, None])
        step = np.linalg.solve(hess, X.T @ (y_d - mu))
        beta += step
        if np.abs(step).max() < 1e-9:
            break
    se = np.sqrt(np.diag(np.linalg.inv(hess)))
    z = beta[2] / se[2]
    from math import erfc, sqrt
    return {"coef_market": round(float(beta[1]), 3),
            "coef_model": round(float(beta[2]), 3),
            "se_model": round(float(se[2]), 3),
            "p_model": round(float(erfc(abs(z) / sqrt(2))), 4), "n": int(len(y_d))}


def run() -> None:
    df, _ = load()
    done = pickle.loads(LAYERS.read_bytes())
    lay = pd.DataFrame([r for rows in done.values() for r in rows])
    lay = lay.merge(market_probs(df), on=["Date", "Home", "Away"], how="left")
    lay["Season"] = lay["Season"].astype(str)
    y = np.column_stack([(lay["FTR"] == k).astype(float) for k in "HDA"])
    has_mk = lay["mk_d"].notna().to_numpy()
    head = (lay["Season"] >= HEADLINE_FROM).to_numpy()

    report: dict = {"run_at": datetime.now().isoformat(timespec="seconds"),
                    "matches": int(len(lay)), "blocks": len(done),
                    "market_source": lay["mk_src"].value_counts(dropna=False).to_dict()}
    sets = {"dixon_coles": ["dc_h", "dc_d", "dc_a"],
            "dc_plus_xgb": ["db_h", "db_d", "db_a"],
            "live_ensemble": ["fin_h", "fin_d", "fin_a"],
            "market": ["mk_h", "mk_d", "mk_a"]}
    sc = {k: _scores(lay[c].to_numpy(float), y) for k, c in sets.items()}

    # 1. headline table: every model on the same matches as the market
    print(f"\n1. Three-way scores, weekly refit, {HEADLINE_FROM} on (lower is better)")
    table = {}
    for label, mask in [("all", head & has_mk)] + [
            (s, (lay["Season"] == s).to_numpy() & has_mk)
            for s in sorted(lay["Season"].unique())]:
        if mask.sum() == 0:
            continue
        table[label] = {"n": int(mask.sum()), **{
            k: {met: round(float(v[met][mask].mean()), 4) for met in v}
            for k, v in sc.items()}}
        print(f"  {label:8s} n={mask.sum():4d}  " + "  ".join(
            f"{k} {table[label][k]['logloss']:.4f}" for k in sets))
    report["scores"] = table
    mask = head & has_mk
    report["vs_market_logloss"] = {
        k: _boot_diff(sc[k]["logloss"][mask], sc["market"]["logloss"][mask])
        for k in ("dixon_coles", "dc_plus_xgb", "live_ensemble")}
    report["ensemble_vs_dc_logloss"] = _boot_diff(
        sc["live_ensemble"]["logloss"][mask], sc["dixon_coles"]["logloss"][mask])
    print("  model minus market, log loss (95% interval):", report["vs_market_logloss"])
    print("  live ensemble minus plain DC:", report["ensemble_vs_dc_logloss"])

    # 2. draws: level, binary log loss, calibration by raw-probability bucket
    yd = y[:, 1]

    def bll(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return -(yd * np.log(p) + (1 - yd) * np.log(1 - p))

    fd, md_ = lay["fin_d"].to_numpy(float), lay["mk_d"].to_numpy(float)
    report["draws"] = {
        "n": int(mask.sum()), "actual_rate": round(float(yd[mask].mean()), 4),
        "mean_live": round(float(fd[mask].mean()), 4),
        "mean_dc": round(float(lay["dc_d"][mask].mean()), 4),
        "mean_market": round(float(md_[mask].mean()), 4),
        "logloss_live": round(float(bll(fd)[mask].mean()), 4),
        "logloss_dc": round(float(bll(lay["dc_d"].to_numpy(float))[mask].mean()), 4),
        "logloss_market": round(float(bll(md_)[mask].mean()), 4),
        "live_vs_market": _boot_diff(bll(fd)[mask], bll(md_)[mask]),
    }
    print("\n2. Draws:", json.dumps(report["draws"]))
    edges = [0, 0.22, 0.26, 0.30, 0.34, 1.0]
    buckets = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = mask & (fd >= lo) & (fd < hi)
        if b.sum() == 0:
            continue
        rate = yd[b].mean()
        buckets.append({"bucket": f"{lo:.2f}-{hi:.2f}", "n": int(b.sum()),
                        "model": round(float(fd[b].mean()), 3),
                        "market": round(float(md_[b].mean()), 3),
                        "actual": round(float(rate), 3),
                        "actual_se": round(float(np.sqrt(rate * (1 - rate) / b.sum())), 3)})
    report["draw_buckets"] = buckets
    print(pd.DataFrame(buckets).to_string(index=False))

    # 3. does the model add information to the market price on draws?
    report["adds_info"] = {
        "live_ensemble": _adds_info(fd[mask], md_[mask], yd[mask]),
        "dixon_coles": _adds_info(lay["dc_d"].to_numpy(float)[mask], md_[mask], yd[mask]),
    }
    print("\n3. Draw outcome ~ logit(market) + logit(model):", report["adds_info"])

    # 4. weekly refit vs the frozen per-season refit used by past validations
    if FROZEN.exists():
        fz = pd.concat(pickle.loads(FROZEN.read_bytes()).values())
        spec = 0.5 * fz["ddc3"] + 0.5 * fz["dxgb"]
        fz["frozen_d"] = 0.65 * fz["db_d"] + 0.35 * spec
        j = lay.merge(fz[["Date", "Home", "Away", "frozen_d"]], on=["Date", "Home", "Away"])
        j = j[j["mk_d"].notna()]
        yj = (j["FTR"] == "D").to_numpy(float)

        def b2(p):
            p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
            return -(yj * np.log(p) + (1 - yj) * np.log(1 - p))

        wk, fr = j["fin_d"].to_numpy(float), j["frozen_d"].to_numpy(float)
        zone_w, zone_f = wk >= 0.30, fr >= 0.30
        report["weekly_vs_frozen"] = {
            "n": int(len(j)),
            "draw_logloss_weekly": round(float(b2(wk).mean()), 4),
            "draw_logloss_frozen": round(float(b2(fr).mean()), 4),
            "draw_logloss_market": round(float(b2(j["mk_d"]).mean()), 4),
            "weekly_minus_frozen": _boot_diff(b2(wk), b2(fr)),
            "bet_zone_weekly": {"n": int(zone_w.sum()),
                                "model": round(float(wk[zone_w].mean()), 3),
                                "market": round(float(j["mk_d"][zone_w].mean()), 3),
                                "actual": round(float(yj[zone_w].mean()), 3)},
            "bet_zone_frozen": {"n": int(zone_f.sum()),
                                "model": round(float(fr[zone_f].mean()), 3),
                                "market": round(float(j["mk_d"][zone_f].mean()), 3),
                                "actual": round(float(yj[zone_f].mean()), 3)},
            "same_zone_share": round(float((zone_w & zone_f).sum()
                                           / max((zone_w | zone_f).sum(), 1)), 3),
        }
        print("\n4. Weekly refit vs frozen season:", json.dumps(report["weekly_vs_frozen"], indent=1))

    # 5. under 2.5 (the other live market), against the closing total price
    j = lay.dropna(subset=["mk_u25", "p_over25"])
    j = j[j["Season"] >= HEADLINE_FROM]
    if len(j):
        mk_u = j["mk_u25"].to_numpy(float)
        mo_u = 1 - j["p_over25"].to_numpy(float)
        yu = (j["goals"] <= 2).to_numpy(float)

        def b3(p):
            p = np.clip(p, 1e-4, 1 - 1e-4)
            return -(yu * np.log(p) + (1 - yu) * np.log(1 - p))

        report["under25"] = {"n": int(len(j)), "actual": round(float(yu.mean()), 4),
                             "mean_model": round(float(mo_u.mean()), 4),
                             "mean_market": round(float(mk_u.mean()), 4),
                             "logloss_model": round(float(b3(mo_u).mean()), 4),
                             "logloss_market": round(float(b3(mk_u).mean()), 4),
                             "model_vs_market": _boot_diff(b3(mo_u), b3(mk_u)),
                             "adds_info": _adds_info(mo_u, mk_u, yu),
                             "source": j["mk_ou_src"].value_counts().to_dict()}
        print("\n5. Under 2.5:", json.dumps(report["under25"]))

    # 6. the same information test against the EARLY price (what we can bet at)
    early = market_probs(kind="early").rename(columns={"mk_d": "mke_d", "mk_u25": "mke_u25"})
    j = lay.merge(early[["Date", "Home", "Away", "mke_d", "mke_u25"]],
                  on=["Date", "Home", "Away"], how="left")
    j = j[(j["Season"] >= HEADLINE_FROM) & j["mke_d"].notna() & j["mk_d"].notna()]
    yj = (j["FTR"] == "D").to_numpy(float)
    report["draws_vs_early_price"] = {
        "n": int(len(j)),
        "mean_early": round(float(j["mke_d"].mean()), 4),
        "mean_close": round(float(j["mk_d"].mean()), 4),
        "adds_info_vs_early": _adds_info(j["fin_d"].to_numpy(float),
                                         j["mke_d"].to_numpy(float), yj),
        "adds_info_vs_close": _adds_info(j["fin_d"].to_numpy(float),
                                         j["mk_d"].to_numpy(float), yj),
        "close_vs_early": _adds_info(j["mk_d"].to_numpy(float),
                                     j["mke_d"].to_numpy(float), yj),
    }
    print("\n6. Draws, early vs closing price:", json.dumps(report["draws_vs_early_price"]))

    out = DIAG / f"walk_forward_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=1, default=str))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    {"build": build, "run": run}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
