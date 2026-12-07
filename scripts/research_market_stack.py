"""Research: does the model know anything the EARLY market price does not?

Question A. Stack the early (Friday/Tuesday) market draw price with the model's
own layers. Does the stack beat the early market alone on draw log loss, and
does (model minus early market) predict where the CLOSING price moves?
Question B. Does any of it turn into flat-stake betting value at prices we
could have taken (early best-of-panel MaxD / Max<2.5), out of sample, and how
does that compare with the live selection rule?

Design
  * Input: data/diagnostics/wf_layers.pkl (every match priced by models refit
    strictly before its gameweek) plus raw football-data odds columns.
  * Walk-forward by season, expanding window: fit on seasons strictly before
    the test season. Test seasons 2023-24 .. 2026-27; 2022-23 is fit-only.
  * Stack = penalised logistic regression. The market logit coefficient is
    shrunk toward 1 and the (standardised) model-layer coefficients toward 0,
    so with no signal the stack collapses to the market price. Ridge strength
    is fixed in advance (LAM); neighbours are reported, never selected.
  * Line-movement test: OLS of logit(close) - logit(early) on
    logit(model) - logit(early), HC1 standard errors, same price source at
    both ends. A second, cleaner form regresses the move on logit(model) and
    logit(early) separately, which removes the mechanical correlation that
    noise in the early price creates.
  * Betting: flat 1 unit at early Max prices, bootstrap 95% intervals, per
    season, closing-line value against Pinnacle close (fallback Betfair
    Exchange close, then panel average close).

Nothing here touches the live model, the portfolios or their settings. No
Dixon-Coles or XGBoost refits; a few seconds of CPU.

Usage:
  .venv/bin/python scripts/research_market_stack.py
Output:
  data/diagnostics/market_stack_<timestamp>.json
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from datetime import datetime
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import research_walk_forward as W  # noqa: E402  (helpers only; no load_data call)

TEST_SEASONS = ["2023-24", "2024-25", "2025-26", "2026-27"]
LAM = 10.0                       # ridge strength, fixed before looking at results
LAM_NEIGHBOURS = [1.0, 10.0, 100.0]
STACK_T_GRID = [0.0, 0.02, 0.05, 0.08, 0.12]
N_BOOT = 4000
KEY = ["Date", "Home", "Away"]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def expit(z):
    return 1 / (1 + np.exp(-z))


def bll(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# ── data ─────────────────────────────────────────────────────────────────────
def first_valid(df: pd.DataFrame, chain: list[tuple[str, str]]):
    """First finite price > 1 along a chain of (label, column)."""
    val = pd.Series(np.nan, index=df.index)
    src = pd.Series([None] * len(df), index=df.index, dtype=object)
    for label, col in chain:
        if col not in df.columns:
            continue
        o = pd.to_numeric(df[col], errors="coerce")
        ok = val.isna() & o.notna() & (o > 1)
        val[ok] = o[ok]
        src[ok] = label
    return val, src


def load() -> pd.DataFrame:
    done = pickle.loads(W.LAYERS.read_bytes())      # our own file, safe to load
    lay = pd.DataFrame([r for rows in done.values() for r in rows])
    lay["Season"] = lay["Season"].astype(str)
    early = W.market_probs(kind="early").rename(columns={
        "mk_d": "e_d", "mk_src": "e_src", "mk_u25": "e_u", "mk_ou_src": "e_ou_src"})
    close = W.market_probs(kind="close").rename(columns={
        "mk_d": "c_d", "mk_src": "c_src", "mk_u25": "c_u", "mk_ou_src": "c_ou_src"})
    lay = lay.merge(early[KEY + ["e_d", "e_src", "e_u", "e_ou_src"]], on=KEY, how="left")
    lay = lay.merge(close[KEY + ["c_d", "c_src", "c_u", "c_ou_src"]], on=KEY, how="left")
    lay = lay.merge(W.raw_odds(), on=KEY, how="left")
    assert len(lay) == 1620 or lay[KEY].duplicated().sum() == 0

    # Same-book de-vigged pairs for the line-movement test.
    raw = lay
    for tag, e_cols, c_cols in [("ps", ["PSH", "PSD", "PSA"], ["PSCH", "PSCD", "PSCA"]),
                                ("bf", ["BFEH", "BFED", "BFEA"], ["BFECH", "BFECD", "BFECA"]),
                                ("avg", ["AvgH", "AvgD", "AvgA"], ["AvgCH", "AvgCD", "AvgCA"])]:
        for side, cols in (("e", e_cols), ("c", c_cols)):
            o = raw[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            inv = 1 / o
            lay[f"{tag}_{side}_d"] = inv[:, 1] / inv.sum(1)
    for tag, e_cols, c_cols in [("ps", ["P>2.5", "P<2.5"], ["PC>2.5", "PC<2.5"]),
                                ("bf", ["BFE>2.5", "BFE<2.5"], ["BFEC>2.5", "BFEC<2.5"]),
                                ("avg", ["Avg>2.5", "Avg<2.5"], ["AvgC>2.5", "AvgC<2.5"])]:
        for side, cols in (("e", e_cols), ("c", c_cols)):
            o = raw[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            inv = 1 / o
            lay[f"{tag}_{side}_u"] = inv[:, 1] / inv.sum(1)

    lay["y_d"] = (lay["FTR"] == "D").astype(float)
    lay["y_u"] = (lay["goals"] <= 2).astype(float)
    lay["mod_u"] = 1 - lay["p_over25"]
    # prices: reference (sharp early, used by the live EV gate), taken (Max), close
    lay["ref_d"], lay["ref_d_src"] = first_valid(lay, [
        ("pinnacle_early", "PSD"), ("betfair_early", "BFED"), ("avg_early", "AvgD")])
    lay["ref_u"], lay["ref_u_src"] = first_valid(lay, [
        ("pinnacle_early", "P<2.5"), ("betfair_early", "BFE<2.5"), ("avg_early", "Avg<2.5")])
    lay["cl_d"], lay["cl_d_src"] = first_valid(lay, [
        ("pinnacle_close", "PSCD"), ("betfair_close", "BFECD"), ("avg_close", "AvgCD")])
    lay["cl_u"], lay["cl_u_src"] = first_valid(lay, [
        ("pinnacle_close", "PC<2.5"), ("betfair_close", "BFEC<2.5"), ("avg_close", "AvgC<2.5")])
    lay["max_d"] = pd.to_numeric(lay["MaxD"], errors="coerce")
    lay["max_u"] = pd.to_numeric(lay["Max<2.5"], errors="coerce")
    return lay.sort_values("Date").reset_index(drop=True)


# ── penalised logistic stack ─────────────────────────────────────────────────
def fit_stack(mk_logit, Z, y, lam):
    """logit p = a + b*mk_logit + Z@g. Penalty lam*((b-1)^2 + |g|^2); a free.
    Z must already be standardised. Returns beta = [a, b, g...]."""
    X = np.column_stack([np.ones(len(y)), mk_logit, Z])
    prior = np.zeros(X.shape[1]); prior[1] = 1.0
    pen = np.full(X.shape[1], lam); pen[0] = 0.0
    beta = prior.copy()
    for _ in range(100):
        mu = expit(X @ beta)
        grad = X.T @ (y - mu) - pen * (beta - prior)
        hess = X.T @ (X * (mu * (1 - mu))[:, None]) + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    return beta


def walk_forward_stack(lay, mk_col, feat_cols, y_col, lam=LAM):
    """Out-of-sample stack probability per test-season match + fold coefficients."""
    out = pd.Series(np.nan, index=lay.index)
    coefs = {}
    for s in TEST_SEASONS:
        tr = (lay["Season"] < s) & lay[mk_col].notna()
        te = (lay["Season"] == s) & lay[mk_col].notna()
        if te.sum() == 0:
            continue
        Ztr = logit(lay.loc[tr, feat_cols].to_numpy(float))
        mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-9
        Zte = (logit(lay.loc[te, feat_cols].to_numpy(float)) - mu) / sd
        beta = fit_stack(logit(lay.loc[tr, mk_col]), (Ztr - mu) / sd,
                         lay.loc[tr, y_col].to_numpy(float), lam)
        X = np.column_stack([np.ones(te.sum()), logit(lay.loc[te, mk_col]), Zte])
        out[te] = expit(X @ beta)
        coefs[s] = {"n_train": int(tr.sum()), "intercept": round(float(beta[0]), 3),
                    "market": round(float(beta[1]), 3),
                    **{c: round(float(b), 3) for c, b in zip(feat_cols, beta[2:])}}
    return out, coefs


def walk_forward_gb(lay, mk_col, feat_cols, y_col):
    """Small gradient-boosted variant: market logit as base margin, shallow trees."""
    import xgboost as xgb
    out = pd.Series(np.nan, index=lay.index)
    for s in TEST_SEASONS:
        tr = (lay["Season"] < s) & lay[mk_col].notna()
        te = (lay["Season"] == s) & lay[mk_col].notna()
        if te.sum() == 0:
            continue
        cols = [mk_col] + feat_cols
        dtr = xgb.DMatrix(lay.loc[tr, cols].to_numpy(float), lay.loc[tr, y_col],
                          base_margin=logit(lay.loc[tr, mk_col]))
        dte = xgb.DMatrix(lay.loc[te, cols].to_numpy(float),
                          base_margin=logit(lay.loc[te, mk_col]))
        bst = xgb.train({"objective": "binary:logistic", "max_depth": 2, "eta": 0.03,
                         "subsample": 0.8, "lambda": 5.0, "min_child_weight": 20,
                         "nthread": 1, "seed": 7}, dtr, num_boost_round=60)
        out[te] = bst.predict(dte)
    return out


def score_table(lay, preds: dict, y_col, base: str):
    """Binary log loss per predictor, pooled and per season, with paired
    bootstrap of (predictor minus base)."""
    cols = list(preds)
    ok = np.ones(len(lay), bool)
    for c in cols:
        ok &= preds[c].notna().to_numpy()
    ok &= lay["Season"].isin(TEST_SEASONS).to_numpy()
    y = lay[y_col].to_numpy(float)
    ll = {c: bll(preds[c].to_numpy(float), y) for c in cols}
    res = {}
    for label, mask in [("pooled", ok)] + [
            (s, ok & (lay["Season"] == s).to_numpy()) for s in TEST_SEASONS]:
        if mask.sum() == 0:
            continue
        res[label] = {"n": int(mask.sum()),
                      "actual_rate": round(float(y[mask].mean()), 4),
                      "logloss": {c: round(float(ll[c][mask].mean()), 5) for c in cols},
                      "mean_prob": {c: round(float(preds[c][mask].mean()), 4) for c in cols},
                      f"minus_{base}": {c: W._boot_diff(ll[c][mask], ll[base][mask], n=N_BOOT)
                                        for c in cols if c != base}}
    return res


# ── line movement ────────────────────────────────────────────────────────────
def ols(X, y):
    """OLS with HC1 standard errors. X includes the constant."""
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y
    e = y - X @ b
    cov = xtx_inv @ (X.T @ (X * (e ** 2)[:, None])) @ xtx_inv * n / (n - k)
    se = np.sqrt(np.diag(cov))
    r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return b, se, r2


def _p(z):
    return round(float(erfc(abs(z) / sqrt(2))), 4)


def move_test(lay, signal: pd.Series, e_col, c_col, mask):
    """Does logit(signal) - logit(early) predict logit(close) - logit(early)?"""
    m = mask & signal.notna() & lay[e_col].notna() & lay[c_col].notna()
    if m.sum() < 30:
        return None
    e, c, s = logit(lay.loc[m, e_col]), logit(lay.loc[m, c_col]), logit(signal[m])
    mv = c - e
    b, se, r2 = ols(np.column_stack([np.ones(m.sum()), s - e]), mv)
    b2, se2, r22 = ols(np.column_stack([np.ones(m.sum()), s, e]), mv)
    b0, se0, r20 = ols(np.column_stack([np.ones(m.sum()), e]), mv)
    return {"n": int(m.sum()), "sd_move_logit": round(float(mv.std()), 4),
            "mean_move_logit": round(float(mv.mean()), 4),
            "slope_gap": round(float(b[1]), 4), "se": round(float(se[1]), 4),
            "p": _p(b[1] / se[1]), "r2": round(float(r2), 4),
            "clean_slope_model": round(float(b2[1]), 4),
            "clean_se": round(float(se2[1]), 4), "clean_p": _p(b2[1] / se2[1]),
            "clean_partial_r2": round(float(r22 - r20), 4),
            "r2_early_only": round(float(r20), 4)}


def move_block(lay, signals: dict, suffix: str):
    """Per book (same source both ends), pooled over test seasons and per season."""
    test = lay["Season"].isin(TEST_SEASONS)
    out = {}
    for book in ("ps", "bf", "avg"):
        e_col, c_col = f"{book}_e_{suffix}", f"{book}_c_{suffix}"
        out[book] = {}
        for name, sig in signals.items():
            out[book][name] = {"pooled": move_test(lay, sig, e_col, c_col, test)}
            for s in TEST_SEASONS:
                out[book][name][s] = move_test(lay, sig, e_col, c_col, lay["Season"] == s)
    return out


def move_oos_r2(lay, signal, e_col, c_col):
    """Walk-forward: slope fitted on earlier test seasons, R2 on the next one
    measured against predicting zero move."""
    res = {}
    for s in TEST_SEASONS[1:]:
        ok = signal.notna() & lay[e_col].notna() & lay[c_col].notna()
        tr = ok & lay["Season"].isin(TEST_SEASONS) & (lay["Season"] < s)
        te = ok & (lay["Season"] == s)
        if tr.sum() < 100 or te.sum() < 30:
            continue
        g = lambda m: logit(signal[m]) - logit(lay.loc[m, e_col])       # noqa: E731
        mv = lambda m: logit(lay.loc[m, c_col]) - logit(lay.loc[m, e_col])  # noqa: E731
        b, _, _ = ols(np.column_stack([np.ones(tr.sum()), g(tr)]), mv(tr))
        pred = b[0] + b[1] * g(te)
        res[s] = {"n": int(te.sum()), "slope_used": round(float(b[1]), 4),
                  "oos_r2_vs_zero": round(float(1 - ((mv(te) - pred) ** 2).sum()
                                                 / (mv(te) ** 2).sum()), 4)}
    return res


# ── betting ──────────────────────────────────────────────────────────────────
def bet_stats(lay, mask, odds_col, y_col, close_col, close_src_col, teams=True):
    fair_e, fair_c = ("e_d", "c_d") if y_col == "y_d" else ("e_u", "c_u")
    """Flat 1-unit bets on rows in mask at odds_col."""
    m = np.asarray(mask, bool) & lay[odds_col].notna().to_numpy()
    rng = np.random.default_rng(7)

    def one(mm):
        n = int(mm.sum())
        if n == 0:
            return {"n": 0}
        o = lay.loc[mm, odds_col].to_numpy(float)
        y = lay.loc[mm, y_col].to_numpy(float)
        pnl = y * o - 1
        bs = pnl[rng.integers(0, n, (N_BOOT, n))].mean(1) if n > 1 else np.array([pnl[0]])
        cl = lay.loc[mm, close_col].to_numpy(float)
        clv = o / cl - 1
        return {"n": n, "hit": round(float(y.mean()), 4),
                "avg_odds": round(float(o.mean()), 3),
                "roi": round(float(pnl.mean()), 4),
                "roi_lo": round(float(np.percentile(bs, 2.5)), 4),
                "roi_hi": round(float(np.percentile(bs, 97.5)), 4),
                "units": round(float(pnl.sum()), 2),
                "hits": int(y.sum()),
                "exp_hits_early_mkt": round(float(lay.loc[mm, fair_e].sum()), 1),
                "exp_hits_close_mkt": round(float(lay.loc[mm, fair_c].sum()), 1),
                "hit_z_vs_early_mkt": round(float(
                    (y.sum() - lay.loc[mm, fair_e].sum())
                    / np.sqrt((lay.loc[mm, fair_e] * (1 - lay.loc[mm, fair_e])).sum())), 2),
                "clv_mean": round(float(np.nanmean(clv)), 4),
                "clv_median": round(float(np.nanmedian(clv)), 4),
                "beat_close": round(float(np.nanmean(clv > 0)), 3),
                "clv_src": lay.loc[mm, close_src_col].value_counts().to_dict()}

    test = lay["Season"].isin(TEST_SEASONS).to_numpy()
    res = {"pooled": one(m & test)}
    for s in TEST_SEASONS:
        res[s] = one(m & (lay["Season"] == s).to_numpy())
    seas = {s: res[s]["roi"] for s in TEST_SEASONS if res[s]["n"] > 0}
    if seas:
        w = min(seas, key=seas.get)
        res["worst_season"] = {"season": w, "roi": seas[w], "n": res[w]["n"]}
    if teams and res["pooled"]["n"] > 0:
        sub = lay[m & test]
        cnt = pd.concat([sub["Home"], sub["Away"]]).value_counts()
        res["top_clubs"] = {k: int(v) for k, v in cnt.head(6).items()}
        res["top3_club_share_of_bets"] = round(
            float(sub[["Home", "Away"]].isin(cnt.head(3).index).any(axis=1).mean()), 3)
    return res


def line(tag, r):
    p = r["pooled"]
    if p["n"] == 0:
        print(f"  {tag:34s} no bets"); return
    w = r.get("worst_season", {})
    per = " ".join(f"{s[2:]}:{r[s]['roi']:+.3f}({r[s]['n']})" if r[s]["n"] else f"{s[2:]}:none"
                   for s in TEST_SEASONS)
    print(f"  {tag:34s} n={p['n']:4d} hit={p['hit']:.3f} odds={p['avg_odds']:.2f} "
          f"ROI={p['roi']:+.3f} [{p['roi_lo']:+.3f},{p['roi_hi']:+.3f}] "
          f"CLV={p['clv_mean']:+.3f} hits {p['hits']} vs early-mkt {p['exp_hits_early_mkt']} "
          f"(z {p['hit_z_vs_early_mkt']}) units {p['units']:+.1f} | {per} | worst {w.get('season')} {w.get('roi')}")


def adaptive_threshold(lay, ev: pd.Series, odds_col, y_col, grid, min_bets=40):
    """For each test season after the first, the threshold with the best pooled
    flat ROI on EARLIER test seasons (stack predictions there are already out
    of sample). First test season uses the pre-declared middle of the grid."""
    chosen, mask = {}, np.zeros(len(lay), bool)
    for i, s in enumerate(TEST_SEASONS):
        prev = lay["Season"].isin(TEST_SEASONS[:i]).to_numpy()
        best_t, best = grid[len(grid) // 2], -9
        if i > 0:
            for t in grid:
                mm = prev & (ev >= t).to_numpy() & lay[odds_col].notna().to_numpy()
                if mm.sum() < min_bets:
                    continue
                roi = float((lay.loc[mm, y_col] * lay.loc[mm, odds_col] - 1).mean())
                if roi > best:
                    best, best_t = roi, t
        chosen[s] = best_t
        mask |= (lay["Season"] == s).to_numpy() & (ev >= best_t).to_numpy()
    return mask, chosen


# ── main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    lay = load()
    test = lay["Season"].isin(TEST_SEASONS)
    rep: dict = {"run_at": datetime.now().isoformat(timespec="seconds"),
                 "matches": int(len(lay)), "test_matches": int(test.sum()),
                 "lam": LAM, "test_seasons": TEST_SEASONS}

    cov = {}
    for c in ["e_src", "c_src", "e_ou_src", "c_ou_src", "ref_d_src", "cl_d_src",
              "ref_u_src", "cl_u_src"]:
        cov[c] = {s: lay.loc[lay["Season"] == s, c].fillna("none").value_counts().to_dict()
                  for s in sorted(lay["Season"].unique())}
    cov["max_d_present"] = lay.groupby("Season")["max_d"].count().to_dict()
    cov["max_u_present"] = lay.groupby("Season")["max_u"].count().to_dict()
    rep["coverage"] = cov
    print("Coverage (test seasons), early draw source:",
          lay[test]["e_src"].value_counts().to_dict())
    print("  close draw source:", lay[test]["c_src"].value_counts().to_dict())
    print("  early totals source:", lay[test]["e_ou_src"].value_counts().to_dict())
    print("  close totals source:", lay[test]["c_ou_src"].value_counts().to_dict())

    # 1. stacked draw model ---------------------------------------------------
    LAYERS4 = ["dc_d", "xgb_d", "ddc3", "dxgb"]
    st_fin, co_fin = walk_forward_stack(lay, "e_d", ["fin_d"], "y_d")
    st_lay, co_lay = walk_forward_stack(lay, "e_d", LAYERS4, "y_d")
    st_mk, co_mk = walk_forward_stack(lay, "e_d", [], "y_d")       # recalibrated market only
    preds = {"early_market": lay["e_d"], "close_market": lay["c_d"], "live_fin_d": lay["fin_d"],
             "early_recal": st_mk, "stack_fin": st_fin, "stack_layers": st_lay}
    rep["draw_stack"] = {"scores": score_table(lay, preds, "y_d", "early_market"),
                         "coefs": {"stack_fin": co_fin, "stack_layers": co_lay,
                                   "early_recal": co_mk}}
    nb = {}
    for lam in LAM_NEIGHBOURS:
        a, _ = walk_forward_stack(lay, "e_d", ["fin_d"], "y_d", lam)
        b, _ = walk_forward_stack(lay, "e_d", LAYERS4, "y_d", lam)
        t = score_table(lay, {"early_market": lay["e_d"], "stack_fin": a, "stack_layers": b},
                        "y_d", "early_market")["pooled"]
        nb[str(lam)] = t["minus_early_market"]
    rep["draw_stack"]["lambda_neighbours_pooled"] = nb
    # in-sample-free information coefficient on test seasons (not used for bets)
    ok = test & lay["e_d"].notna()
    rep["draw_stack"]["adds_info_fin_over_early"] = W._adds_info(
        lay.loc[ok, "fin_d"].to_numpy(float), lay.loc[ok, "e_d"].to_numpy(float),
        lay.loc[ok, "y_d"].to_numpy(float))
    rep["draw_stack"]["adds_info_fin_over_close"] = W._adds_info(
        lay.loc[ok, "fin_d"].to_numpy(float), lay.loc[ok, "c_d"].to_numpy(float),
        lay.loc[ok, "y_d"].to_numpy(float))

    sc = rep["draw_stack"]["scores"]
    print("\n1. DRAW binary log loss, out of sample (lower is better)")
    for k, v in sc.items():
        print(f"  {k:8s} n={v['n']:4d} actual={v['actual_rate']:.3f}  " + "  ".join(
            f"{c}={x:.4f}" for c, x in v["logloss"].items()))
    print("  pooled, minus early market (95%):")
    for c, x in sc["pooled"]["minus_early_market"].items():
        print(f"    {c:14s} {x['diff']:+.5f} [{x['lo']:+.5f}, {x['hi']:+.5f}]")
    print("  coefs stack_fin:", co_fin)
    print("  coefs stack_layers:", co_lay)
    print("  lambda neighbours:", nb)
    print("  fin_d info coef over early:", rep["draw_stack"]["adds_info_fin_over_early"])

    lin_signal = sc["pooled"]["minus_early_market"]["stack_fin"]["hi"] < 0 or \
        sc["pooled"]["minus_early_market"]["stack_layers"]["hi"] < 0
    rep["draw_stack"]["linear_signal_clear"] = bool(lin_signal)
    gb = walk_forward_gb(lay, "e_d", LAYERS4, "y_d")
    rep["draw_stack"]["gb_variant"] = score_table(
        lay, {"early_market": lay["e_d"], "stack_gb": gb}, "y_d", "early_market")
    print("  GB variant (shown for completeness; linear signal clear =", lin_signal, "):",
          rep["draw_stack"]["gb_variant"]["pooled"]["minus_early_market"])

    # 2. line movement, draws -------------------------------------------------
    sig_d = {"fin_d": lay["fin_d"], "stack_fin": st_fin, "stack_layers": st_lay,
             "dc_d_placebo": lay["dc_d"], "ddc3": lay["ddc3"], "xgb_d": lay["xgb_d"]}
    rep["draw_move"] = move_block(lay, sig_d, "d")
    rep["draw_move_oos"] = {b: move_oos_r2(lay, lay["fin_d"], f"{b}_e_d", f"{b}_c_d")
                            for b in ("ps", "bf", "avg")}
    # cross-book check: signal baseline from the panel average, move from Pinnacle
    m = test & lay["ps_e_d"].notna() & lay["ps_c_d"].notna() & lay["avg_e_d"].notna()
    mv = logit(lay.loc[m, "ps_c_d"]) - logit(lay.loc[m, "ps_e_d"])
    gap = logit(lay.loc[m, "fin_d"]) - logit(lay.loc[m, "avg_e_d"])
    b, se, r2 = ols(np.column_stack([np.ones(m.sum()), gap]), mv)
    rep["draw_move_crossbook"] = {"n": int(m.sum()), "slope": round(float(b[1]), 4),
                                  "se": round(float(se[1]), 4), "r2": round(float(r2), 4)}
    print("\n2. DRAW line movement: logit(close)-logit(early) on logit(signal)-logit(early)")
    for book in ("ps", "bf", "avg"):
        for name in sig_d:
            r = rep["draw_move"][book][name]
            if not r["pooled"]:
                continue
            p = r["pooled"]
            per = " ".join(f"{s[2:]}:{r[s]['slope_gap']:+.3f}±{r[s]['se']:.3f}(R2 {r[s]['r2']:.3f},n{r[s]['n']})"
                           for s in TEST_SEASONS if r[s])
            print(f"  {book:3s} {name:13s} n={p['n']:4d} slope={p['slope_gap']:+.4f} se={p['se']:.4f} "
                  f"p={p['p']} R2={p['r2']:.4f} | clean slope={p['clean_slope_model']:+.4f} "
                  f"se={p['clean_se']:.4f} p={p['clean_p']} dR2={p['clean_partial_r2']:.4f} "
                  f"| sd move={p['sd_move_logit']}")
            print(f"        {per}")
    print("  walk-forward OOS R2 (fin_d gap):", rep["draw_move_oos"])
    print("  cross-book (gap vs Avg early, move on Pinnacle):", rep["draw_move_crossbook"])

    # 3. unders ---------------------------------------------------------------
    su, co_u = walk_forward_stack(lay, "e_u", ["mod_u"], "y_u")
    su_mk, _ = walk_forward_stack(lay, "e_u", [], "y_u")
    preds_u = {"early_market": lay["e_u"], "close_market": lay["c_u"],
               "model_dc_under": lay["mod_u"], "early_recal": su_mk, "stack_under": su}
    rep["under_stack"] = {"scores": score_table(lay, preds_u, "y_u", "early_market"),
                          "coefs": co_u}
    ok = test & lay["e_u"].notna()
    rep["under_stack"]["adds_info_model_over_early"] = W._adds_info(
        lay.loc[ok, "mod_u"].to_numpy(float), lay.loc[ok, "e_u"].to_numpy(float),
        lay.loc[ok, "y_u"].to_numpy(float))
    rep["under_move"] = move_block(lay, {"model_dc_under": lay["mod_u"], "stack_under": su}, "u")
    sc = rep["under_stack"]["scores"]
    print("\n3. UNDER 2.5 binary log loss, out of sample")
    for k, v in sc.items():
        print(f"  {k:8s} n={v['n']:4d} actual={v['actual_rate']:.3f}  " + "  ".join(
            f"{c}={x:.4f}" for c, x in v["logloss"].items()))
    for c, x in sc["pooled"]["minus_early_market"].items():
        print(f"    {c:14s} {x['diff']:+.5f} [{x['lo']:+.5f}, {x['hi']:+.5f}]")
    print("  coefs:", co_u, "| info coef over early:",
          rep["under_stack"]["adds_info_model_over_early"])
    for book in ("ps", "bf", "avg"):
        for name in ("model_dc_under", "stack_under"):
            r = rep["under_move"][book][name]
            if not r["pooled"]:
                continue
            p = r["pooled"]
            per = " ".join(f"{s[2:]}:{r[s]['slope_gap']:+.3f}±{r[s]['se']:.3f}(R2 {r[s]['r2']:.3f},n{r[s]['n']})"
                           for s in TEST_SEASONS if r[s])
            print(f"  move {book:3s} {name:14s} n={p['n']:4d} slope={p['slope_gap']:+.4f} se={p['se']:.4f} "
                  f"R2={p['r2']:.4f} | clean slope={p['clean_slope_model']:+.4f} se={p['clean_se']:.4f} "
                  f"p={p['clean_p']}")
            print(f"        {per}")

    # 4. betting --------------------------------------------------------------
    bets: dict = {}
    A = ("max_d", "y_d", "cl_d", "cl_d_src")
    ev_ref = lay["fin_d"] * lay["ref_d"] - 1
    live = (lay["fin_d"] >= 0.30) & (lay["fin_d"] >= 0.21) & (ev_ref >= 0.23)
    late = lay["Date"].dt.month.isin([3, 4, 5])
    bets["a_live_rule"] = bet_stats(lay, live, *A)
    bets["a_live_rule_skip_mar_may"] = bet_stats(lay, live & ~late, *A)
    for p0 in (0.28, 0.32):
        bets[f"a_live_nb_prob{p0}"] = bet_stats(lay, (lay["fin_d"] >= p0) & (ev_ref >= 0.23), *A)
    for e0 in (0.15, 0.30, 0.40):
        bets[f"a_live_nb_ev{e0}"] = bet_stats(lay, (lay["fin_d"] >= 0.30) & (ev_ref >= e0), *A)
    bets["a_live_rule_at_ref_price"] = bet_stats(lay, live, "ref_d", "y_d", "cl_d", "cl_d_src")
    for name, st in (("stack_fin", st_fin), ("stack_layers", st_lay)):
        ev = st * lay["max_d"] - 1
        for t in STACK_T_GRID:
            bets[f"b_{name}_t{t}"] = bet_stats(lay, (ev >= t).fillna(False), *A)
        mask, chosen = adaptive_threshold(lay, ev.fillna(-9), "max_d", "y_d", STACK_T_GRID)
        bets[f"b_{name}_adaptive"] = bet_stats(lay, mask, *A)
        bets[f"b_{name}_adaptive"]["thresholds_used"] = chosen
        # stack value inside the live zone, and live zone that the stack rejects
        bets[f"b_live_and_{name}_ev0"] = bet_stats(lay, live & (ev >= 0).fillna(False), *A)
        bets[f"b_live_not_{name}_ev0"] = bet_stats(lay, live & ~(ev >= 0).fillna(False), *A)
    for src in ("pinnacle_early", "betfair_early"):
        bets[f"a_live_rule_ref_{src}"] = bet_stats(lay, live & (lay["ref_d_src"] == src), *A)
    # (e) deployable price shopping: early Max beats the early sharp fair price
    ev_early = lay["e_d"] * lay["max_d"] - 1
    for x in (0.0, 0.02, 0.04):
        bets[f"e_max_beats_early_fair_{x}"] = bet_stats(lay, (ev_early > x).fillna(False), *A)
    bets["e_live_and_max_beats_early_fair_0.0"] = bet_stats(lay, live & (ev_early > 0).fillna(False), *A)
    bets["e_live_and_not_max_beats_early_fair"] = bet_stats(lay, live & ~(ev_early > 0).fillna(False), *A)
    bets["zone_fin_ge_0.30_no_ev_gate"] = bet_stats(lay, lay["fin_d"] >= 0.30, *A)
    bets["zone_fin_lt_0.30"] = bet_stats(lay, lay["fin_d"] < 0.30, *A)
    ev_close = lay["c_d"] * lay["max_d"] - 1
    for x in (0.0, 0.02, 0.05):
        bets[f"c_ceiling_beats_close_fair_{x}"] = bet_stats(lay, (ev_close > x).fillna(False), *A)
    bets["d_all_draws_at_max"] = bet_stats(lay, lay["max_d"].notna(), *A, teams=False)
    bets["d_all_draws_at_ref"] = bet_stats(lay, lay["ref_d"].notna(), "ref_d", "y_d",
                                           "cl_d", "cl_d_src", teams=False)
    bets["d_all_draws_at_avg"] = bet_stats(lay, lay["AvgD"].notna(), "AvgD", "y_d",
                                           "cl_d", "cl_d_src", teams=False)
    rep["draw_bets"] = bets
    print("\n4. DRAW bets, flat 1 unit at early MaxD unless stated (season: ROI(n))")
    for k, v in bets.items():
        line(k, v)
        if "thresholds_used" in v:
            print("      thresholds used:", v["thresholds_used"])
    print("  live rule clubs:", bets["a_live_rule"].get("top_clubs"),
          "top-3 share", bets["a_live_rule"].get("top3_club_share_of_bets"))
    print("  stack_fin t0 clubs:", bets["b_stack_fin_t0.0"].get("top_clubs"))
    print("  live rule CLV sources:", bets["a_live_rule"]["pooled"]["clv_src"])

    ub: dict = {}
    U = ("max_u", "y_u", "cl_u", "cl_u_src")
    evu = lay["mod_u"] * lay["ref_u"] - 1
    live_u = (lay["mod_u"] >= 0.50) & (evu >= 0.05)
    ub["a_live_rule"] = bet_stats(lay, live_u, *U)
    for p0 in (0.48, 0.52):
        ub[f"a_live_nb_prob{p0}"] = bet_stats(lay, (lay["mod_u"] >= p0) & (evu >= 0.05), *U)
    for e0 in (0.0, 0.10):
        ub[f"a_live_nb_ev{e0}"] = bet_stats(lay, (lay["mod_u"] >= 0.50) & (evu >= e0), *U)
    ub["a_live_rule_at_ref_price"] = bet_stats(lay, live_u, "ref_u", "y_u", "cl_u", "cl_u_src")
    evs = su * lay["max_u"] - 1
    for t in (0.0, 0.02, 0.05):
        ub[f"b_stack_under_t{t}"] = bet_stats(lay, (evs >= t).fillna(False), *U)
    evc = lay["c_u"] * lay["max_u"] - 1
    for x in (0.0, 0.02):
        ub[f"c_ceiling_beats_close_fair_{x}"] = bet_stats(lay, (evc > x).fillna(False), *U)
    ub["d_all_unders_at_max"] = bet_stats(lay, lay["max_u"].notna(), *U, teams=False)
    ub["d_all_unders_at_ref"] = bet_stats(lay, lay["ref_u"].notna(), "ref_u", "y_u",
                                          "cl_u", "cl_u_src", teams=False)
    rep["under_bets"] = ub
    print("\n   UNDER 2.5 bets, flat 1 unit at early Max<2.5 unless stated")
    for k, v in ub.items():
        line(k, v)
    print("  live under clubs:", ub["a_live_rule"].get("top_clubs"))

    # 5. decomposition of the live draw rule ----------------------------------
    def roi(mask, col):
        mm = np.asarray(mask, bool) & test.to_numpy() & lay[col].notna().to_numpy()
        return float((lay.loc[mm, "y_d"] * lay.loc[mm, col] - 1).mean()), int(mm.sum())

    dec = {}
    for label, sub in (("all_with_fallback_ref", lay["ref_d"].notna()),
                       ("pinnacle_early_only", pd.to_numeric(lay["PSD"], errors="coerce").notna())):
        all_ref, n_all = roi(sub, "ref_d")
        all_max, _ = roi(sub, "max_d")
        sel_ref, n_sel = roi(sub & live, "ref_d")
        sel_max, _ = roi(sub & live, "max_d")
        mm = (sub & live & test).to_numpy()
        prem_sel = float((lay.loc[mm, "max_d"] / lay.loc[mm, "ref_d"] - 1).mean()) if mm.sum() else None
        ma = (sub & test).to_numpy()
        prem_all = float((lay.loc[ma, "max_d"] / lay.loc[ma, "ref_d"] - 1).mean())
        # bootstrap the selection component (selected minus all, both at Max)
        rng = np.random.default_rng(7)
        pa = (lay.loc[ma, "y_d"] * lay.loc[ma, "max_d"] - 1).to_numpy(float)
        sel_flag = live[ma].to_numpy()
        diffs = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(pa), len(pa))
            f = sel_flag[i]
            if f.sum() == 0:
                continue
            diffs.append(pa[i][f].mean() - pa[i].mean())
        dec[label] = {
            "n_all": n_all, "n_selected": n_sel,
            "floor_all_draws_at_ref": round(all_ref, 4),
            "price_shopping_random_draws_max_minus_ref": round(all_max - all_ref, 4),
            "all_draws_at_max": round(all_max, 4),
            "selection_at_max_live_minus_all": round(sel_max - all_max, 4),
            "selection_95": [round(float(np.percentile(diffs, 2.5)), 4),
                             round(float(np.percentile(diffs, 97.5)), 4)],
            "live_at_max": round(sel_max, 4), "live_at_ref": round(sel_ref, 4),
            "price_shopping_on_selected_bets": round(sel_max - sel_ref, 4),
            "selection_at_ref_live_minus_all": round(sel_ref - all_ref, 4),
            "mean_max_over_ref_premium_selected": round(prem_sel, 4) if prem_sel is not None else None,
            "mean_max_over_ref_premium_all": round(prem_all, 4)}
    rep["live_draw_decomposition"] = dec
    print("\n5. Live draw rule, flat ROI decomposition (test seasons)")
    for k, v in dec.items():
        print(f"  {k}: {v}")

    # live zone calibration vs the two markets, for context
    z = test & (lay["fin_d"] >= 0.30) & lay["e_d"].notna()
    rep["live_zone"] = {"n": int(z.sum()), "model": round(float(lay.loc[z, "fin_d"].mean()), 4),
                        "early_mkt": round(float(lay.loc[z, "e_d"].mean()), 4),
                        "close_mkt": round(float(lay.loc[z, "c_d"].mean()), 4),
                        "stack_fin": round(float(st_fin[z].mean()), 4),
                        "actual": round(float(lay.loc[z, "y_d"].mean()), 4)}
    print("  live zone (fin_d >= 0.30):", rep["live_zone"])

    out = W.DIAG / f"market_stack_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(rep, indent=1, default=str))
    print(f"\nWritten {out}")


if __name__ == "__main__":
    main()
