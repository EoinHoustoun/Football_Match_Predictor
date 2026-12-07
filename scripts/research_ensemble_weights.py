"""Research: is there a better way to combine and calibrate the model's own
layers into a draw probability and a three-way H/D/A probability?

Input: data/diagnostics/wf_layers.pkl (weekly walk-forward layers, 1,620 PL
matches 2022-23 to 2026-27, every row priced by models fitted strictly before
its gameweek). No market price is ever used as a model input here; the closing
and early markets are benchmarks only.

Protocol: expanding season folds. For each test season S in 2023-24, 2024-25,
2025-26, 2026-27 every combination or calibration parameter is fitted on the
seasons strictly before S and scored on S. 2022-23 is fit-only. Nothing quoted
in the candidate table comes from the data that chose the parameters. The
"neighbour" grids hold a knob FIXED at each value and score it out of sample;
they are there to show whether a result sits in a region or on a spike, and
must not be used to pick a winner.

Candidates
  A. Re-weighted live recipe
       d = (1-w) * (a*dc_d + (1-a)*xgb_d) + w * (s*ddc3 + (1-s)*dxgb)
     live is a=0.85, w=0.35, s=0.5. Fitted: w only; w and s; a, w, s on draw
     log loss; a, w, s on three-way log loss.
  B. Ridge logistic stacks for the draw on the logits of the layers (several
     input sets), ridge strength chosen by blocked CV inside the fit seasons;
     plus two multinomial stacks on log-probabilities for the three-way.
  C. Calibration of the live fin_d alone: Platt, isotonic, shrink toward the
     fit-season draw rate.
Three-way for draw-only candidates: keep the candidate's draw, rescale the
live home/away proportionally (what the live recipe does).

Research only. Reads nothing but the pickle and the odds CSVs; refits no
Dixon-Coles or XGBoost model; touches no portfolio file.

Run: .venv/bin/python scripts/research_ensemble_weights.py
Output: data/diagnostics/ensemble_weights_<timestamp>.json
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import research_walk_forward as W  # noqa: E402

warnings.filterwarnings("ignore")
DIAG = ROOT / "data" / "diagnostics"
TEST_SEASONS = ["2023-24", "2024-25", "2025-26", "2026-27"]
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0]
EDGES = [0, 0.22, 0.26, 0.30, 0.34, 1.0]


def lg(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def ln(p):
    return np.log(np.clip(np.asarray(p, float), 1e-4, 1))


def bll(p, yd):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(yd * np.log(p) + (1 - yd) * np.log(1 - p))


def r4(x):
    return round(float(x), 4)


# ── data ─────────────────────────────────────────────────────────────────────
def load_layers() -> pd.DataFrame:
    # Trusted input: the pickle is written by our own research_walk_forward.py build.
    done = pickle.loads(W.LAYERS.read_bytes())
    lay = pd.DataFrame([r for rows in done.values() for r in rows])
    lay["Season"] = lay["Season"].astype(str)
    lay = lay.merge(W.market_probs(kind="close"), on=["Date", "Home", "Away"], how="left")
    early = W.market_probs(kind="early").rename(columns={"mk_d": "mke_d"})
    lay = lay.merge(early[["Date", "Home", "Away", "mke_d"]],
                    on=["Date", "Home", "Away"], how="left")
    return lay.sort_values("Date").reset_index(drop=True)


# ── candidate fitters: each returns (predict_fn(test_df) -> d or (n,3), params) ──
def recipe_d(df, a, w, s):
    blend = a * df["dc_d"].to_numpy(float) + (1 - a) * df["xgb_d"].to_numpy(float)
    spec = s * df["ddc3"].to_numpy(float) + (1 - s) * df["dxgb"].to_numpy(float)
    return (1 - w) * blend + w * spec


def recipe_p3(df, a, w, s):
    d = recipe_d(df, a, w, s)
    h = a * df["dc_h"].to_numpy(float) + (1 - a) * df["xgb_h"].to_numpy(float)
    aw = a * df["dc_a"].to_numpy(float) + (1 - a) * df["xgb_a"].to_numpy(float)
    k = (1 - d) / (h + aw)
    return np.column_stack([h * k, d, aw * k])


def fit_recipe(free: str, loss: str):
    """free: subset of 'aws' to fit; the rest stay at the live values."""
    live = {"a": 0.85, "w": 0.35, "s": 0.5}

    def fitter(tr):
        yd = (tr["FTR"] == "D").to_numpy(float)
        y3 = np.column_stack([(tr["FTR"] == k).to_numpy(float) for k in "HDA"])

        def unpack(x):
            p = dict(live)
            p.update(dict(zip(free, x)))
            return p

        def obj(x):
            p = unpack(x)
            if loss == "draw":
                return bll(recipe_d(tr, **p), yd).mean()
            return W._scores(recipe_p3(tr, **p), y3)["logloss"].mean()

        best = None
        for start in ([live[k] for k in free], [0.5] * len(free), [0.2] * len(free),
                      [0.8] * len(free)):
            res = minimize(obj, start, method="L-BFGS-B", bounds=[(0, 1)] * len(free))
            if best is None or res.fun < best.fun:
                best = res
        p = unpack(best.x)
        return (lambda te: recipe_p3(te, **p)), {k: r4(v) for k, v in p.items()}
    return fitter


def _std(X):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    return mu, sd


def _pick_c(X, y, multi=False, blocks=5):
    """Ridge strength by blocked (contiguous in time) CV inside the fit data."""
    idx = np.array_split(np.arange(len(y)), blocks)
    best_c, best = None, np.inf
    for c in C_GRID:
        tot = 0.0
        for hold in idx:
            trn = np.setdiff1d(np.arange(len(y)), hold)
            mu, sd = _std(X[trn])
            m = LogisticRegression(C=c, max_iter=2000).fit((X[trn] - mu) / sd, y[trn])
            pr = np.clip(m.predict_proba((X[hold] - mu) / sd), 1e-4, 1)
            tot += -np.log(pr[np.arange(len(hold)), np.searchsorted(m.classes_, y[hold])]).sum()
        if tot < best:
            best_c, best = c, tot
    return best_c


def fit_stack(cols: list[str], c: float | None = None):
    """Ridge logistic on logits of the named draw columns. c=None: nested CV."""
    def feats(df):
        return np.column_stack([lg(df[k]) for k in cols])

    def fitter(tr):
        X, y = feats(tr), (tr["FTR"] == "D").to_numpy(int)
        cc = c if c is not None else _pick_c(X, y)
        mu, sd = _std(X)
        m = LogisticRegression(C=cc, max_iter=2000).fit((X - mu) / sd, y)
        coef = m.coef_[0] / sd                       # back to raw logit units
        icpt = float(m.intercept_[0] - (coef * mu).sum())
        params = {"C": cc, "intercept": r4(icpt), **{k: r4(v) for k, v in zip(cols, coef)}}
        return (lambda te: m.predict_proba((feats(te) - mu) / sd)[:, 1]), params
    return fitter


def fit_multinomial(cols_log: list[str], cols_logit: list[str]):
    def feats(df):
        return np.column_stack([ln(df[k]) for k in cols_log] + [lg(df[k]) for k in cols_logit])

    def fitter(tr):
        X = feats(tr)
        y = tr["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy(int)
        cc = _pick_c(X, y, multi=True)
        mu, sd = _std(X)
        m = LogisticRegression(C=cc, max_iter=3000).fit((X - mu) / sd, y)
        return (lambda te: m.predict_proba((feats(te) - mu) / sd)), {"C": cc}
    return fitter


def fit_isotonic(tr):
    iso = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip")
    iso.fit(tr["fin_d"].to_numpy(float), (tr["FTR"] == "D").to_numpy(float))
    return (lambda te: iso.predict(te["fin_d"].to_numpy(float))), {
        "knots": int(len(np.unique(iso.y_thresholds_)))}


def fit_shrink(k: float | None = None):
    """d = r + k * (fin_d - r), r = draw rate of the fit seasons. k=None: fitted."""
    def fitter(tr):
        yd = (tr["FTR"] == "D").to_numpy(float)
        r, f = yd.mean(), tr["fin_d"].to_numpy(float)
        kk = k
        if kk is None:
            kk = minimize(lambda x: bll(r + x[0] * (f - r), yd).mean(), [0.7],
                          method="L-BFGS-B", bounds=[(0, 1.5)]).x[0]
        return (lambda te: r + kk * (te["fin_d"].to_numpy(float) - r)), {
            "k": r4(kk), "r": r4(r)}
    return fitter


def fit_fixed_recipe(a, w, s):
    return lambda tr: ((lambda te: recipe_p3(te, a, w, s)), {})


# ── walk-forward driver ──────────────────────────────────────────────────────
def walk(lay: pd.DataFrame, fitter):
    """Returns (p3 array aligned to lay, NaN outside test seasons; params by fold)."""
    p3 = np.full((len(lay), 3), np.nan)
    params = {}
    for s in TEST_SEASONS:
        tr, te_mask = lay[lay["Season"] < s], (lay["Season"] == s).to_numpy()
        if te_mask.sum() == 0:
            continue
        pred, par = fitter(tr)
        out = np.asarray(pred(lay[te_mask]), float)
        if out.ndim == 1:                            # draw only: live H/A rescaled
            te = lay[te_mask]
            h, a = te["fin_h"].to_numpy(float), te["fin_a"].to_numpy(float)
            out = np.clip(out, 1e-4, 1 - 1e-4)
            k = (1 - out) / (h + a)
            out = np.column_stack([h * k, out, a * k])
        p3[te_mask] = out
        params[s] = {"n_fit": int(len(tr)), **par}
    return p3, params


def evaluate(lay, p3, ev, y3, ref) -> dict:
    """ev: boolean eval mask (test seasons with a closing price)."""
    yd, d = y3[:, 1], p3[:, 1]
    md, me = lay["mk_d"].to_numpy(float), lay["mke_d"].to_numpy(float)
    ll3 = np.full(len(lay), np.nan)
    ok = np.isfinite(p3).all(1)
    ll3[ok] = W._scores(p3[ok], y3[ok])["logloss"]
    lld = bll(np.where(ok, d, 0.5), yd)
    out = {"n": int(ev.sum()),
           "draw_ll": r4(lld[ev].mean()), "three_ll": r4(ll3[ev].mean()),
           "mean_pred_draw": r4(d[ev].mean()), "actual_draw": r4(yd[ev].mean()),
           "auc_draw": r4(roc_auc_score(yd[ev], d[ev])),
           "sd_pred_draw": r4(d[ev].std())}
    for name, (r_d, r_3) in ref.items():
        out[f"draw_ll_vs_{name}"] = W._boot_diff(lld[ev], r_d[ev])
        out[f"three_ll_vs_{name}"] = W._boot_diff(ll3[ev], r_3[ev])
    per = {}
    for s in TEST_SEASONS:
        m = ev & (lay["Season"] == s).to_numpy()
        if m.sum() == 0:
            continue
        per[s] = {"n": int(m.sum()), "draw_ll": r4(lld[m].mean()),
                  "three_ll": r4(ll3[m].mean()),
                  "mean_pred_draw": r4(d[m].mean()), "actual_draw": r4(yd[m].mean()),
                  "draw_ll_vs_live": W._boot_diff(lld[m], ref["live"][0][m]),
                  "three_ll_vs_live": W._boot_diff(ll3[m], ref["live"][1][m]),
                  "draw_ll_vs_market": W._boot_diff(lld[m], ref["market"][0][m])}
    out["per_season"] = per
    dd = {s: v["draw_ll_vs_live"]["diff"] for s, v in per.items()}
    d3 = {s: v["three_ll_vs_live"]["diff"] for s, v in per.items()}
    out["worst_season_draw_vs_live"] = {"season": max(dd, key=dd.get), "diff": max(dd.values())}
    out["worst_season_three_vs_live"] = {"season": max(d3, key=d3.get), "diff": max(d3.values())}
    out["seasons_better_than_live_draw"] = int(sum(v < 0 for v in dd.values()))
    buckets = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        b = ev & (d >= lo) & (d < hi)
        if b.sum() == 0:
            continue
        rate = yd[b].mean()
        buckets.append({"bucket": f"{lo:.2f}-{hi:.2f}", "n": int(b.sum()),
                        "model": round(float(d[b].mean()), 3),
                        "market": round(float(md[b].mean()), 3),
                        "actual": round(float(rate), 3),
                        "actual_se": round(float(np.sqrt(rate * (1 - rate) / b.sum())), 3)})
    out["buckets"] = buckets
    e2 = ev & np.isfinite(me)
    nan = {"coef_market": float("nan"), "coef_model": float("nan"),
           "se_model": float("nan"), "p_model": float("nan"), "n": 0}
    try:                                             # the market vs itself is collinear
        out["adds_info_close"] = W._adds_info(d[ev], md[ev], yd[ev])
    except np.linalg.LinAlgError:
        out["adds_info_close"] = dict(nan)
    try:
        out["adds_info_early"] = W._adds_info(d[e2], me[e2], yd[e2])
    except np.linalg.LinAlgError:
        out["adds_info_early"] = dict(nan)
    idx = np.where(ev)[0]
    order = idx[np.argsort(-d[idx], kind="stable")]
    for label, frac in (("top_decile", 0.10), ("top_quintile", 0.20)):
        top = order[: int(round(frac * len(order)))]
        rate = yd[top].mean()
        out[label] = {"n": int(len(top)), "model": round(float(d[top].mean()), 3),
                      "market": round(float(md[top].mean()), 3),
                      "actual": round(float(rate), 3),
                      "actual_se": round(float(np.sqrt(rate * (1 - rate) / len(top))), 3),
                      "actual_minus_market": round(float(rate - md[top].mean()), 3),
                      "by_season_actual": {
                          s: round(float(yd[top][(lay["Season"].to_numpy()[top] == s)].mean()), 3)
                          for s in TEST_SEASONS
                          if (lay["Season"].to_numpy()[top] == s).any()}}
    return out


def main() -> None:
    lay = load_layers()
    y3 = np.column_stack([(lay["FTR"] == k).to_numpy(float) for k in "HDA"])
    yd = y3[:, 1]
    ev = (lay["Season"] >= TEST_SEASONS[0]).to_numpy() & lay["mk_d"].notna().to_numpy()
    report: dict = {"run_at": datetime.now().isoformat(timespec="seconds"),
                    "matches": int(len(lay)), "eval_n": int(ev.sum()),
                    "rows_by_season": lay["Season"].value_counts().sort_index().to_dict(),
                    "eval_by_season": lay.loc[ev, "Season"].value_counts().sort_index().to_dict()}

    # sanity: the pickle's fin_d is the documented recipe
    chk = np.abs(recipe_d(lay, 0.85, 0.35, 0.5) - lay["fin_d"].to_numpy(float)).max()
    chk3 = np.abs(recipe_p3(lay, 0.85, 0.35, 0.5)
                  - lay[["fin_h", "fin_d", "fin_a"]].to_numpy(float)).max()
    report["recipe_reproduces_fin"] = {"max_abs_err_d": float(chk), "max_abs_err_3": float(chk3)}
    print(f"recipe check: max |recomputed - fin| draw {chk:.2e}, three-way {chk3:.2e}")

    # ── baselines ────────────────────────────────────────────────────────────
    def fixed(cols):
        return lay[cols].to_numpy(float)

    base3 = {"live": fixed(["fin_h", "fin_d", "fin_a"]),
             "dixon_coles": fixed(["dc_h", "dc_d", "dc_a"]),
             "dc_plus_xgb": fixed(["db_h", "db_d", "db_a"]),
             "market": fixed(["mk_h", "mk_d", "mk_a"])}
    ref = {}
    for name in ("live", "market"):
        p = base3[name]
        ok = np.isfinite(p).all(1)
        l3 = np.full(len(lay), np.nan)
        l3[ok] = W._scores(p[ok], y3[ok])["logloss"]
        ref[name] = (bll(np.where(ok, p[:, 1], 0.5), yd), l3)

    results = {k: evaluate(lay, p, ev, y3, ref) for k, p in base3.items()}
    b = results
    report["baseline"] = {
        "n": int(ev.sum()),
        "three_ll": {k: b[k]["three_ll"] for k in ("dixon_coles", "live", "market")},
        "draw_ll": {k: b[k]["draw_ll"] for k in ("dixon_coles", "live", "market")},
        "mean_draw": {k: b[k]["mean_pred_draw"] for k in ("dixon_coles", "live", "market")},
        "actual_draw": b["live"]["actual_draw"],
        "adds_info_live": b["live"]["adds_info_close"],
        "adds_info_dc": b["dixon_coles"]["adds_info_close"],
        "live_buckets": b["live"]["buckets"]}
    print("\nBASELINE", json.dumps({k: v for k, v in report["baseline"].items()
                                    if k != "live_buckets"}, indent=1))
    print(pd.DataFrame(b["live"]["buckets"]).to_string(index=False))

    # ── candidates ───────────────────────────────────────────────────────────
    cands = {
        "A1_reweight_w": fit_recipe("w", "draw"),
        "A2_reweight_w_s": fit_recipe("ws", "draw"),
        "A3_reweight_a_w_s_drawloss": fit_recipe("aws", "draw"),
        "A4_reweight_a_w_s_3wayloss": fit_recipe("aws", "three"),
        "B1_stack_dc_xgb_ddc3_dxgb": fit_stack(["dc_d", "xgb_d", "ddc3", "dxgb"]),
        "B2_stack_dc_ddc3_dxgb": fit_stack(["dc_d", "ddc3", "dxgb"]),
        "B3_stack_dc_dxgb": fit_stack(["dc_d", "dxgb"]),
        "B4_stack_db_dxgb": fit_stack(["db_d", "dxgb"]),
        "B5_stack_ddc3_dxgb": fit_stack(["ddc3", "dxgb"]),
        "B6_platt_dc_only": fit_stack(["dc_d"], c=1e4),
        "B7_multinomial_full": fit_multinomial(
            ["dc_h", "dc_d", "dc_a", "xgb_h", "xgb_d", "xgb_a"], ["ddc3", "dxgb"]),
        "B8_multinomial_dc_spec": fit_multinomial(["dc_h", "dc_d", "dc_a"], ["ddc3", "dxgb"]),
        "C1_platt_live": fit_stack(["fin_d"], c=1e4),
        "C2_isotonic_live": fit_isotonic,
        "C3_shrink_live": fit_shrink(),
    }
    fold_params = {}
    for name, fitter in cands.items():
        p3, par = walk(lay, fitter)
        results[name] = evaluate(lay, p3, ev, y3, ref)
        fold_params[name] = par
    report["n_candidates"] = len(cands)
    report["fold_params"] = fold_params
    report["results"] = results

    def row(name, r):
        dl, tl, dm = r.get("draw_ll_vs_live"), r.get("three_ll_vs_live"), r.get("draw_ll_vs_market")
        tm = r.get("three_ll_vs_market")
        ai, ae = r["adds_info_close"], r["adds_info_early"]
        return {"cand": name, "drawLL": r["draw_ll"], "3wayLL": r["three_ll"],
                "meanD": r["mean_pred_draw"], "auc": r["auc_draw"],
                "dLL-live": f"{dl['diff']:+.4f} [{dl['lo']:+.4f},{dl['hi']:+.4f}]",
                "worstSeas": f"{r['worst_season_draw_vs_live']['season'][2:]} "
                             f"{r['worst_season_draw_vs_live']['diff']:+.4f}",
                "3LL-live": f"{tl['diff']:+.4f} [{tl['lo']:+.4f},{tl['hi']:+.4f}]",
                "dLL-mkt": f"{dm['diff']:+.4f} [{dm['lo']:+.4f},{dm['hi']:+.4f}]",
                "3LL-mkt": f"{tm['diff']:+.4f} [{tm['lo']:+.4f},{tm['hi']:+.4f}]",
                "info_close": f"{ai['coef_model']:+.3f} ({ai['se_model']:.3f}) p{ai['p_model']:.2f}",
                "info_early": f"{ae['coef_model']:+.3f} ({ae['se_model']:.3f}) p{ae['p_model']:.2f}",
                "top10 act/mkt": f"{r['top_decile']['actual']:.3f}/{r['top_decile']['market']:.3f}",
                "top20 act/mkt": f"{r['top_quintile']['actual']:.3f}/{r['top_quintile']['market']:.3f}"}

    pd.set_option("display.width", 320, "display.max_columns", 40)
    print(f"\nCANDIDATES (out of sample, n={ev.sum()}; negative difference = candidate better)")
    print(pd.DataFrame([row(k, v) for k, v in results.items()]).to_string(index=False))

    print("\nPER SEASON draw log loss / three-way log loss")
    seas = [s for s in TEST_SEASONS if s in results["live"]["per_season"]]
    print(pd.DataFrame([{"cand": k,
                         **{f"d{s[2:]}": v["per_season"][s]["draw_ll"] for s in seas},
                         **{f"t{s[2:]}": v["per_season"][s]["three_ll"] for s in seas},
                         **{f"m{s[2:]}": v["per_season"][s]["mean_pred_draw"] for s in seas}}
                        for k, v in results.items()]).to_string(index=False))
    print("actual draw rate by season:",
          {s: results["live"]["per_season"][s]["actual_draw"] for s in seas},
          "n:", {s: results["live"]["per_season"][s]["n"] for s in seas})

    print("\nFOLD PARAMETERS")
    for k, v in fold_params.items():
        print(" ", k)
        for s, p in v.items():
            print("    ", s, p)

    print("\nCALIBRATION BUCKETS")
    for k in results:
        print(" ", k)
        print(pd.DataFrame(results[k]["buckets"]).to_string(index=False))

    print("\nTOP DECILE / QUINTILE")
    print(pd.DataFrame([{"cand": k, **{f"10_{a}": v["top_decile"][a] for a in
                                       ("n", "model", "market", "actual", "actual_se")},
                         **{f"20_{a}": v["top_quintile"][a] for a in
                            ("n", "model", "market", "actual", "actual_se")},
                         "10_by_season": v["top_decile"]["by_season_actual"]}
                        for k, v in results.items()]).to_string(index=False))

    # ── neighbour grids: knob FIXED, scored out of sample (not for selection) ──
    def brief(p3):
        r = evaluate(lay, p3, ev, y3, ref)
        return {"draw_ll": r["draw_ll"], "three_ll": r["three_ll"],
                "draw_vs_live": r["draw_ll_vs_live"]["diff"],
                "lo": r["draw_ll_vs_live"]["lo"], "hi": r["draw_ll_vs_live"]["hi"],
                "worst_season_draw_vs_live": r["worst_season_draw_vs_live"]["diff"],
                "seasons_better": r["seasons_better_than_live_draw"],
                "mean_pred_draw": r["mean_pred_draw"]}

    nb: dict = {"recipe_w": {}, "recipe_s": {}, "recipe_a": {}, "recipe_w_s": {},
                "shrink_k": {}, "stack_B1_C": {}, "stack_B3_C": {}}
    for w in (0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6):
        nb["recipe_w"][str(w)] = brief(walk(lay, fit_fixed_recipe(0.85, w, 0.5))[0])
    for s in (0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
        nb["recipe_s"][str(s)] = brief(walk(lay, fit_fixed_recipe(0.85, 0.35, s))[0])
    for a in (0.5, 0.7, 0.8, 0.85, 0.9, 1.0):
        nb["recipe_a"][str(a)] = brief(walk(lay, fit_fixed_recipe(a, 0.35, 0.5))[0])
    for w in (0.2, 0.35, 0.5):
        for s in (0, 0.5, 1.0):
            nb["recipe_w_s"][f"w{w}_s{s}"] = brief(walk(lay, fit_fixed_recipe(0.85, w, s))[0])
    for k in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        nb["shrink_k"][str(k)] = brief(walk(lay, fit_shrink(k))[0])
    for c in C_GRID + [1e4]:
        nb["stack_B1_C"][str(c)] = brief(walk(lay, fit_stack(
            ["dc_d", "xgb_d", "ddc3", "dxgb"], c=c))[0])
        nb["stack_B3_C"][str(c)] = brief(walk(lay, fit_stack(["dc_d", "dxgb"], c=c))[0])
    report["neighbours"] = nb
    print("\nNEIGHBOURS (knob fixed, out of sample; live = w 0.35, s 0.5, a 0.85)")
    for g, rows in nb.items():
        print(" ", g)
        print(pd.DataFrame([{"value": k, **v} for k, v in rows.items()]).to_string(index=False))

    out = DIAG / f"ensemble_weights_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=1, default=str))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
