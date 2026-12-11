"""Red pill / blue pill: champion against challenger, Artemis style.

Blue pill = the live model and its live gates (the champion). Red pill = one
idea (a challenger). Every challenger is judged on the SAME out-of-sample
matches from the weekly walk-forward layers (`research_walk_forward.py build`),
against a pass bar that is written here BEFORE it runs. Results go to a ledger
so a rejected idea is never quietly re-tried.

Two kinds of challenger:
  prob  replaces the champion's draw probability. Primary test: draw log loss
        against the champion (paired bootstrap). Then the betting proxy.
  gate  removes bets from the champion's bet list. Primary test: are the bets
        it removes losers? (flat-stake profit and closing-line value of the
        removed bets, bootstrap).

Verdicts (pre-registered, see VERDICT_RULES):
  RED   promote to a Mock Two SHADOW trial (logs predictions, places nothing),
        never straight to Main. Main changes still need Eoin's sign-off and
        tightening-only.
  BLUE  the champion is better or equal: keep it, log the idea as rejected.
  GREY  not enough evidence either way: do not ship; say how many more
        matches or bets would settle it.

Multiple testing: Holm correction across every challenger in the round, so
running ten ideas does not manufacture one lucky winner. Two negative controls
(a random gate and plain Dixon-Coles) run every round and must not come out RED.

The betting proxy is the live Main draw policy, read from data/portfolio.json
each run (raw draw floor, min prob and EV gate on the honestly calibrated and
capped probability, banned days and months, any Elo floor or EV cap), priced
at football-data's early best-of-panel draw price, at FLAT one unit stakes:
Kelly compounding is path noise and hides which bets earn.

Usage:
  .venv/bin/python scripts/red_blue.py list
  .venv/bin/python scripts/red_blue.py run              # every challenger
  .venv/bin/python scripts/red_blue.py run odds_band_320_360 max_ev_cap_100
Nothing here touches the live model, portfolios, settings or launch agents.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
from dataclasses import dataclass
from datetime import datetime
from math import erfc, sqrt
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import portfolio as pf  # noqa: E402
import research_walk_forward as W  # noqa: E402

DIAG = ROOT / "data" / "diagnostics"
LEDGER = DIAG / "red_blue_ledger.json"
HEADLINE_FROM = W.HEADLINE_FROM      # 2022-23 is warm-up (one season of training)
N_BOOT = 10000
CAL_WEEKS = 40                       # live Main refits isotonic on 40 weeks
ALPHA = 0.05

VERDICT_RULES = """\
RED  : Holm-adjusted p < 0.05 on the primary test, right sign in at least
       3 of the 4 headline seasons that have data, and closing-line value of
       the kept/new bets not worse than the champion's.
BLUE : the point estimate favours the champion, or one-sided p > 0.5.
GREY : anything else, including fewer than 10 removed bets or matches.
       Report the sample needed for 80% power at the observed effect.
NO-OP: a gate that removes no bet under the live policy (nothing to test).
Negative controls (placebo_random_half, control_dc_only) must not be RED;
if one is, the round is void."""
RULES_HASH = hashlib.sha256(VERDICT_RULES.encode()).hexdigest()[:12]

def load_policy() -> dict:
    """The live Main draw gates, read from data/portfolio.json every run (never
    hard-coded: notes go stale, the settings file is the truth)."""
    st = json.loads((ROOT / "data" / "portfolio.json").read_text())["settings"]
    dows = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}
    months = list(st.get("main_banned_months") or [])
    if st.get("skip_late_season"):
        months += [3, 4]
    return {"raw_floor": st.get("min_raw_draw_prob") or 0.0,
            "min_prob": st.get("min_prob") or 0.0,
            "min_ev": st.get("auto_bet_threshold", st.get("min_ev", 0.0)),
            "max_ev": (st["main_max_ev_pct"] / 100) if st.get("main_max_ev_pct") else None,
            "prob_cap": pf.DRAW_PROB_CAP or 1.0,
            "calibrated": bool(st.get("use_calibrated_probs")),
            "min_team_elo": st.get("main_min_team_elo"),
            "skip_months": tuple(sorted(set(months))),
            "skip_weekdays": tuple(dows[d] for d in st.get("main_banned_dows") or []),
            # live places at the best price the Odds API finds; football-data's
            # early best-of-panel (MaxD) is the closest historical stand-in
            "price_col": "MaxD"}


POLICY = load_policy()


# ── data ─────────────────────────────────────────────────────────────────────
def load_frame() -> pd.DataFrame:
    df, _ = W.load()
    # wf_layers.pkl is written by our own research_walk_forward.py on this
    # machine and never downloaded, so unpickling it is safe.
    done = pickle.loads(W.LAYERS.read_bytes())
    lay = pd.DataFrame([r for rows in done.values() for r in rows])
    lay["Season"] = lay["Season"].astype(str)
    extra = df.rename(columns={"HomeTeam": "Home", "AwayTeam": "Away"})[
        ["Date", "Home", "Away", "B365D", "PSD", "AvgD", "MaxD",
         "home_elo", "away_elo"]]
    raw = W.raw_odds()
    if "BFED" in raw.columns:
        extra = extra.merge(raw[["Date", "Home", "Away", "BFED"]], on=["Date", "Home", "Away"],
                            how="left")
    else:
        extra["BFED"] = np.nan
    lay = lay.merge(extra, on=["Date", "Home", "Away"], how="left")
    close = W.market_probs(kind="close")[["Date", "Home", "Away", "mk_d", "mk_src"]]
    early = W.market_probs(kind="early")[["Date", "Home", "Away", "mk_d"]].rename(
        columns={"mk_d": "mke_d"})
    lay = lay.merge(close, on=["Date", "Home", "Away"], how="left")
    lay = lay.merge(early, on=["Date", "Home", "Away"], how="left")
    lay["y_d"] = (lay["FTR"] == "D").astype(float)
    lay = lay.sort_values("Date").reset_index(drop=True)
    lay["cal_d"] = honest_calibration(lay, "fin_d")
    return lay                       # every season; headline filter happens in run()


def honest_calibration(lay: pd.DataFrame, col: str, weeks: int = CAL_WEEKS) -> np.ndarray:
    """Live-style isotonic draw calibration, fitted per match day on the
    out-of-sample predictions of the `weeks` before it ONLY (no look-ahead).
    Under MIN_CALIBRATION_SAMPLES the raw probability passes through, as live."""
    from sklearn.isotonic import IsotonicRegression
    out = lay[col].to_numpy(float).copy()
    dates = pd.to_datetime(lay["Date"])
    for d in dates.unique():
        win = (dates < d) & (dates >= d - pd.Timedelta(weeks=weeks))
        today = (dates == d).to_numpy()
        if win.sum() < pf.MIN_CALIBRATION_SAMPLES:
            continue
        y = lay.loc[win, "y_d"].to_numpy(float)
        if y.sum() < 1 or y.sum() == len(y):
            continue
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.005, y_max=0.995)
        iso.fit(lay.loc[win, col].to_numpy(float), y)
        out[today] = iso.predict(lay.loc[today, col].to_numpy(float))
    return out


# ── policy (the betting proxy) ───────────────────────────────────────────────
def bets(lay: pd.DataFrame, p_draw: np.ndarray, p_cal: np.ndarray | None = None) -> pd.DataFrame:
    """Bets the live Main draw policy would place: raw floor on the raw draw
    probability, EV gate on the calibrated one (capped), as live does."""
    p_cal = p_draw if (p_cal is None or not POLICY["calibrated"]) else p_cal
    p = np.minimum(np.asarray(p_cal, float), POLICY["prob_cap"])
    odds = lay[POLICY["price_col"]].to_numpy(float)
    ev = p * odds - 1
    d = pd.to_datetime(lay["Date"])
    ok = (
        (np.asarray(p_draw, float) >= POLICY["raw_floor"])
        & (p >= POLICY["min_prob"])
        & np.isfinite(odds) & (ev >= POLICY["min_ev"])
        & ~d.dt.month.isin(POLICY["skip_months"]).to_numpy()
        & ~d.dt.weekday.isin(POLICY["skip_weekdays"]).to_numpy()
    )
    if POLICY["max_ev"] is not None:
        ok &= ev <= POLICY["max_ev"]
    if POLICY["min_team_elo"]:
        ok &= (np.minimum(lay["home_elo"], lay["away_elo"])
               >= POLICY["min_team_elo"]).to_numpy()
    b = lay.loc[ok].copy()
    b["p_bet"] = p[ok]
    b["ev"] = ev[ok]
    b["odds"] = odds[ok]
    b["profit"] = np.where(b["y_d"] == 1, b["odds"] - 1, -1.0)
    # CLV: what the price we took was worth at the margin-free close
    b["clv"] = b["odds"] * b["mk_d"] - 1
    return b


# ── stats ────────────────────────────────────────────────────────────────────
def _bll(p, y):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot_mean(x: np.ndarray, n: int = N_BOOT, seed: int = 11) -> dict:
    """Mean, 95% interval and two-sided bootstrap p-value for mean(x) != 0."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return {"mean": float(x.mean()) if len(x) else np.nan,
                "lo": np.nan, "hi": np.nan, "p": 1.0, "n": int(len(x))}
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    # p from the normal approximation on the bootstrap SE: stable at small n
    se = m.std(ddof=1)
    z = x.mean() / se if se > 0 else 0.0
    return {"mean": round(float(x.mean()), 5),
            "lo": round(float(np.percentile(m, 2.5)), 5),
            "hi": round(float(np.percentile(m, 97.5)), 5),
            "p": round(float(erfc(abs(z) / sqrt(2))), 5), "n": int(len(x)),
            "se": round(float(se), 5)}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    k = len(items)
    out, running = {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (k - i) * p))
        out[name] = running
    return out


def n_for_power(effect: float, sd: float, alpha: float = ALPHA, power: float = 0.8) -> int:
    """Sample size for a one-sample test to detect `effect` with `sd`."""
    if not effect or not np.isfinite(effect) or not sd:
        return -1
    z_a, z_b = 1.96 if alpha == 0.05 else 2.58, 0.84 if power == 0.8 else 1.28
    return int(np.ceil(((z_a + z_b) * sd / abs(effect)) ** 2))


# ── challengers ──────────────────────────────────────────────────────────────
@dataclass
class Challenger:
    name: str
    kind: str                     # "prob" | "gate"
    hypothesis: str
    source: str                   # where the idea came from
    fn: Callable                  # prob: lay -> p_draw ; gate: bets_df -> keep mask
    control: bool = False


def _sharp_agrees(b: pd.DataFrame) -> np.ndarray:
    """Pinnacle early price, else Betfair exchange early; keep the bet when
    neither exists (no sharp information is not a veto)."""
    sharp = b["PSD"].fillna(b["BFED"]).to_numpy(float)
    return ~np.isfinite(sharp) | (b["p_bet"].to_numpy(float) * sharp - 1 >= 0.10)


def _placebo(b: pd.DataFrame) -> np.ndarray:
    return np.random.default_rng(2026).random(len(b)) >= 0.5


# ── fotmob_shot_quality: walk-forward logistic stack (pre-registered 11 Dec) ─
FOTMOB_MIN_TRAIN = 100          # earlier matches with features before a refit counts
FOTMOB_L2 = 10.0                # ridge on the standardized feature weights only


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _fit_stack(z: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """logit(p) = a + b*z + c'X; L2 penalty lam on c only (X standardized)."""
    from scipy.optimize import minimize
    A = np.column_stack([np.ones(len(z)), z, X])
    pen = np.r_[0.0, 0.0, np.full(X.shape[1], lam)]

    def f(w):
        eta = A @ w
        ll = np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * np.sum(pen * w * w)
        g = A.T @ (1 / (1 + np.exp(-eta)) - y) + pen * w
        return ll, g
    w0 = np.r_[0.0, 1.0, np.zeros(X.shape[1])]
    return minimize(f, w0, jac=True, method="L-BFGS-B").x


_FOTMOB_CACHE: dict = {}


def fotmob_stack_preds() -> dict:
    """(Date, Home, Away) -> stacked draw prob, for every layer match that has
    FotMob features and >= FOTMOB_MIN_TRAIN earlier featured matches. Refit
    once per gameweek block on matches strictly before the block's first day;
    the standardisation is fitted on that training set too. Every other match
    is absent here and keeps fin_d."""
    if "preds" in _FOTMOB_CACHE:
        return _FOTMOB_CACHE["preds"]
    import research_fotmob_shots as S
    if not S.OUT.exists():
        S.build()
    # both pickles are written by our own research scripts on this machine
    feats = pickle.loads(S.OUT.read_bytes())
    done = pickle.loads(W.LAYERS.read_bytes())
    lay = pd.DataFrame([r for rows in done.values() for r in rows])
    j = lay.merge(feats, on=["Date", "Home", "Away"], how="inner")
    j = j[j["has_feat"]].sort_values("Date").reset_index(drop=True)
    j["y"] = (j["FTR"] == "D").astype(float)
    cols = S.STACK_FEATURES
    out = {}
    for block in W.gameweek_blocks(list(j["Date"].unique())):
        tr = j[j["Date"] < block[0]]
        te = j[j["Date"].isin(block)]
        if len(tr) < FOTMOB_MIN_TRAIN:
            continue
        mu, sd = tr[cols].mean(), tr[cols].std().replace(0, 1)
        w = _fit_stack(_logit(tr["fin_d"]), ((tr[cols] - mu) / sd).to_numpy(float),
                       tr["y"].to_numpy(float), FOTMOB_L2)
        eta = (w[0] + w[1] * _logit(te["fin_d"])
               + ((te[cols] - mu) / sd).to_numpy(float) @ w[2:])
        for k, p in zip(zip(te["Date"], te["Home"], te["Away"]), 1 / (1 + np.exp(-eta))):
            out[k] = float(p)
    _FOTMOB_CACHE["preds"] = out
    return out


def _fotmob_shot_quality(lay: pd.DataFrame) -> np.ndarray:
    preds = fotmob_stack_preds()
    base = lay["fin_d"].to_numpy(float)
    return np.array([preds.get(k, b) for k, b in
                     zip(zip(lay["Date"], lay["Home"], lay["Away"]), base)])


CHALLENGERS: dict[str, Challenger] = {c.name: c for c in [
    Challenger("placebo_random_half", "gate",
               "Dropping a random half of the bets changes nothing real.",
               "negative control", _placebo, control=True),
    Challenger("control_dc_only", "prob",
               "Plain Dixon-Coles without XGB and the draw specialist is worse.",
               "negative control (22 Nov: ensemble beats DC)",
               lambda lay: lay["dc_d"].to_numpy(float), control=True),
    Challenger("odds_band_320_360", "gate",
               "Draws are only mispriced in the 3.20-3.60 band; bets outside it lose.",
               "research backlog #4 (practitioner folklore)",
               lambda b: b["odds"].between(3.20, 3.60).to_numpy()),
    Challenger("max_ev_cap_100", "gate",
               "Bets the model rates above +100% EV are overconfidence and lose.",
               "Mock Two Phase 1 (May 2026): EV bucket 0.50-0.60 ROI -34%",
               lambda b: (b["ev"] <= 1.00).to_numpy()),
    Challenger("market_gap_cap_12", "gate",
               "When the model's raw draw is more than 12 points above the early "
               "Pinnacle draw, the model is wrong, not the market.",
               "22 Nov: bet zone model 34%, market 25.6%, actual 26.9%",
               lambda b: ((b["fin_d"] - b["mke_d"]) <= 0.12).to_numpy()),
    Challenger("sharp_agrees", "gate",
               "Only bet when the sharp early price (Pinnacle) also clears a 10% "
               "edge for the model, not just the best soft price.",
               "May 2026 WF: detect at Pinnacle gave the cleanest CLV",
               lambda b: _sharp_agrees(b)),
    Challenger("fotmob_shot_quality", "prob",
               "Team shot quality from earlier FotMob matches adds draw information "
               "the model lacks. Pre-registered spec: logit(p_d) = a + b*logit(fin_d) "
               "+ c'x, x = [tot_op_xg (expected total open-play xG), op_gap (|open-play "
               "xG difference gap|), xgps_asym (|net npxG-per-shot gap|), tot_bc "
               "(expected total big chances), sp_share (mean set-piece share of npxG)], "
               "each team EW over its earlier PL matches (half-life 5, min 3), x "
               "standardized on the training set, L2 10 on c only; refit per gameweek "
               "block on featured matches strictly before it; matches without "
               "features or with < 100 featured training matches keep fin_d. "
               "No market input.",
               "FotMob shotmap cache (2025-26 + 2026-27 to 29 Nov), 11 Dec 2026",
               _fotmob_shot_quality),
]}


# ── evaluation ───────────────────────────────────────────────────────────────
def season_signs(df: pd.DataFrame, col: str, want_negative: bool) -> tuple[int, int]:
    s = df.groupby("Season")[col].mean()
    good = int(((s < 0) if want_negative else (s > 0)).sum())
    return good, int(len(s))


def eval_prob(c: Challenger, full: pd.DataFrame, champ_bets: pd.DataFrame) -> dict:
    f = full.copy()
    f["_p"] = np.asarray(c.fn(f), float)
    f["_cal"] = honest_calibration(f, "_p")      # the challenger gets its own calibrator
    lay = f[f["Season"] >= HEADLINE_FROM].reset_index(drop=True)
    m = lay["mk_d"].notna()
    L = lay[m].copy()
    p_new = np.asarray(c.fn(L), float)
    L["d"] = _bll(p_new, L["y_d"]) - _bll(L["fin_d"], L["y_d"])   # negative = challenger better
    prim = boot_mean(L["d"].to_numpy())
    good, tot = season_signs(L, "d", want_negative=True)
    nb = bets(lay, lay["_p"].to_numpy(float), lay["_cal"].to_numpy(float))
    return {"primary": "draw log loss, challenger minus champion (negative = better)",
            "effect": prim, "seasons_right_sign": f"{good}/{tot}",
            "season_good": good, "season_total": tot,
            "favours_challenger": prim["mean"] < 0,
            "bets": _bet_summary(nb), "champion_bets": _bet_summary(champ_bets),
            "clv_not_worse": _mean(nb["clv"]) >= _mean(champ_bets["clv"]) - 0.005,
            "n_needed": n_for_power(prim["mean"], L["d"].std())}


def eval_gate(c: Challenger, champ_bets: pd.DataFrame) -> dict:
    keep = np.asarray(c.fn(champ_bets), bool)
    removed, kept = champ_bets[~keep], champ_bets[keep]
    # the gate is right if the bets it removes lose money: test mean profit < 0
    prim = boot_mean(removed["profit"].to_numpy())
    good, tot = season_signs(removed, "profit", want_negative=True) if len(removed) else (0, 0)
    return {"primary": "flat profit per removed bet (negative = gate is right)",
            "effect": prim, "seasons_right_sign": f"{good}/{tot}",
            "season_good": good, "season_total": tot,
            "favours_challenger": prim["mean"] < 0 if len(removed) else False,
            "removed": _bet_summary(removed), "kept": _bet_summary(kept),
            "champion_bets": _bet_summary(champ_bets),
            "clv_not_worse": (_mean(kept["clv"]) >= _mean(champ_bets["clv"]) - 0.005
                              if len(kept) else False),
            "n_needed": n_for_power(prim["mean"], removed["profit"].std()
                                    if len(removed) > 1 else np.nan)}


def _mean(s) -> float:
    s = pd.Series(s, dtype=float).dropna()
    return float(s.mean()) if len(s) else np.nan


def _bet_summary(b: pd.DataFrame) -> dict:
    if not len(b):
        return {"n": 0}
    by = b.groupby("Season")["profit"].agg(["count", "sum"]).round(2)
    return {"n": int(len(b)), "hit": round(float(b["y_d"].mean()), 3),
            "roi": round(float(b["profit"].mean()), 3),
            "units": round(float(b["profit"].sum()), 2),
            "clv": round(_mean(b["clv"]), 4),
            "by_season": {s: {"n": int(r["count"]), "units": float(r["sum"])}
                          for s, r in by.iterrows()}}


def verdict(r: dict, p_adj: float) -> str:
    if r["kind_"] == "gate" and r["removed"]["n"] == 0:
        return "NO-OP"                      # the gate never binds: nothing to test
    if r["effect"]["n"] < 10:
        return "GREY"                       # too few to say anything
    need = min(3, r["season_total"])
    if not r["favours_challenger"]:
        return "BLUE"
    one_sided = r["effect"]["p"] / 2
    if one_sided > 0.5:
        return "BLUE"
    if p_adj < ALPHA and r["season_good"] >= need and r["clv_not_worse"]:
        return "RED"
    return "GREY"


def run(names: list[str]) -> dict:
    full = load_frame()
    lay = full[full["Season"] >= HEADLINE_FROM].reset_index(drop=True)
    champ = bets(lay, lay["fin_d"].to_numpy(float), lay["cal_d"].to_numpy(float))
    todo = names or list(CHALLENGERS)
    for ctl in ("placebo_random_half", "control_dc_only"):
        if ctl not in todo:
            todo.append(ctl)
    res = {}
    for n in todo:
        c = CHALLENGERS[n]
        res[n] = eval_prob(c, full, champ) if c.kind == "prob" else eval_gate(c, champ)
        res[n]["kind_"] = c.kind
    p_adj = holm({n: r["effect"]["p"] for n, r in res.items()})
    for n, r in res.items():
        r["p_holm"] = round(p_adj[n], 5)
        r["verdict"] = verdict(r, p_adj[n])
    void = any(res[n]["verdict"] == "RED" for n in res if CHALLENGERS[n].control)

    rnd = {"run_at": datetime.now().isoformat(timespec="seconds"),
           "rules_hash": RULES_HASH, "policy": POLICY, "void": void,
           "matches": int(len(lay)), "through": str(lay["Date"].max().date()),
           "champion": _bet_summary(champ),
           "results": {n: {"kind": CHALLENGERS[n].kind,
                           "hypothesis": CHALLENGERS[n].hypothesis,
                           "source": CHALLENGERS[n].source,
                           "control": CHALLENGERS[n].control, **r}
                       for n, r in res.items()}}
    _print(rnd)
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {
        "rules": VERDICT_RULES, "rounds": []}
    ledger["rounds"].append(rnd)
    LEDGER.write_text(json.dumps(ledger, indent=1, default=str))
    print(f"\nledger: {LEDGER} ({len(ledger['rounds'])} rounds)")
    return rnd


def _print(rnd: dict) -> None:
    ch = rnd["champion"]
    print(f"\nBLUE PILL (champion, live Main policy proxy) through {rnd['through']}: "
          f"{ch['n']} bets, hit {ch.get('hit')}, ROI {ch.get('roi')}, "
          f"units {ch.get('units')}, CLV {ch.get('clv')}")
    print("  by season:", ch.get("by_season"))
    print(f"\n{'challenger':22s} {'kind':5s} {'effect':>9s} {'95% CI':>20s} "
          f"{'p':>7s} {'p_holm':>7s} {'seasons':>7s} {'n_need':>7s}  verdict")
    for n, r in rnd["results"].items():
        e = r["effect"]
        ci = f"[{e['lo']:+.3f}, {e['hi']:+.3f}]" if np.isfinite(e.get("lo", np.nan)) else "-"
        tag = " (control)" if r["control"] else ""
        print(f"{n:22s} {r['kind']:5s} {e['mean']:+9.4f} {ci:>20s} {e['p']:7.3f} "
              f"{r['p_holm']:7.3f} {r['seasons_right_sign']:>7s} {r['n_needed']:7d}  "
              f"{r['verdict']}{tag}")
        if r["kind"] == "gate":
            print(f"   removed {r['removed']}\n   kept    {r['kept']}")
        else:
            print(f"   challenger bets {r['bets']}")
    if rnd["void"]:
        print("\nROUND VOID: a negative control came out RED. Fix the harness first.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "list":
        for c in CHALLENGERS.values():
            print(f"{c.name:22s} {c.kind:5s} {c.hypothesis}  [{c.source}]")
    else:
        run(sys.argv[2:])
