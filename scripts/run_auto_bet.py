"""Standalone auto-bet runner for F_PRED.

Runs auto_place_value_bets + auto_settle on both portfolios *outside* of
Streamlit's runtime so bets get placed even when nobody has the app open.
Designed for cron/launchd. Activity is appended to data/activity.log
(JSON Lines), which the home-screen activity feed in app.py reads.

Manual usage:
    python3 scripts/run_auto_bet.py

Cron example (every hour, 5 min after the hour):
    5 * * * * cd /path/to/F_PRED && /usr/bin/env python3 scripts/run_auto_bet.py

For macOS launchd, see scripts/com.eoinhoustoun.fpred.plist.
"""
from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

# Make the project root importable when invoked from anywhere
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from data import (  # noqa: E402
    load_data, xg_ok, add_rolling_features, fetch_upcoming_fixtures,
    fetch_espn_results, get_current_stats, get_current_elo, team_match_counts,
)
from models import (  # noqa: E402
    compute_dixon_coles_ratings, compute_draw_dc_ratings,
    compute_mock_two_dc_ratings,
    train_xgb, train_draw_xgb,
    backtest_models,
    blend_dc, blend_draw_specialist,
    predict_dixon_coles, predict_dixon_coles_kn,
    predict_xgb, predict_draw_xgb,
    seed_promoted_teams,
    seed_promoted_elo,
    promoted_elo_offsets,
)
import portfolio as pf  # noqa: E402

import preview  # noqa: E402

ACTIVITY_LOG = ROOT / preview.DATA_DIR / "activity.log"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_event(event_type: str, **kwargs) -> None:
    """Append a JSON-Lines event to the activity log."""
    if preview.ACTIVE:
        return
    ACTIVITY_LOG.parent.mkdir(exist_ok=True)
    entry = {"ts": _now_iso(), "type": event_type, **kwargs}
    with ACTIVITY_LOG.open("a") as f:
        f.write(json.dumps(entry, default=str) + "\n")
    try:
        import notify   # phone push for bets, settlements, errors; never raises
        notify.notify_event(entry)
    except Exception:
        pass


def _full_predict(home, away, dc_r, dc_draw_r, xgb_m, feat_cols,
                  draw_xgb_m, draw_fc, hs, as_):
    dc_pred = predict_dixon_coles(home, away, dc_r)
    xgb_p   = predict_xgb(xgb_m, feat_cols, hs, as_)
    dc_blend = blend_dc(dc_pred, xgb_p)
    draw_xgb_prob = predict_draw_xgb(draw_xgb_m, draw_fc, hs, as_)
    final = blend_draw_specialist(dc_blend, dc_draw_r, draw_xgb_prob, home, away)
    return dc_pred, final


def _full_predict_v2(home, away, dc_kn_r, dc_draw_r, xgb_m, feat_cols,
                     draw_xgb_m, draw_fc, hs, as_):
    kn_pred = predict_dixon_coles_kn(home, away, dc_kn_r)
    xgb_p   = predict_xgb(xgb_m, feat_cols, hs, as_)
    kn_blend = blend_dc(kn_pred, xgb_p)
    draw_xgb_prob = predict_draw_xgb(draw_xgb_m, draw_fc, hs, as_)
    final = blend_draw_specialist(kn_blend, dc_draw_r, draw_xgb_prob, home, away)
    return kn_pred, final


def seeded_ratings_for(fixtures, dc_r, dc_draw_r, dc_kn_r):
    """Seed every unrated side in the fixture list into all three ratings dicts.

    `predict_dixon_coles` falls back to 0.0 for an unknown team, and 0.0 is
    league average rather than "unknown", so a promoted side would otherwise be
    priced as a mid-table club. The three fits have to be seeded together: the
    standard DC, the draw specialist and the K-N variant all price the same
    fixture, and seeding one of them would quote it three different ways.

    Betting on seeded sides stays blocked by the no-history gate in
    `place_candidates`. Seeding is so the prices read honestly, not so they can
    be staked. This mirrors `cached_promoted_seeding` in app.py.
    """
    names = [t for f in fixtures for t in (f["home"], f["away"])]
    if not names:
        return dc_r, dc_draw_r, dc_kn_r
    return (seed_promoted_teams(dc_r, names),
            seed_promoted_teams(dc_draw_r, names),
            seed_promoted_teams(dc_kn_r, names))


def place_candidates(main_port, mt_port, main_cands, mt_cands,
                     calibrators=None, bin_variances=None,
                     match_counts=None, skip_log=None):
    """Run both portfolios' auto-bet paths, with the no-history gate armed.

    `match_counts` is not optional in spirit: `should_skip_unrated` treats
    absent counts as "gate disabled", so omitting it here is what let the runner
    diverge from app.py in the first place. Pass `team_match_counts(df)`.

    Returns (placed_main, placed_mt). A portfolio with auto-bet off is left
    untouched.
    """
    placed_main: list[dict] = []
    placed_mt:   list[dict] = []

    if bool(main_port["settings"].get("auto_bet_enabled", False)):
        thr = float(main_port["settings"].get("auto_bet_threshold", 0.40))
        placed_main = pf.auto_place_value_bets(
            main_port, main_cands, thr,
            calibrators=calibrators,
            match_counts=match_counts,
            skip_log=skip_log,
        )
    if bool(mt_port["settings"].get("auto_bet_enabled", False)):
        thr = float(mt_port["settings"].get("auto_bet_threshold", 0.40))
        placed_mt = pf.auto_place_value_bets_v2(
            mt_port, mt_cands, thr,
            calibrators=calibrators, bin_variances=bin_variances,
            match_counts=match_counts,
            skip_log=skip_log,
        )
    return placed_main, placed_mt


def main() -> int:
    if preview.ACTIVE:
        print("Preview mode: the auto-bet runner does nothing.")
        return 0
    log_event("run_started")
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] Loading data and fitting models…")

    try:
        df = load_data()
        df_features = add_rolling_features(df)
    except Exception as e:
        log_event("fatal", stage="data_load", error=str(e))
        raise

    # Fit models (no streamlit cache available outside runtime)
    dc_r          = compute_dixon_coles_ratings(df)
    dc_draw_r     = compute_draw_dc_ratings(df)
    # Mock Two's Dixon-Coles layer follows its own setting (K-N by default,
    # scaled-xG trial since 22 Nov 2026). Read-only peek at the settings here;
    # the portfolio itself is loaded after the fits, as before.
    dc_kn_r       = compute_mock_two_dc_ratings(
        df, pf.load_portfolio_two().get("settings", {}))
    xgb_m, fcols  = train_xgb(df_features)
    dxgb_m, dfc   = train_draw_xgb(df_features)
    elo_dict      = get_current_elo(df)
    teams         = sorted(set(df["HomeTeam"].unique()) | set(df["AwayTeam"].unique()))

    # Calibrators (10-week walk-forward backtest)
    print(f"[{datetime.now():%H:%M:%S}] Fitting isotonic calibrators…")
    # Forty weeks, matching app.py. Ten is 80 matches pre-season, which
    # isotonic turns into a staircase (see MIN_CALIBRATION_SAMPLES).
    bt_main = backtest_models(df, df_features, test_weeks=40)
    calibrators = pf.fit_calibrators_from_backtest(bt_main)
    bin_variances = {
        "H": pf.compute_per_bin_variance(bt_main, "H"),
        "D": pf.compute_per_bin_variance(bt_main, "D"),
        "A": pf.compute_per_bin_variance(bt_main, "A"),
    }

    # Load portfolios
    main_port = pf.load_portfolio()
    mt_port   = pf.load_portfolio_two()

    # Auto-settle prior pendings. Log only the bets THIS run settled: the old
    # rule (anything settled today) re-logged earlier settlements every time a
    # later one landed the same day.
    pend_before = {("main", b["id"]) for b in main_port["bets"] if b["status"] == "pending"} | \
                  {("mt", b["id"]) for b in mt_port["bets"] if b["status"] == "pending"}
    # ESPN scores settle a bet provisionally when football-data is late;
    # football-data confirms or corrects it on a later run.
    backup = None
    backup_days = pf.backup_result_days([main_port, mt_port], df)
    if backup_days:
        try:
            backup = fetch_espn_results(backup_days)
        except Exception as e:
            log_event("error", stage="backup_results", error=str(e))

    def _corrected(line):
        def _log(b):
            log_event("resettled", portfolio=line,
                      match=f"{b.get('home','?')} vs {b.get('away','?')}",
                      market=b.get("market"), result=b["status"],
                      was=b.get("resettled_from"), profit=b.get("profit") or 0)
        return _log

    n_settled_main = pf.auto_settle(main_port, df, backup, _corrected("main"))
    n_settled_mt   = pf.auto_settle(mt_port, df, backup, _corrected("mt"))
    for line, port in (("main", main_port), ("mt", mt_port)):
        for b in port["bets"]:
            if (line, b.get("id")) in pend_before and b["status"] in ("won", "lost"):
                log_event("settled", portfolio=line,
                          match=f"{b.get('home','?')} vs {b.get('away','?')}",
                          market=b.get("market"), result=b["status"],
                          profit=b.get("profit") or 0,
                          source=b.get("settle_source", "football-data"))

    # Closing-line value backfill
    pf.backfill_clv_for_settled_bets(main_port, df)
    pf.backfill_clv_for_settled_bets(mt_port, df)

    # Auto-bet — needs API key + at least one portfolio with auto_bet_enabled
    api_key = main_port.get("settings", {}).get("odds_api_key", "").strip()
    main_enabled = bool(main_port["settings"].get("auto_bet_enabled", False))
    mt_enabled   = bool(mt_port["settings"].get("auto_bet_enabled", False))

    if not api_key:
        log_event("warning", message="No Odds API key configured — auto-bet skipped")
    elif not (main_enabled or mt_enabled):
        log_event("info", message="Auto-bet is disabled on both portfolios")
    elif not xg_ok(df):
        # Settled above, saved below; no bets on the shots proxy.
        print("  Real xG is missing: no bets placed this run")
        log_event("warning", message="Real xG coverage too low: auto-bet blocked")
    else:
        print(f"[{datetime.now():%H:%M:%S}] Fetching upcoming fixtures + live odds…")
        try:
            fixtures = fetch_upcoming_fixtures(lookahead_days=14)
        except Exception as e:
            fixtures = []
            log_event("error", stage="fixtures", error=str(e))
        try:
            live_odds_map = pf.fetch_live_odds(api_key)
        except Exception as e:
            live_odds_map = {}
            log_event("error", stage="live_odds", error=str(e))

        if not fixtures:
            log_event("warning", message="No upcoming fixtures found")
        elif not live_odds_map:
            log_event("warning", message="Live odds map empty (cache miss + no API headroom?)")
        else:
            # Seed promoted sides before pricing, exactly as app.py does, so a
            # promoted fixture is quoted off the empirical prior instead of
            # league average — and stays visible instead of vanishing below.
            dc_r, dc_draw_r, dc_kn_r = seeded_ratings_for(
                fixtures, dc_r, dc_draw_r, dc_kn_r)
            teams = set(teams) | set(dc_r.get("attacks", {}))
            # Same for Elo, fed in as the ENTRY rating rather than pasted on
            # afterwards, so it survives the team actually playing.
            _names = [t for f in fixtures for t in (f["home"], f["away"])]
            elo_dict = get_current_elo(
                df, entry_offsets=promoted_elo_offsets(_names))
            # Before a promoted side has played it is absent from the series
            # entirely, so fill it in for display and for candidate metadata.
            elo_dict = seed_promoted_elo(
                elo_dict, _names,
                active=set(df[df['Season'] == df['Season'].max()]['HomeTeam']))

            main_cands: list[dict] = []
            mt_cands:   list[dict] = []
            for fix in fixtures:
                h, a = fix["home"], fix["away"]
                if h not in teams or a not in teams:
                    # Was a bare continue, which made promoted sides invisible:
                    # in 2026-27 that silently hid 2 of the 10 opening fixtures.
                    unknown = [t for t in (h, a) if t not in teams]
                    log_event("fixture_skipped", reason="unknown_team",
                              match=f"{h} vs {a}",
                              detail=f"{', '.join(unknown)} not in the model's team list")
                    continue
                api_o = live_odds_map.get((h, a), {})
                if not api_o or "H" not in api_o:
                    continue
                try:
                    hs = get_current_stats(df, h, elo_dict=elo_dict)
                    as_ = get_current_stats(df, a, elo_dict=elo_dict)
                    dc_p, main_res = _full_predict(h, a, dc_r, dc_draw_r,
                                                    xgb_m, fcols, dxgb_m, dfc, hs, as_)
                    _kn_p, mt_res = _full_predict_v2(h, a, dc_kn_r, dc_draw_r,
                                                      xgb_m, fcols, dxgb_m, dfc, hs, as_)
                except Exception as e:
                    log_event("error", stage="predict",
                              match=f"{h} vs {a}", error=str(e))
                    continue

                ds = fix["date"].isoformat()
                pinn = api_o.get("_pinnacle") if isinstance(api_o, dict) else None
                sharp_1x2 = ({k: float(pinn[k]) for k in ("H", "D", "A")}
                             if pinn and all((pinn.get(k) or 0) > 1 for k in ("H", "D", "A"))
                             else None)
                p_o25 = dc_p.get("over_25", 0.5)

                for mkt, m_prob, mt_prob, lbl in [
                    ("H",       main_res["home_win"], mt_res["home_win"], f"Home Win ({h})"),
                    ("D",       main_res["draw"],     mt_res["draw"],     "Draw"),
                    ("A",       main_res["away_win"], mt_res["away_win"], f"Away Win ({a})"),
                    ("over25",  p_o25,                p_o25,              "Over 2.5 Goals"),
                    ("under25", 1.0 - p_o25,          1.0 - p_o25,        "Under 2.5 Goals"),
                ]:
                    place_o = api_o.get(mkt)
                    if not place_o:
                        continue
                    detect_o = pinn.get(mkt) if pinn else None
                    ev_ref = detect_o if (detect_o and detect_o > 1) else place_o
                    base = dict(home=h, away=a, date=ds, market=mkt, selection=lbl,
                                odds=place_o, detect_odds=detect_o,
                                home_elo=elo_dict.get(h), away_elo=elo_dict.get(a))
                    main_cands.append({**base, "model_prob": m_prob, "sharp_1x2": sharp_1x2,
                                        "ev": pf.compute_ev(m_prob, ev_ref) if ev_ref else -1})
                    mt_cands.append({**base, "model_prob": mt_prob, "sharp_1x2": sharp_1x2,
                                      "ev": pf.compute_ev(mt_prob, ev_ref) if ev_ref else -1})

            # Place via the existing portfolio paths, with the no-history gate
            # armed. Counted once and shared by both lines, as in app.py.
            match_counts = team_match_counts(df)
            skip_log: list[dict] = []
            placed_main, placed_mt = place_candidates(
                main_port, mt_port, main_cands, mt_cands,
                calibrators=calibrators, bin_variances=bin_variances,
                match_counts=match_counts, skip_log=skip_log,
            )
            for portfolio, placed in (("main", placed_main), ("mt", placed_mt)):
                for b in placed:
                    log_event("auto_bet_placed", portfolio=portfolio,
                              match=f"{b['home']} vs {b['away']}",
                              market=b["market"], selection=b["selection"],
                              stake=b["stake"], odds=b["odds"], ev=b["ev"])
            if placed_main:
                print(f"  Main: placed {len(placed_main)} bet(s)")
            if placed_mt:
                print(f"  Mock Two: placed {len(placed_mt)} bet(s)")

            # A silent skip is how two invisible fixtures happened. Log one
            # line per distinct fixture rather than one per market.
            for match in dict.fromkeys(
                    f"{e['home']} vs {e['away']}" for e in skip_log
                    if e.get("reason") == "no_history"):
                log_event("fixture_skipped", reason="no_history", match=match,
                          detail="too little top-flight history to rate")

    # Persist
    pf.save_portfolio(main_port)
    pf.save_portfolio_two(mt_port)

    # CLV snapshot at end of run — informs the home-screen "edge alive" indicator
    main_clv = pf.clv_summary(main_port)
    mt_clv   = pf.clv_summary(mt_port)
    log_event("clv_snapshot", portfolio="main",
              median_clv=main_clv.get("median_clv"),
              pct_positive=main_clv.get("pct_positive"),
              n=main_clv.get("n"),
              source_mix=main_clv.get("source_mix"))
    log_event("clv_snapshot", portfolio="mt",
              median_clv=mt_clv.get("median_clv"),
              pct_positive=mt_clv.get("pct_positive"),
              n=mt_clv.get("n"),
              source_mix=mt_clv.get("source_mix"))
    log_event("run_completed")
    print(f"[{datetime.now():%H:%M:%S}] Done.")
    return 0


def main_locked() -> int:
    """`main` under the shared auto-bet lock. This run loads the portfolios,
    trains for minutes, then saves them whole; without the lock an app session
    placing bets in that window would have them overwritten."""
    with pf.autobet_lock() as got:
        if not got:
            log_event("info", message="auto-bet already running elsewhere; skipped")
            return 0
        return main()


def daily_fpl_snapshot() -> None:
    """Once per UTC day, save FPL availability flags (fpl_snapshot.py). Runs
    after the betting pass, outside the lock; never raises, never blocks a bet."""
    try:
        import fpl_snapshot
        r = fpl_snapshot.take_daily_snapshot()
        if r.get("status") == "saved":
            log_event("fpl_snapshot", players=r.get("players"), flagged=r.get("flagged"))
        elif r.get("status") == "error":
            log_event("warning", stage="fpl_snapshot", message=r.get("error"))
    except Exception as e:
        log_event("warning", stage="fpl_snapshot", message=str(e))


if __name__ == "__main__":
    code = 1
    try:
        code = main_locked()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
    except Exception as e:
        log_event("fatal", error=str(e), trace=traceback.format_exc())
        print(f"FATAL: {e}", file=sys.stderr)
    daily_fpl_snapshot()
    sys.exit(code)
