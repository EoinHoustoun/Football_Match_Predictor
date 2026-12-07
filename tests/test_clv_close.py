"""CLV must be measured against a real closing price.

football-data.co.uk's plain odds columns (PSD, AvgD, B365D, P<2.5, Avg<2.5 ...)
are PRE-CLOSING prices collected Friday or Tuesday afternoon; the close carries
a "C" (PSCD, BFECD, AvgCD, PC<2.5, BFEC<2.5, AvgC<2.5). Until 22 Nov 2026 the
closing-odds fallback read the plain columns, so under 2.5 "CLV" this season
read +6.2% against an early average where the Betfair close said -4.2%
(data/diagnostics/clv_and_inputs_review_2026-11-22.md).

These tests pin the closing-only fallback order, the per-bet source label, the
loader's closing columns, the per-source summary and the one-off recompute
script. Nothing here touches the network or the live portfolio files.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import data as fpred_data
import portfolio as pf
from scripts import recompute_clv_close as rc


CLOSE = {
    "H":       ("PSCH",   "BFECH",    "AvgCH"),
    "D":       ("PSCD",   "BFECD",    "AvgCD"),
    "A":       ("PSCA",   "BFECA",    "AvgCA"),
    "over25":  ("PC>2.5", "BFEC>2.5", "AvgC>2.5"),
    "under25": ("PC<2.5", "BFEC<2.5", "AvgC<2.5"),
}
EARLY = {
    "H":       ("PSH", "AvgH", "B365H", "MaxH"),
    "D":       ("PSD", "AvgD", "B365D", "MaxD"),
    "A":       ("PSA", "AvgA", "B365A", "MaxA"),
    "over25":  ("P>2.5", "Avg>2.5", "B365>2.5"),
    "under25": ("P<2.5", "Avg<2.5", "B365<2.5"),
}
LABELS = ("pinnacle_close", "betfair_close", "avg_close")


def _row(**cols) -> pd.DataFrame:
    base = {"Date": pd.to_datetime(["2026-10-03"]), "HomeTeam": ["A"], "AwayTeam": ["B"]}
    base.update({k: [v] for k, v in cols.items()})
    return pd.DataFrame(base)


def _lookup(market: str, df: pd.DataFrame):
    return pf.extract_closing_odds_with_source("A", "B", "2026-10-03", market, df)


# ── 1 + 4. Fallback order per market, and the label matches the column ───────

@pytest.mark.parametrize("market", list(CLOSE))
def test_fallback_order_pinnacle_then_betfair_then_average(market):
    ps, bf, avg = CLOSE[market]
    full = _row(**{ps: 3.10, bf: 3.20, avg: 3.30})
    assert _lookup(market, full) == (3.10, ps, "pinnacle_close")

    no_pinnacle = _row(**{ps: np.nan, bf: 3.20, avg: 3.30})
    assert _lookup(market, no_pinnacle) == (3.20, bf, "betfair_close")

    average_only = _row(**{ps: np.nan, bf: np.nan, avg: 3.30})
    assert _lookup(market, average_only) == (3.30, avg, "avg_close")

    # the plain function still returns just the price, for existing callers
    assert pf.extract_closing_odds("A", "B", "2026-10-03", market, full) == 3.10
    assert isinstance(pf.extract_closing_odds("A", "B", "2026-10-03", market, full), float)


def test_source_label_for_every_closing_column():
    for market, cols in CLOSE.items():
        for col, label in zip(cols, LABELS):
            assert pf.closing_source_label(col) == label
    for col in ("PSD", "AvgD", "B365D", "B365CD", "Avg<2.5", None, ""):
        assert pf.closing_source_label(col) is None


# ── 2. An early price is never returned ──────────────────────────────────────

@pytest.mark.parametrize("market", list(EARLY))
def test_early_prices_are_never_returned_as_a_close(market):
    df = _row(**{c: 3.40 for c in EARLY[market]})
    assert pf.extract_closing_odds("A", "B", "2026-10-03", market, df) is None
    assert _lookup(market, df) == (None, None, None)


def test_bet365_close_is_not_a_fallback():
    # Decision 2 of the spec: a single soft book's close is not a yardstick.
    df = _row(**{"B365CD": 3.40, "B365C<2.5": 1.90, "MaxCD": 3.60})
    assert pf.extract_closing_odds("A", "B", "2026-10-03", "D", df) is None
    assert pf.extract_closing_odds("A", "B", "2026-10-03", "under25", df) is None


def test_backfill_leaves_bet_untagged_when_only_early_prices_exist():
    df = _row(**{"PSD": 3.40, "AvgD": 3.50, "B365D": 3.60})
    p = {"bets": [_bet("x", "D", 4.0)]}
    assert pf.backfill_clv_for_settled_bets(p, df) == 0
    assert not {"clv", "closing_odds", "clv_source"} & set(p["bets"][0])


# ── 3. Under 2.5 on a 2026-27 shaped row (no Pinnacle columns at all) ────────

def test_under25_uses_betfair_close_on_a_2026_27_shaped_row():
    df = _row(**{"Avg<2.5": 1.80, "B365<2.5": 1.83,          # early, ignored
                 "BFEC<2.5": 2.02, "AvgC<2.5": 1.91,
                 "BFECD": 3.65, "AvgCD": 3.45})
    assert _lookup("under25", df) == (2.02, "BFEC<2.5", "betfair_close")
    assert _lookup("D", df) == (3.65, "BFECD", "betfair_close")


# ── 10. Static guard: the table holds closing columns only ───────────────────

def test_closing_table_holds_only_closing_columns():
    assert set(pf._CLOSING_ODDS_COLUMNS) == set(CLOSE)
    for market, cols in pf._CLOSING_ODDS_COLUMNS.items():
        assert tuple(cols) == CLOSE[market]
        for col in cols:
            # every name is <book>C<selection>: the close marker sits right
            # after the book prefix and before the selection suffix
            prefix = next(pre for pre in ("PSC", "PC", "BFEC", "AvgC") if col.startswith(pre))
            assert col[len(prefix):] in ("H", "D", "A", ">2.5", "<2.5"), col
            assert col not in {c for early in EARLY.values() for c in early}
    # no pre-closing column anywhere, including ones the loader keeps
    flat = {c for cols in pf._CLOSING_ODDS_COLUMNS.values() for c in cols}
    assert not flat & {"PSH", "PSD", "PSA", "AvgH", "AvgD", "AvgA", "P>2.5", "P<2.5",
                       "Avg>2.5", "Avg<2.5", "B365H", "B365D", "B365A",
                       "B365>2.5", "B365<2.5", "MaxH", "MaxD", "MaxA"}
    assert not any(c.startswith("B365") for c in flat)


# ── 5. load_data keeps the closing columns, with or without Pinnacle ─────────

_BASE_COLS = ["Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
              "HTHG", "HTAG", "HTR", "HS", "AS", "HST", "AST"]
_EARLY_PANEL = ["B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"]
_EARLY_PS = ["PSH", "PSD", "PSA", "P>2.5", "P<2.5"]
_CLOSE_PS = ["PSCH", "PSCD", "PSCA", "PC>2.5", "PC<2.5"]
_CLOSE_OTHER = ["BFECH", "BFECD", "BFECA", "BFEC>2.5", "BFEC<2.5",
                "AvgCH", "AvgCD", "AvgCA", "AvgC>2.5", "AvgC<2.5"]


def _season_csv(path, dates, odds_cols):
    teams = ["Arsenal", "Chelsea", "Everton", "Fulham"]
    rows = []
    for i, d in enumerate(dates):
        h, a = teams[i % 4], teams[(i + 1) % 4]
        row = {"Div": "E0", "Date": d, "HomeTeam": h, "AwayTeam": a,
               "FTHG": 1, "FTAG": 1, "FTR": "D", "HTHG": 0, "HTAG": 0, "HTR": "D",
               "HS": 10, "AS": 9, "HST": 4, "AST": 3}
        row.update({c: round(2.0 + 0.01 * j + 0.1 * i, 2) for j, c in enumerate(odds_cols)})
        rows.append(row)
    pd.DataFrame(rows, columns=_BASE_COLS + odds_cols).to_csv(path, index=False)


@pytest.fixture
def offline_load_data(tmp_path, monkeypatch):
    """`data.load_data` against two local season files, no network at all."""
    def no_network(*a, **k):
        raise AssertionError("load_data tried to reach the network")
    monkeypatch.setattr(fpred_data, "DATA_DIR", tmp_path)
    monkeypatch.setattr(fpred_data, "SEASONS",
                        {"2025-26": "http://invalid/2526/E0.csv",
                         "2026-27": "http://invalid/2627/E0.csv"})
    monkeypatch.setattr(fpred_data, "_LIVE_SEASONS", set())   # never unlink + re-download
    monkeypatch.setattr(fpred_data.requests, "get", no_network)
    monkeypatch.setattr(fpred_data, "_fetch_understat_xg", lambda: pd.DataFrame())
    monkeypatch.setattr(fpred_data, "_cached_fotmob_xg",
                        lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(fpred_data, "load_promoted_team_names", lambda *a, **k: None)
    monkeypatch.setattr(fpred_data, "KNOWN_FD_TEAMS", set())
    monkeypatch.setattr(fpred_data, "XG_COVERAGE", {})
    return tmp_path


def test_load_data_keeps_every_closing_column(offline_load_data):
    tmp = offline_load_data
    _season_csv(tmp / "202526.csv", ["16/08/2025", "23/08/2025", "30/08/2025"],
                _EARLY_PANEL + _EARLY_PS + _CLOSE_PS + _CLOSE_OTHER)
    _season_csv(tmp / "202627.csv", ["15/08/2026", "22/08/2026"],
                _EARLY_PANEL + _CLOSE_OTHER)                    # no Pinnacle columns
    df = fpred_data.load_data()

    assert len(df) == 5
    for col in _CLOSE_PS + _CLOSE_OTHER:
        assert col in df.columns, col
    # everything that was loaded before is still loaded
    for col in _EARLY_PANEL + _EARLY_PS:
        assert col in df.columns, col
    new_season = df[df["Season"] == "2026-27"]
    assert new_season[_CLOSE_PS].isna().all().all()             # absent, not invented
    assert new_season[_CLOSE_OTHER].notna().all().all()
    assert df[df["Season"] == "2025-26"][_CLOSE_PS].notna().all().all()

    # and the CLV lookup on the loaded frame picks the right yardstick
    r = new_season.iloc[0]
    price, col, src = pf.extract_closing_odds_with_source(
        r["HomeTeam"], r["AwayTeam"], str(r["Date"].date()), "under25", df)
    assert (col, src) == ("BFEC<2.5", "betfair_close") and price == r["BFEC<2.5"]
    r = df[df["Season"] == "2025-26"].iloc[0]
    assert pf.extract_closing_odds_with_source(
        r["HomeTeam"], r["AwayTeam"], str(r["Date"].date()), "D", df
    ) == (r["PSCD"], "PSCD", "pinnacle_close")


def test_load_data_does_not_fail_without_any_pinnacle_columns(offline_load_data):
    tmp = offline_load_data
    _season_csv(tmp / "202526.csv", ["16/08/2025", "23/08/2025"], _EARLY_PANEL)
    _season_csv(tmp / "202627.csv", ["15/08/2026", "22/08/2026"],
                _EARLY_PANEL + _CLOSE_OTHER)
    df = fpred_data.load_data()
    assert len(df) == 4
    assert not set(_CLOSE_PS + _EARLY_PS) & set(df.columns)
    assert set(_CLOSE_OTHER) <= set(df.columns)


# ── 6. Backfill writes clv_source ────────────────────────────────────────────

def _bet(bid, market, odds, status="won", **extra) -> dict:
    b = {"id": bid, "home": "A", "away": "B", "date": "2026-10-03",
         "market": market, "selection": market, "model_prob": 0.4, "odds": odds,
         "ev": 0.2, "stake": 200.0, "status": status,
         "profit": 200.0 * (odds - 1) if status == "won" else -200.0,
         "placed_at": "2026-09-29T10:00:00", "settled_at": "2026-10-03T17:00:00"}
    b.update(extra)
    return b


@pytest.mark.parametrize("cols,market,close,source", [
    ({"PSCD": 3.50, "BFECD": 3.70, "AvgCD": 3.40}, "D", 3.50, "pinnacle_close"),
    ({"BFECD": 3.70, "AvgCD": 3.40},               "D", 3.70, "betfair_close"),
    ({"AvgC<2.5": 1.90, "Avg<2.5": 1.75},          "under25", 1.90, "avg_close"),
])
def test_backfill_writes_clv_source(cols, market, close, source):
    p = {"bankroll": 9000.0, "bets": [_bet("x", market, 4.0)]}
    before = dict(p["bets"][0])
    assert pf.backfill_clv_for_settled_bets(p, _row(**cols)) == 1
    bet = p["bets"][0]
    assert bet["closing_odds"] == close
    assert bet["clv"] == round(4.0 / close - 1.0, 4)
    assert bet["clv_source"] == source
    assert {k: bet[k] for k in before} == before
    assert p["bankroll"] == 9000.0


def test_backfill_never_remeasures_a_tagged_bet():
    # Correcting old values is the recompute script's job, not the hourly path.
    legacy = _bet("x", "under25", 2.0, closing_odds=1.80, clv=0.1111)
    p = {"bets": [legacy]}
    before = dict(legacy)
    assert pf.backfill_clv_for_settled_bets(p, _row(**{"BFEC<2.5": 2.10})) == 0
    assert p["bets"][0] == before


# ── 8. clv_summary: per-source and per-market breakdown ──────────────────────

def test_clv_summary_per_source_counts_add_up_to_n():
    p = {"bets": [
        _bet("a", "D", 4.0, clv=0.05, closing_odds=3.8, clv_source="betfair_close"),
        _bet("b", "D", 4.0, clv=-0.02, closing_odds=4.1, clv_source="betfair_close"),
        _bet("c", "under25", 2.0, clv=-0.04, closing_odds=2.1, clv_source="avg_close"),
        _bet("d", "D", 3.5, clv=0.03, closing_odds=3.4, clv_source="pinnacle_close"),
        _bet("e", "under25", 2.0, clv=0.06, closing_odds=1.9),      # pre-fix, no source
        _bet("f", "D", 4.0),                                        # untagged
        _bet("g", "D", 4.0, status="pending", clv=0.5),             # not settled
        _bet("h", "D", 4.0, clv=0.5, type="acca"),                  # accumulator
    ]}
    s = pf.clv_summary(p)
    # existing keys are unchanged
    assert s["n"] == 5
    assert s["median_clv"] == pytest.approx(0.03)
    assert s["mean_clv"] == pytest.approx(np.mean([0.05, -0.02, -0.04, 0.03, 0.06]))
    assert s["pct_positive"] == pytest.approx(60.0)
    assert s["by_market"]["D"]["n"] == 3 and s["by_market"]["under25"]["n"] == 2
    assert set(s["by_market"]["D"]) == {"n", "median", "mean", "pct_pos"}
    # new breakdown
    assert s["source_mix"] == {"betfair_close": 2, "avg_close": 1,
                               "pinnacle_close": 1, "unknown": 1}
    assert sum(s["source_mix"].values()) == s["n"]
    assert sum(v["n"] for v in s["by_source"].values()) == s["n"]
    assert s["by_source"]["betfair_close"]["mean"] == pytest.approx(0.015)
    assert s["by_source"]["betfair_close"]["pct_pos"] == pytest.approx(50.0)
    for market, per_source in s["by_market_source"].items():
        assert sum(v["n"] for v in per_source.values()) == s["by_market"][market]["n"]
    assert s["by_market_source"]["under25"]["avg_close"]["median"] == pytest.approx(-0.04)


def test_clv_summary_empty_keeps_every_key():
    s = pf.clv_summary({"bets": [_bet("f", "D", 4.0)]})
    assert s == {"n": 0, "median_clv": None, "mean_clv": None, "pct_positive": None,
                 "by_market": {}, "by_source": {}, "source_mix": {},
                 "by_market_source": {}}


# ── 7. Recompute script ──────────────────────────────────────────────────────

@pytest.fixture
def recompute_dir(tmp_path, monkeypatch):
    """A data dir with a 2026-27 shaped season CSV and both portfolio files."""
    monkeypatch.setattr(pf, "DATA_DIR", tmp_path)       # the lock file lives here
    pd.DataFrame({
        "Div": ["E0"] * 3,
        "Date": ["03/10/2026", "04/10/2026", "17/10/2026"],
        "HomeTeam": ["A", "C", "E"], "AwayTeam": ["B", "D", "F"],
        "AvgD": [3.60, 3.50, 3.40], "Avg<2.5": [1.80, 1.85, 1.90],       # early
        "BFECD": [3.80, 3.70, 3.60], "BFEC<2.5": [2.05, np.nan, 2.00],
        "AvgCD": [3.55, 3.45, 3.35], "AvgC<2.5": [1.92, 1.95, 1.97],
    }).to_csv(tmp_path / "202627.csv", index=False)

    def portfolio(tag):
        return {
            "initial_bankroll": 10000.0, "bankroll": 12345.67,
            "bets": [
                # draw, already measured against the Betfair close: value stays
                _bet(f"{tag}1", "D", 4.00, closing_odds=3.80, clv=0.0526),
                # under 2.5, measured against the EARLY average: value moves
                _bet(f"{tag}2", "under25", 2.00, status="lost",
                     closing_odds=1.80, clv=0.1111),
                # under 2.5 with no Betfair close: falls to the average close
                _bet(f"{tag}3", "under25", 1.90, closing_odds=1.85, clv=0.027,
                     home="C", away="D", date="2026-10-04"),
                # settled, never tagged, no row in the CSV yet: stays untagged
                _bet(f"{tag}4", "D", 3.90, home="G", away="H", date="2026-11-21"),
                # old early tag, match missing from the CSV: tag is withdrawn
                _bet(f"{tag}5", "D", 3.90, closing_odds=3.70, clv=0.0541,
                     home="X", away="Y", date="2026-10-10"),
                # pending and accumulator bets are never touched
                _bet(f"{tag}6", "D", 3.90, status="pending", profit=0.0,
                     home="E", away="F", date="2026-10-17"),
                {"id": f"{tag}7", "type": "acca", "status": "won", "odds": 9.0,
                 "stake": 10.0, "profit": 80.0, "legs": []},
            ],
            "settings": {"min_prob": 0.21, "auto_markets": ["D", "under25"]},
        }
    for name, tag in (("portfolio.json", "m"), ("portfolio_two.json", "t")):
        (tmp_path / name).write_text(json.dumps(portfolio(tag), indent=2, default=str))
    return tmp_path


def _snapshot(d):
    return {p.name: p.read_bytes() for p in sorted(d.iterdir()) if p.is_file()}


def test_recompute_dry_run_writes_nothing(recompute_dir):
    before = _snapshot(recompute_dir)
    lines: list[str] = []
    assert rc.run(recompute_dir, apply=False, out=lines.append) == 0
    assert _snapshot(recompute_dir) == before           # no write, no backup, no lock file
    text = "\n".join(lines)
    assert "DRY RUN" in text and "Main" in text and "Mock Two" in text
    assert "under25" in text and "betfair_close" in text


def test_recompute_main_defaults_to_dry_run(recompute_dir, monkeypatch):
    seen = {}
    monkeypatch.setattr(rc, "run", lambda d, apply=False, out=print: seen.update(apply=apply) or 0)
    monkeypatch.setattr(rc.os, "chdir", lambda p: None)
    assert rc.main([]) == 0 and seen == {"apply": False}
    assert rc.main(["--apply"]) == 0 and seen == {"apply": True}


def test_recompute_apply_preserves_prev_and_touches_only_clv_fields(recompute_dir):
    originals = {n: json.loads((recompute_dir / n).read_text())
                 for n in ("portfolio.json", "portfolio_two.json")}
    raw_before = {n: (recompute_dir / n).read_bytes() for n in originals}
    assert rc.run(recompute_dir, apply=True, out=lambda s: None) == 0

    for name, stem in (("portfolio.json", "portfolio"), ("portfolio_two.json", "portfolio_two")):
        backups = list(recompute_dir.glob(f"{stem}.backup.*.preClvCloseFix.json"))
        assert len(backups) == 1
        assert backups[0].read_bytes() == raw_before[name]      # verbatim copy

        old, new = originals[name], json.loads((recompute_dir / name).read_text())
        assert rc.verify_only_clv_fields_changed(old, new) == []
        assert new["bankroll"] == old["bankroll"] == 12345.67
        assert new["settings"] == old["settings"]
        assert len(new["bets"]) == len(old["bets"])
        for ob, nb in zip(old["bets"], new["bets"]):
            for key in ("id", "stake", "odds", "status", "profit", "market", "date"):
                assert ob.get(key) == nb.get(key)
            assert set(nb) - set(ob) <= set(rc.CLV_FIELDS)

        b1, b2, b3, b4, b5, b6, b7 = new["bets"]
        # draw: same number, now labelled, old value kept
        assert (b1["closing_odds"], b1["clv"], b1["clv_source"]) == (3.80, 0.0526, "betfair_close")
        assert (b1["closing_odds_prev"], b1["clv_prev"]) == (3.80, 0.0526)
        # under 2.5: early average replaced by the Betfair close, old value kept
        assert (b2["closing_odds"], b2["clv_source"]) == (2.05, "betfair_close")
        assert b2["clv"] == round(2.00 / 2.05 - 1, 4) and b2["clv"] < 0
        assert (b2["closing_odds_prev"], b2["clv_prev"]) == (1.80, 0.1111)
        # no Betfair close on file: average close
        assert (b3["closing_odds"], b3["clv_source"]) == (1.95, "avg_close")
        assert b3["clv_prev"] == 0.027
        # no closing price: stays untagged, nothing invented
        assert not set(rc.CLV_FIELDS) & set(b4)
        # early tag with no close on file: withdrawn, kept in the _prev fields
        assert "clv" not in b5 and "closing_odds" not in b5 and "clv_source" not in b5
        assert (b5["closing_odds_prev"], b5["clv_prev"]) == (3.70, 0.0541)
        # pending and accumulator bets byte-for-byte as before
        assert b6 == old["bets"][5] and b7 == old["bets"][6]


def test_recompute_is_idempotent(recompute_dir):
    assert rc.run(recompute_dir, apply=True, out=lambda s: None) == 0
    after_first = _snapshot(recompute_dir)
    lines: list[str] = []
    assert rc.run(recompute_dir, apply=True, out=lines.append) == 0
    assert _snapshot(recompute_dir) == after_first      # same files, no second backup
    assert any("Nothing to change" in ln for ln in lines)
    # the original pre-fix value survives a second run
    main = json.loads((recompute_dir / "portfolio.json").read_text())
    assert main["bets"][1]["clv_prev"] == 0.1111


def test_recompute_refuses_when_a_run_holds_the_lock(recompute_dir):
    before = {n: (recompute_dir / n).read_bytes()
              for n in ("portfolio.json", "portfolio_two.json")}
    lines: list[str] = []
    with pf.autobet_lock() as held:
        assert held
        assert rc.run(recompute_dir, apply=True, out=lines.append) == 1
    assert {n: (recompute_dir / n).read_bytes() for n in before} == before
    assert not list(recompute_dir.glob("*.backup.*"))


def test_recompute_then_backfill_agree(recompute_dir):
    # A bet the script cannot tag today is tagged by the live backfill once the
    # close is published, with the same rule and label.
    rc.run(recompute_dir, apply=True, out=lambda s: None)
    p = json.loads((recompute_dir / "portfolio.json").read_text())
    df = rc.load_closing_frame(recompute_dir)
    assert pf.backfill_clv_for_settled_bets(p, df) == 0     # nothing left to do
    late = pd.concat([df, pd.DataFrame({
        "Date": pd.to_datetime(["2026-11-21"]), "HomeTeam": ["G"], "AwayTeam": ["H"],
        "BFECD": [3.75]})], ignore_index=True)
    assert pf.backfill_clv_for_settled_bets(p, late) == 1
    assert p["bets"][3]["clv_source"] == "betfair_close"


def test_verify_catches_a_change_outside_the_clv_fields():
    old = {"bankroll": 100.0, "bets": [_bet("a", "D", 4.0)]}
    ok = {"bankroll": 100.0, "bets": [dict(old["bets"][0], clv=0.1, clv_source="avg_close")]}
    assert rc.verify_only_clv_fields_changed(old, ok) == []
    for tamper in ({"stake": 1.0}, {"odds": 9.9}, {"status": "lost"}, {"profit": 0.0}):
        bad = {"bankroll": 100.0, "bets": [dict(old["bets"][0], **tamper)]}
        assert rc.verify_only_clv_fields_changed(old, bad)
    assert rc.verify_only_clv_fields_changed(old, {"bankroll": 99.0, "bets": old["bets"]})
    assert rc.verify_only_clv_fields_changed(old, {"bankroll": 100.0, "bets": []})
