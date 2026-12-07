"""One-off: re-measure stored CLV against real closing prices.

Until 22 Nov 2026 `portfolio._CLOSING_ODDS_COLUMNS` fell back to football-data's
plain odds columns (PSD, AvgD, Avg<2.5 ...), which are PRE-CLOSING prices
collected Friday or Tuesday afternoon. The stored `closing_odds` / `clv` on
settled bets were therefore measured against an early price for every market
except the Betfair draw fallback. `backfill_clv_for_settled_bets` never
re-measures a tagged bet, so the correction is this deliberate one-off.
Evidence: data/diagnostics/clv_and_inputs_review_2026-11-22.md.

Default is a DRY RUN: prints the before and after table and writes nothing.

    .venv/bin/python scripts/recompute_clv_close.py            # dry run
    .venv/bin/python scripts/recompute_clv_close.py --apply    # writes

`--apply`:
  1. takes the runner's lock (`portfolio.autobet_lock`), and stops if a run
     holds it;
  2. backs up both files to `data/portfolio.backup.<ts>.preClvCloseFix.json`
     and `data/portfolio_two.backup.<ts>.preClvCloseFix.json`;
  3. for each settled single bet keeps the old values as `clv_prev` and
     `closing_odds_prev`, then writes the new `closing_odds`, `clv` and
     `clv_source`;
  4. verifies against the backup that only those five fields changed and that
     bankroll, stakes, odds, status, profit and bet count are identical. On any
     mismatch the backup is restored and the script exits non-zero.

Running it twice gives the same file: the second run finds nothing to change,
takes no backup and writes nothing. `clv_prev` always holds the ORIGINAL
pre-fix value and is never overwritten.

Closing prices are read straight from the season CSVs already in `data/`. The
script never calls `data.load_data()` and never touches the network, so run it
after the hourly runner has refreshed the current-season file.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import portfolio as pf  # noqa: E402

BACKUP_TAG = "preClvCloseFix"
CLV_FIELDS = ("closing_odds", "clv", "clv_source", "closing_odds_prev", "clv_prev")
_SEASON_CSV = re.compile(r"^\d{6}\.csv$")       # 202627.csv, as written by load_data
_LEGACY = "early_or_unlabelled"                 # old value with no clv_source
_MARKET_ORDER = ["D", "under25", "over25", "H", "A"]


# ── Closing prices ───────────────────────────────────────────────────────────

def load_closing_frame(data_dir: Path) -> pd.DataFrame:
    """Date, teams and every closing column from the season CSVs on disk.

    Read-only and offline. Dates are parsed day-first exactly as
    `data.load_data` does, so bets match the same rows the live backfill sees.
    """
    wanted = sorted({c for cols in pf._CLOSING_ODDS_COLUMNS.values() for c in cols})
    frames = []
    for path in sorted(Path(data_dir).iterdir()):
        if not _SEASON_CSV.match(path.name):
            continue
        raw = pd.read_csv(path, encoding="latin-1")
        if not {"Date", "HomeTeam", "AwayTeam"} <= set(raw.columns):
            continue
        part = raw[["Date", "HomeTeam", "AwayTeam"]
                   + [c for c in wanted if c in raw.columns]].copy()
        part["Date"] = pd.to_datetime(part["Date"], dayfirst=True, errors="coerce")
        frames.append(part.dropna(subset=["Date", "HomeTeam", "AwayTeam"]))
    if not frames:
        return pd.DataFrame(columns=["Date", "HomeTeam", "AwayTeam"] + wanted)
    return pd.concat(frames, ignore_index=True)


# ── Planning ─────────────────────────────────────────────────────────────────

def _is_settled_single(bet: dict) -> bool:
    return bet.get("status") in ("won", "lost") and bet.get("type") != "acca"


def _season_of(date_str) -> str:
    try:
        d = pd.to_datetime(date_str)
    except Exception:
        return "unknown"
    if pd.isna(d):
        return "unknown"
    start = d.year if d.month >= 7 else d.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def recomputed_bet(bet: dict, df: pd.DataFrame) -> dict:
    """The bet as it should read after the fix. Only CLV fields can differ.

    - a value measured before the source was recorded (no `clv_source`) is
      kept once as `closing_odds_prev` / `clv_prev`;
    - a closing price on file gives new `closing_odds`, `clv`, `clv_source`;
    - no closing price on file: an old early-price value is removed (it stays
      in the `_prev` fields) so the bet is honestly untagged, while a value
      that already carries a `clv_source` is left as it is.
    """
    new = dict(bet)
    if not _is_settled_single(bet):
        return new
    has_old = bet.get("clv") is not None or bet.get("closing_odds") is not None
    legacy = has_old and not bet.get("clv_source")
    if legacy and "clv_prev" not in bet and "closing_odds_prev" not in bet:
        new["closing_odds_prev"] = bet.get("closing_odds")
        new["clv_prev"] = bet.get("clv")
    price, _col, source = pf.extract_closing_odds_with_source(
        bet["home"], bet["away"], bet["date"], bet["market"], df)
    if price is not None:
        new["closing_odds"] = round(float(price), 2)
        new["clv"] = pf.compute_clv(float(bet["odds"]), float(price))
        new["clv_source"] = source
    elif legacy:
        new.pop("closing_odds", None)
        new.pop("clv", None)
    return new


def recompute_portfolio(p: dict, df: pd.DataFrame) -> tuple[dict, int]:
    """Return `(new_portfolio, n_bets_changed)` without touching `p`."""
    out = dict(p)
    bets, changed = [], 0
    for bet in p.get("bets", []):
        nb = recomputed_bet(bet, df)
        changed += nb != bet
        bets.append(nb)
    out["bets"] = bets
    return out, changed


# ── Reporting ────────────────────────────────────────────────────────────────

def _pct(values: list, fn) -> str:
    return f"{fn(np.array(values, dtype=float)) * 100:+6.2f}%" if values else "    n/a"


def _mix(counts: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none"


def summary_rows(name: str, old: dict, new: dict) -> list[dict]:
    """One row per (season, market) plus an ALL row, old against new."""
    groups: dict = {}
    for ob, nb in zip(old.get("bets", []), new.get("bets", [])):
        if not _is_settled_single(ob):
            continue
        for key in ((_season_of(ob.get("date")), ob.get("market", "?")), ("ALL", "ALL")):
            g = groups.setdefault(key, {"n": 0, "old": [], "new": [],
                                        "old_mix": {}, "new_mix": {}})
            g["n"] += 1
            if ob.get("clv") is not None:
                g["old"].append(float(ob["clv"]))
                src = ob.get("clv_source") or _LEGACY
                g["old_mix"][src] = g["old_mix"].get(src, 0) + 1
            if nb.get("clv") is not None:
                g["new"].append(float(nb["clv"]))
                src = nb.get("clv_source") or _LEGACY
                g["new_mix"][src] = g["new_mix"].get(src, 0) + 1

    def _order(key):
        season, market = key
        rank = _MARKET_ORDER.index(market) if market in _MARKET_ORDER else 99
        return (season == "ALL", season, rank, market)

    rows = []
    for key in sorted(groups, key=_order):
        g = groups[key]
        rows.append({
            "portfolio": name, "season": key[0], "market": key[1],
            "n_settled": g["n"],
            "n_old": len(g["old"]), "old_mean": _pct(g["old"], np.mean),
            "old_median": _pct(g["old"], np.median),
            "n_new": len(g["new"]), "new_mean": _pct(g["new"], np.mean),
            "new_median": _pct(g["new"], np.median),
            "untagged_after": g["n"] - len(g["new"]),
            "old_mix": _mix(g["old_mix"]), "new_mix": _mix(g["new_mix"]),
        })
    return rows


def format_table(rows: list[dict]) -> str:
    head = (f"{'portfolio':<9} {'season':<8} {'market':<8} {'n':>3} | "
            f"{'old n':>5} {'old mean':>8} {'old med':>8} | "
            f"{'new n':>5} {'new mean':>8} {'new med':>8} {'untag':>5} | new source mix")
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(
            f"{r['portfolio']:<9} {r['season']:<8} {r['market']:<8} {r['n_settled']:>3} | "
            f"{r['n_old']:>5} {r['old_mean']:>8} {r['old_median']:>8} | "
            f"{r['n_new']:>5} {r['new_mean']:>8} {r['new_median']:>8} "
            f"{r['untagged_after']:>5} | {r['new_mix']}")
    return "\n".join(lines)


# ── Verification ─────────────────────────────────────────────────────────────

def verify_only_clv_fields_changed(before: dict, after: dict) -> list[str]:
    """Every difference between two portfolio states outside the five CLV
    fields, as readable strings. Empty list means the change is clean."""
    problems = []
    if set(before) != set(after):
        problems.append(f"top-level keys differ: {sorted(set(before) ^ set(after))}")
    for key in before:
        if key != "bets" and before.get(key) != after.get(key):
            problems.append(f"top-level '{key}' changed")
    b_bets, a_bets = before.get("bets", []), after.get("bets", [])
    if len(b_bets) != len(a_bets):
        problems.append(f"bet count {len(b_bets)} -> {len(a_bets)}")
        return problems
    for i, (b, a) in enumerate(zip(b_bets, a_bets)):
        for key in (set(b) | set(a)) - set(CLV_FIELDS):
            if key not in b or key not in a or b[key] != a[key]:
                problems.append(f"bet {i} ({b.get('id')}): field '{key}' changed")
    return problems


# ── IO ───────────────────────────────────────────────────────────────────────

def _dump(p: dict) -> str:
    # Same serialisation as portfolio.save_portfolio, so untouched bets keep
    # their exact bytes.
    return json.dumps(p, indent=2, default=str)


def _targets(data_dir: Path) -> list[tuple[str, Path, str]]:
    return [("Main", data_dir / "portfolio.json", "portfolio"),
            ("Mock Two", data_dir / "portfolio_two.json", "portfolio_two")]


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def run(data_dir: Path, apply: bool = False, out=print) -> int:
    """Dry run (default) or apply. Returns a process exit code."""
    data_dir = Path(data_dir)
    df = load_closing_frame(data_dir)
    out(f"Mode: {'APPLY' if apply else 'DRY RUN (nothing is written)'}")
    out(f"Closing prices: {len(df)} matches from the season CSVs in {data_dir}")

    def _plan() -> list[dict]:
        plans = []
        for name, path, stem in _targets(data_dir):
            if not path.exists():
                out(f"{name}: {path} does not exist, skipped")
                continue
            text = path.read_text()
            old = json.loads(text)          # raw: no settings back-fill
            new, changed = recompute_portfolio(old, df)
            plans.append({"name": name, "path": path, "stem": stem, "text": text,
                          "old": old, "new": new, "changed": changed})
        return plans

    def _report(plans: list[dict]) -> None:
        rows = [r for pl in plans for r in summary_rows(pl["name"], pl["old"], pl["new"])]
        out("")
        out("CLV = taken odds / close - 1. 'old' is what is stored today, 'new' is "
            "against closing prices only.")
        out(format_table(rows))
        out("")
        for pl in plans:
            lost = sum(1 for ob, nb in zip(pl["old"]["bets"], pl["new"]["bets"])
                       if ob.get("clv") is not None and nb.get("clv") is None)
            no_close = [f"{nb.get('date')} {nb.get('home')} v {nb.get('away')} ({nb.get('market')})"
                        for nb in pl["new"]["bets"]
                        if _is_settled_single(nb) and nb.get("clv") is None]
            problems = verify_only_clv_fields_changed(pl["old"], pl["new"])
            out(f"{pl['name']}: {pl['changed']} of {len(pl['old'].get('bets', []))} bets "
                f"would change; {lost} lose an early-price tag with no close on file; "
                f"{len(no_close)} settled singles have no closing price yet; "
                f"fields outside the five CLV fields touched: {len(problems)}; "
                f"file re-serialises byte-identical: {_dump(pl['old']) == pl['text']}")
            for line in no_close:
                out(f"    no close yet: {line}")

    if not apply:
        _report(_plan())
        out("")
        out("Dry run only. Re-run with --apply to write (takes the runner lock, "
            "backs up both files first).")
        return 0

    with pf.autobet_lock() as held:
        if not held:
            out("Another auto-bet run holds data/autobet.lock. Nothing written; "
                "try again in a minute.")
            return 1
        plans = _plan()                      # read under the lock
        _report(plans)
        for pl in plans:
            problems = verify_only_clv_fields_changed(pl["old"], pl["new"])
            if problems:
                out(f"ABORT before writing {pl['name']}: " + "; ".join(problems[:5]))
                return 1
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        todo = [pl for pl in plans if pl["changed"]]
        if not todo:
            out("Nothing to change: both files already measured against the close. "
                "No backup taken, nothing written.")
            return 0
        # Back up BOTH files before the first write, as the portfolio rule asks.
        for pl in plans:
            backup = data_dir / f"{pl['stem']}.backup.{ts}.{BACKUP_TAG}.json"
            shutil.copy2(pl["path"], backup)
            if backup.read_bytes() != pl["path"].read_bytes():
                out(f"ABORT: backup {backup} is not byte-identical. Nothing written.")
                return 1
            pl["backup"] = backup
            out(f"Backup: {backup}")
        for pl in todo:
            _write_atomic(pl["path"], _dump(pl["new"]))
            before = json.loads(pl["backup"].read_text())
            after = json.loads(pl["path"].read_text())
            problems = verify_only_clv_fields_changed(before, after)
            if after != json.loads(_dump(pl["new"])):
                problems.append("file on disk does not match the planned state")
            if problems:
                shutil.copy2(pl["backup"], pl["path"])
                out(f"VERIFY FAILED for {pl['name']}, backup restored: "
                    + "; ".join(problems[:5]))
                return 1
            out(f"{pl['name']}: wrote {pl['changed']} bets. Verified against the backup: "
                f"only {', '.join(CLV_FIELDS)} differ; bankroll "
                f"{after.get('bankroll')} and {len(after.get('bets', []))} bets unchanged.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--apply", action="store_true",
                    help="write the corrected values (default is a dry run)")
    args = ap.parse_args(argv)
    os.chdir(ROOT)                           # portfolio paths are relative to the repo
    return run(Path(pf.DATA_DIR), apply=args.apply)


if __name__ == "__main__":
    sys.exit(main())
