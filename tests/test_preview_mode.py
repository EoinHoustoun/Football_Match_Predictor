"""Preview mode cannot bet, settle, notify, save or spend odds API quota."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_preview_data as mk  # noqa: E402
import matchday as md  # noqa: E402
import notify  # noqa: E402
import portfolio as pf  # noqa: E402
import preview  # noqa: E402
import season_archive as sa  # noqa: E402

PENDING = {"id": "b1", "home": "A", "away": "B", "date": "2026-10-10", "market": "D",
           "odds": 3.5, "stake": 10.0, "status": "pending", "model_prob": 0.33,
           "type": "single"}


@pytest.fixture
def live(tmp_path):
    """A stand-in live folder: <tmp>/live/data."""
    d = tmp_path / "live" / "data"
    d.mkdir(parents=True)
    port = {"initial_bankroll": 100.0, "bankroll": 90.0, "bets": [PENDING],
            "settings": {"odds_api_key": "SECRET", "auto_bet_enabled": True}}
    for n in ("portfolio.json", "portfolio_two.json"):
        (d / n).write_text(json.dumps(port))
    (d / "portfolio.backup.20260101_000000.json").write_text("{}")
    (d / "notify.json").write_text(json.dumps({"topic": "secret-topic", "enabled": True}))
    (d / "activity.log").write_text('{"ts": "2026-10-01T00:00:00", "type": "run_completed"}\n')
    (d / "live_odds_cache.json").write_text(json.dumps({"A|B": {"H": 2.0, "D": 3.5, "A": 4.0}}))
    return d


def _state(folder: Path) -> dict:
    return {str(p.relative_to(folder)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in folder.rglob("*") if p.is_file()}


@pytest.fixture
def on(monkeypatch, live):
    """Preview on, with the modules pointed at the stand-in files, so a guard
    that failed would really change something the test can see."""
    monkeypatch.setattr(preview, "ACTIVE", True)
    monkeypatch.setattr(pf, "DATA_DIR", live)
    monkeypatch.setattr(pf, "PORTFOLIO_FILE", live / "portfolio.json")
    monkeypatch.setattr(pf, "MOCK2_PORTFOLIO_FILE", live / "portfolio_two.json")
    monkeypatch.setattr(pf, "_LIVE_ODDS_CACHE", live / "live_odds_cache.json")
    monkeypatch.setattr(pf, "_API_USAGE_FILE", live / "odds_api_usage.json")
    monkeypatch.setattr(pf, "_ODDS_SNAPSHOT_DIR", live / "odds_snapshots")
    monkeypatch.setattr(notify, "CONFIG", live / "notify.json")
    monkeypatch.setattr(notify, "SENT", live / "notify_sent.json")
    monkeypatch.setattr(sa, "SEASONS_DIR", live / "seasons")
    before = _state(live)
    yield live
    assert _state(live) == before, "preview mode changed a file"


# ── each guarded path (the fixture also checks no file changed) ──────────────
def test_portfolio_saves_do_nothing(on):
    pf.save_portfolio({"bets": []})
    pf.save_portfolio_two({"bets": []})


def test_auto_bet_lock_is_never_granted(on):
    with pf.autobet_lock() as got:
        assert got is False


def test_nothing_settles(on):
    p = pf.load_portfolio()
    df = pd.DataFrame({"Date": [pd.Timestamp("2026-10-10")], "HomeTeam": ["A"],
                       "AwayTeam": ["B"], "FTHG": [1], "FTAG": [1], "FTR": ["D"]})
    assert pf.auto_settle(p, df) == 0
    assert p["bets"][0]["status"] == "pending" and p["bankroll"] == 90.0


def test_the_same_bet_does_settle_when_preview_is_off(live):
    p = json.loads((live / "portfolio.json").read_text())
    df = pd.DataFrame({"Date": [pd.Timestamp("2026-10-10")], "HomeTeam": ["A"],
                       "AwayTeam": ["B"], "FTHG": [1], "FTAG": [1], "FTR": ["D"]})
    assert pf.auto_settle(p, df) == 1


def test_odds_come_from_the_stale_cache_without_an_api_call(on, monkeypatch):
    old = time.time() - 72 * 3600
    cache = on / "live_odds_cache.json"
    stamp = cache.stat().st_mtime_ns
    os.utime(cache, (old, old))
    monkeypatch.setattr(pf.requests, "get", lambda *a, **k: pytest.fail("odds API called"))
    monkeypatch.setenv("ODDS_API_KEY", "REAL")
    assert pf.resolve_odds_api_key("REAL") == "preview"
    assert pf.fetch_live_odds("REAL")[("A", "B")]["D"] == 3.5
    cache.unlink()
    assert pf.fetch_live_odds("REAL") == {}
    assert pf._record_api_call() is False
    cache.write_text(json.dumps({"A|B": {"H": 2.0, "D": 3.5, "A": 4.0}}))
    os.utime(cache, ns=(stamp, stamp))


def test_no_notification_even_with_a_working_sender(on):
    def sender(cfg, msg):
        pytest.fail("notification sent")
    assert notify.notify_event({"type": "error", "stage": "x", "error": "boom"}, sender) is False
    assert notify.send_test(sender) is False


def test_prematch_log_is_not_written(on):
    pred = {"home": "A", "away": "B", "date": "2099-01-01",
            "main": {"home_win": .4, "draw": .3, "away_win": .3}}
    assert md.record_prematch([pred], path=str(on / "prediction_log.json")) == 0


def test_seasons_cannot_be_archived_or_reset(on):
    for call in (lambda: sa.archive_season("2025-26"),
                 lambda: sa.set_opening_bankroll(main=100.0),
                 lambda: sa.reset_for_new_season("2027-28", closing_season="2026-27",
                                                 initial_bankroll=100.0),
                 lambda: sa._backup(pf.PORTFOLIO_FILE, "x")):
        with pytest.raises(sa.ArchiveError):
            call()


def test_hourly_runner_does_nothing(on, monkeypatch):
    import run_auto_bet as runner
    monkeypatch.setattr(runner, "ACTIVITY_LOG", on / "activity.log")
    monkeypatch.setattr(runner, "load_data", lambda: pytest.fail("runner started"))
    assert runner.main() == 0 and runner.main_locked() == 0


def test_app_writers_check_the_flag():
    """app.py runs on import, so check its own writers in the source."""
    import ast
    tree = ast.parse((ROOT / "app.py").read_text())
    funcs = {n.name: ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for name in ("_log_activity_event", "_save_gw_history", "_session_auto_bet",
                 "_session_auto_bet_run", "main"):
        assert "if preview.ACTIVE:" in funcs[name], name
    assert 'Path("data' not in (ROOT / "app.py").read_text()


# ── the copy ─────────────────────────────────────────────────────────────────
def test_copy_leaves_the_source_alone_and_drops_secrets(live, tmp_path):
    before = _state(live)
    dest = mk.make(live, tmp_path / "copy")
    assert _state(live) == before
    names = {p.name for p in dest.iterdir()}
    assert "notify.json" not in names and not any(".backup." in n for n in names)
    assert "SECRET" not in (dest / "portfolio.json").read_text()
    assert json.loads((dest / "portfolio.json").read_text())["bets"] == [PENDING]


def test_copy_refuses_unsafe_destinations(live, tmp_path):
    other = tmp_path / "someone_elses_folder"
    other.mkdir()
    for dest in (live, live / "inside", live.parent, other):
        with pytest.raises(SystemExit):
            mk.make(live, dest)
    assert other.exists()


# ── the process-wide backstop (audit hooks are permanent, so a subprocess) ───
def _run(code: str, data_dir=None):
    env = {**os.environ, "FPRED_PREVIEW": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("FPRED_DATA_DIR", None)
    if data_dir:
        env["FPRED_DATA_DIR"] = str(data_dir)
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)


def test_refuses_to_start_without_a_marked_copy(live):
    for d in (None, live, ROOT / "data"):
        r = _run("import preview", d)
        assert r.returncode != 0 and "Refusing to start" in r.stderr


def test_refuses_a_marker_inside_the_live_folder(live):
    (live / mk.MARKER).write_text(json.dumps({"source": str(live)}))
    r = _run("import preview", live)
    assert r.returncode != 0 and "live data folder" in r.stderr


def test_backstop_blocks_writes_network_and_commands(live, tmp_path):
    copy = mk.make(live, tmp_path / "copy")
    before = _state(live)
    code = f"""
import os, shutil, socket, subprocess
from pathlib import Path
import preview
live, copy = Path({str(live)!r}), Path({str(copy)!r})
def blocked(fn):
    try: fn()
    except preview.PreviewBlocked: return
    raise SystemExit("NOT BLOCKED: " + fn.__name__)
def live_write(): (live / "portfolio.json").write_text("x")
def live_append(): open(live / "activity.log", "a")
def live_new(): (live / "new.txt").write_text("x")
def live_delete(): os.remove(live / "portfolio.json")
def live_replace(): os.replace(copy / "ok.txt", live / "portfolio.json")
def live_low_level(): os.open(live / "portfolio.json", os.O_WRONLY)
def live_mkdir(): (live / "d").mkdir()
def code_dir(): (live.parent / "app.py").write_text("x")
def copy_portfolio(): (copy / "portfolio.json").write_text("x")
def copy_log(): open(copy / "activity.log", "a")
def odds_api(): socket.getaddrinfo("api.the-odds-api.com", 443)
def ntfy(): socket.getaddrinfo("ntfy.sh", 443)
def fotmob(): socket.getaddrinfo("www.fotmob.com", 443)
def restart(): subprocess.run(["launchctl", "kickstart", "-k", "x"])
def runner(): subprocess.run(["python", "scripts/run_auto_bet.py"])
(copy / "ok.txt").write_text("fine")
for f in (live_write, live_append, live_new, live_delete, live_replace, live_low_level,
          live_mkdir, code_dir, copy_portfolio, copy_log, odds_api, ntfy, fotmob,
          restart, runner):
    blocked(f)
assert (live / "portfolio.json").read_text() and (copy / "ok.txt").read_text() == "fine"
print("ALL BLOCKED")
"""
    r = _run(code, copy)
    assert "ALL BLOCKED" in r.stdout, r.stdout + r.stderr
    assert _state(live) == before


def test_off_by_default_and_data_dir_is_ignored(live):
    env = {k: v for k, v in os.environ.items() if k != "FPRED_PREVIEW"}
    env["FPRED_DATA_DIR"] = str(live)
    r = subprocess.run([sys.executable, "-c", "import preview, portfolio as pf;"
                        "print(preview.ACTIVE, preview.DATA_DIR, pf.PORTFOLIO_FILE)"],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.stdout.split() == ["False", "data", "data/portfolio.json"]


def test_the_odds_key_is_blanked_in_archived_portfolios_too(live, tmp_path):
    old = live / "seasons" / "2025-26"
    old.mkdir(parents=True)
    (old / "portfolio.json").write_text((live / "portfolio.json").read_text())
    copy = mk.make(live, tmp_path / "copy")
    assert (copy / "seasons" / "2025-26" / "portfolio.json").is_file()
    assert not [f for f in copy.rglob("*") if f.is_file() and "SECRET" in f.read_text()]
    assert copy.stat().st_mode & 0o077 == 0
    assert "SECRET" in (old / "portfolio.json").read_text()      # the source is untouched
