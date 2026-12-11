"""pf.settle_and_save: saves only when something changed, only under the lock."""
import portfolio as pf


def _setup(monkeypatch, settled, clv):
    saved = []
    monkeypatch.setattr(pf, "load_portfolio", lambda: {"bets": [], "settings": {}})
    monkeypatch.setattr(pf, "save_portfolio", lambda p: saved.append(p))
    monkeypatch.setattr(pf, "auto_settle", lambda p, df: settled)
    monkeypatch.setattr(pf, "backfill_clv_for_settled_bets", lambda p, df: clv)
    return saved


def test_no_change_no_write(monkeypatch, tmp_path):
    monkeypatch.setattr(pf, "DATA_DIR", str(tmp_path))
    saved = _setup(monkeypatch, 0, 0)
    p, n = pf.settle_and_save(None, "main")
    assert n == 0 and saved == []


def test_change_writes_under_lock(monkeypatch, tmp_path):
    monkeypatch.setattr(pf, "DATA_DIR", str(tmp_path))
    saved = _setup(monkeypatch, 2, 1)
    p, n = pf.settle_and_save(None, "main")
    assert n == 2 and len(saved) == 1


def test_lock_held_elsewhere_never_writes(monkeypatch, tmp_path):
    monkeypatch.setattr(pf, "DATA_DIR", str(tmp_path))
    saved = _setup(monkeypatch, 3, 0)
    with pf.autobet_lock() as got:
        assert got
        # a second, separate lock attempt in the same process uses a new fd and
        # is refused by flock, like the runner holding it
        p, n = pf.settle_and_save(None, "main")
    assert n == 3 and saved == []
