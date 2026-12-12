"""Safe preview mode: the real app on a copy of the data, unable to act.

FPRED_PREVIEW=1 turns it on and FPRED_DATA_DIR must name a copy made by
scripts/make_preview_data.py (`run_preview.sh` does both). Without the flag this
module changes nothing: DATA_DIR is "data" and FPRED_DATA_DIR is ignored.

Two layers. Each function that saves, bets, settles, notifies or spends odds API
quota checks `preview.ACTIVE`. Behind them, a Python audit hook refuses writes to
the live folder, writes to any portfolio or activity file (the copy's too),
every host except ESPN's fixture feed, and launchctl beyond `launchctl list`.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MARKER = ".fpred_preview_copy"
ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "", "site.api.espn.com"}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_STATE_FILES = ("portfolio", "activity.log", "notify", "odds_api_usage",
                "live_odds_cache", "prediction_log", "gameweek_history")


class PreviewBlocked(PermissionError):
    """Something tried to act while the app was in preview mode."""


ACTIVE = os.environ.get("FPRED_PREVIEW", "").strip() == "1"


def _preview_dir() -> tuple[Path, Path]:
    """(the data copy, the live data it was copied from), or refuse to start."""
    raw = os.environ.get("FPRED_DATA_DIR", "").strip()
    marker = Path(raw) / MARKER if raw else None
    if marker is None or not marker.is_file():
        raise RuntimeError("FPRED_PREVIEW=1 needs FPRED_DATA_DIR to be a copy made by "
                           "scripts/make_preview_data.py. Refusing to start on live data.")
    copy = Path(raw).resolve()
    source = Path(json.loads(marker.read_text())["source"]).resolve()
    if copy in (source, (ROOT / "data").resolve()):
        raise RuntimeError("FPRED_DATA_DIR is the live data folder. Refusing to start.")
    return copy, source


def _inside(path: str, root: str) -> bool:
    return path == root or path.startswith(root + os.sep)


def _install_guard(copy: Path, source: Path) -> None:
    """Add the audit hook once per process (hooks cannot be removed)."""
    if getattr(sys, "_fpred_preview_guard", False):
        return
    sys._fpred_preview_guard = True
    allowed = str(copy)
    protected = {str(source), str(source.parent), str((ROOT / "data").resolve())}

    def check_write(path) -> None:
        if not isinstance(path, (str, bytes, os.PathLike)):
            return                                  # an already-open descriptor
        p = os.path.realpath(os.fsdecode(path))
        if _inside(p, allowed):
            if os.path.basename(p).startswith(_STATE_FILES):
                raise PreviewBlocked(f"preview: write to {p} blocked")
        elif any(_inside(p, r) for r in protected):
            raise PreviewBlocked(f"preview: write to {p} blocked")

    def hook(event: str, args: tuple) -> None:
        if event == "open":
            path, mode, flags = args
            if (isinstance(mode, str) and set(mode) & set("wax+")) or (flags or 0) & _WRITE_FLAGS:
                check_write(path)
        elif event in ("os.remove", "os.truncate", "os.rmdir", "os.mkdir"):
            check_write(args[0])
        elif event == "os.rename":
            check_write(args[0])
            check_write(args[1])
        elif event == "socket.getaddrinfo":
            host = args[0].decode() if isinstance(args[0], bytes) else (args[0] or "")
            if host not in ALLOWED_HOSTS:
                raise PreviewBlocked(f"preview: network call to {host} blocked")
        elif event == "subprocess.Popen":
            argv = args[1]
            words = argv.split() if isinstance(argv, str) else [str(a) for a in argv]
            line = " ".join(words)
            if "run_auto_bet" in line or ("launchctl" in line and words[1:] != ["list"]):
                raise PreviewBlocked(f"preview: command blocked: {line}")

    sys.addaudithook(hook)


if ACTIVE:
    DATA_DIR, _SOURCE = _preview_dir()
    _install_guard(DATA_DIR, _SOURCE)
else:
    DATA_DIR = Path("data")

CHIP_HTML = (
    '<div role="status" style="position:fixed;top:8px;left:50%;transform:translateX(-50%);'
    'z-index:1000000;padding:0.3rem 0.95rem;border-radius:999px;background:#ffd600;'
    'color:#0a0e1a;font-size:0.82rem;font-weight:800;letter-spacing:0.5px;'
    'white-space:nowrap;pointer-events:none">PREVIEW, read-only</div>')
