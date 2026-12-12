"""Copy data/ for preview mode. Reads the source, never writes to it.

    python scripts/make_preview_data.py SOURCE_DATA_DIR DEST_DIR

Uses APFS clones where possible, so the copy is quick and takes almost no space.
Left out: the ntfy topic, the run lock, old backups and the ESPN line-up cache.
The odds API key is blanked in the copied portfolios.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKER = ".fpred_preview_copy"
SKIP_NAMES = {"notify.json", "notify_sent.json", "autobet.lock", "espn_lineups",
              "autobet.stdout.log", "autobet.stderr.log"}


def _copy(src: Path, dest: Path) -> None:
    if subprocess.run(["cp", "-cRp", str(src), str(dest)], capture_output=True).returncode:
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, dest)


def make(source: Path, dest: Path) -> Path:
    source, dest = source.resolve(), dest.resolve()
    if not (source / "portfolio.json").is_file():
        raise SystemExit(f"{source} has no portfolio.json: not an F Pred data folder")
    if (dest in (source, ROOT / "data") or source in dest.parents or dest in source.parents):
        raise SystemExit("the preview copy must be outside the live data folder")
    if dest.exists():
        if not (dest / MARKER).is_file():
            raise SystemExit(f"{dest} exists and is not a preview copy: not touching it")
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    dest.chmod(0o700)
    (dest / MARKER).write_text(json.dumps(
        {"source": str(source), "created": datetime.now().isoformat(timespec="seconds")}))
    for item in sorted(source.iterdir()):
        if item.name not in SKIP_NAMES and ".backup." not in item.name:
            _copy(item, dest / item.name)
    for path in dest.rglob("*portfolio*.json"):          # archived seasons carry the key too
        port = json.loads(path.read_text())
        if isinstance(port, dict) and (port.get("settings") or {}).get("odds_api_key"):
            port["settings"]["odds_api_key"] = ""
            path.write_text(json.dumps(port, indent=2))
    return dest


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(make(Path(sys.argv[1]), Path(sys.argv[2])))
