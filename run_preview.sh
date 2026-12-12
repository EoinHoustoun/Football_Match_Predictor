#!/bin/bash
# F_PRED in safe preview mode on http://localhost:8511: a fresh copy of the data,
# no bets, no settling, no notifications, no odds API calls. See preview.py.
#
#   FPRED_LIVE_DIR   folder to copy data from and borrow .venv from (../F_PRED)
#   FPRED_DATA_DIR   where the copy goes ($TMPDIR/fpred_preview_data)
#   FPRED_KEEP_DATA  set to 1 to reuse the existing copy
set -e
cd "$(dirname "$0")"
LIVE="${FPRED_LIVE_DIR:-../F_PRED}"
PY="$LIVE/.venv/bin/python"
export FPRED_PREVIEW=1
export FPRED_DATA_DIR="${FPRED_DATA_DIR:-${TMPDIR:-/tmp}/fpred_preview_data}"
export PYTHONDONTWRITEBYTECODE=1
unset ODDS_API_KEY NTFY_TOPIC

if [ "$FPRED_KEEP_DATA" != "1" ]; then
  env -u FPRED_PREVIEW "$PY" scripts/make_preview_data.py "$LIVE/data" "$FPRED_DATA_DIR"
fi
exec "$PY" -m streamlit run server.py --server.port 8511 --server.address localhost \
  --browser.gatherUsageStats false
