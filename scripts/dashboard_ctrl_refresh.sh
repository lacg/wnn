#!/bin/bash
# CTRL-174: mirror the LIVE controller experiments into the dashboard (called by the hourly tick; no cron, no daemon).
# Imports only the current runs.log tag(s) and the CTRL-172 Crazyflow pilot (C172P, progress only while sealed) through
# POST /api/flows/import; an unchanged experiment changes nothing. Reads the flights' logs and markers, never writes them.
# Best effort: lowest priority, killed after REFRESH_TIMEOUT s (default 60), always exits 0.
#   scripts/dashboard_ctrl_refresh.sh [--dry-run | any other importer option]
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${WNN_CTRL_PYTHON:-/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python}
export PYTHONPATH="$REPO/src" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
nice -n 19 perl -e 'alarm shift; exec @ARGV or exit 127' "${REFRESH_TIMEOUT:-60}" \
	"$PY" -m wnn.control_bench.dashboard.importer --live "$@" 2>&1 | tail -n 20
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || echo "[dashboard refresh] not refreshed (rc=$rc); flights unaffected"
exit 0
