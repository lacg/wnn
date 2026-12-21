#!/bin/bash
# CTRL-172 EXPLORATORY pilot (s1-s5) on the FLOWN commit (prereg FROZEN v3 §2, §7): gates first, then the matrix.
# Preconditions (checked below, never assumed): the checkout is main and contains the ctrl172 merge; a heavy-runner
# slot is free (no phased_ga / CTRL-170 teacher-free run alive besides at most ONE other heavy runner); the Crazyflow
# venv carries THIS checkout's ram_controller wheel (ABI 113). Detach with PPID=1:
#   (nohup scripts/ctrl172_pilot.sh > <out>/pilot.log 2>&1 < /dev/null &)   # subshell: the script reparents to PPID 1
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
V=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv-crazyflow/bin/python
SPEC=$REPO/experiments/controller/ctrl172_crossflow.yaml
export PYTHONPATH=$REPO/src WNN_CTRL_PYTHON=$V RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-8}
cd "$REPO"
[ "$(git rev-parse --abbrev-ref HEAD)" = main ] || { echo "ctrl172 pilot: run from main (WNN-18)"; exit 2; }
# the branch is deleted after the merge (WNN-5), so check the merged content, not the branch ancestry
[ -f src/wnn/ram/strategies/accelerator/controller/flight_stack_batch.rs ] && grep -q "^EXPECTED_ABI = 113$" src/wnn/control/_accel.py || { echo "ctrl172 pilot: main lacks the ctrl172 merge (ABI 113)"; exit 2; }
# only what the pilot flies must be clean (the main checkout carries unrelated local edits, e.g. experiments/h743_keys.yaml)
[ -z "$(git status --porcelain --untracked-files=no -- src experiments/controller scripts/ctrl172_pilot.sh)" ] || { echo "ctrl172 pilot: dirty flown tree"; exit 2; }
$V -c "import ram_controller as c, sys; sys.exit(0 if c.ABI_VERSION == 113 else 2)" || { echo "ctrl172 pilot: venv wheel != ABI 113"; exit 2; }
heavy=$( (pgrep -f '[p]hased_ga|[t]eacher_free\.val_gate|[f]low_runner' || true) | wc -l | tr -d ' ')   # pgrep exits 1 on no match: under pipefail that killed the script silently
[ "$heavy" -le 1 ] || { echo "ctrl172 pilot: $heavy heavy runners alive (max 2 incl. this one)"; exit 3; }
echo "[ctrl172 pilot] flown commit $(git log -1 --format=%H -- src experiments/controller scripts/ctrl172_pilot.sh) (HEAD $(git rev-parse --short HEAD)) $(date '+%d/%m/%Y %H:%M %Z')"
# G-H1a cells in a pool of 10 processes (Luiz 21/12 ~15:05: the serial gates would have run to ~02:30; IDS is held idle,
# so 10 of the 16 cores leaves headroom). The verdict per cell does not depend on the pool size.
nice -n 10 $V -m wnn.control_bench.crossflow.gh1 "$SPEC" --jobs 10
# amendment A1 gate on THIS commit before PID / LQI fly arm B: the PID arm-B call == the motor-level PID row bit for bit,
# the LQI rate setpoint + rival_law, the pure-rate vs as-shipped loop (the LQI rate identity itself: cargo ctrl172_lqi_rate_tests)
nice -n 10 $V -m pytest -q -p no:cacheprovider tests/test_ctrl172_arm_b_pid_lqi.py
nice -n 10 $V -m wnn.control_bench.crossflow.score "$SPEC" --determinism X1 l2bnmp_mocap_trpl2h5otb10twtmmg_s1 fig8_T3.5 99990101
nice -n 10 $V -m wnn.control_bench.crossflow.score "$SPEC"
nice -n 10 $V -m wnn.control_bench.crossflow.score "$SPEC" --unseal
echo "[ctrl172 pilot] done $(date '+%d/%m/%Y %H:%M %Z')"
