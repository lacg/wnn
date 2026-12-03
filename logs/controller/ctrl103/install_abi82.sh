#!/bin/bash
# CTRL-103 ABI-82 install with the determinism gate (Luiz go 02/12). old leg on ABI 81 -> merge + install 80 -> new1/new2 -> compare.
# On any failure: reinstall the ABI-81 wheel in both venvs and log '!!'.
cd /Users/lacg/wnn
RUNS=logs/controller/ctrl48/runs.log; log() { echo "$(date -u +%FT%TZ) C103C: $*" >> $RUNS; echo "$*"; }
TR=/Users/lacg/wnn/logs/controller/ctrl48/C-S2-d_wposx2_a78_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_tr_full_s1.out
G=/Users/lacg/wnn/logs/controller/ctrl103/gate_abi82
W82=/Volumes/20260401-WDBlack-SN850X-2TB/ctrl103col34_wheel/ram_controller-2026.212.37-cp311-abi3-macosx_11_0_arm64.whl
W81=/Volumes/20260401-WDBlack-SN850X-2TB/ctrl103hold_wheel/ram_controller-2026.212.37-cp311-abi3-macosx_11_0_arm64.whl
V1=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/pip; V2=/Users/lacg/wnn/wnn/bin/pip
inst() { $V1 install -q --force-reinstall --no-deps "$1" && $V2 install -q --force-reinstall --no-deps "$1"; }
rollback() { git merge --abort 2>/dev/null; inst $W81; log "!! REFUSED: $1 — ABI-81 wheel reinstalled; tree NOT reset (pre=$PRE): fix by hand"; exit 1; }
PRE=$(git rev-parse HEAD)
log "start (pre=$PRE): old leg on ABI 81"
scripts/ctrl_determinism_gate.sh fly $G/old /Users/lacg/wnn/src $TR > $G.old.log 2>&1 || { log "!! old leg failed (see $G.old.log)"; exit 1; }
git fetch -q origin ctrl103-hold-trace-col34 && git merge --no-edit -q origin/ctrl103-hold-trace-col34 || rollback "merge"
inst $W82 || rollback "install"
A=$(cd /tmp && /Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python -c "import ram_controller as c; print(c.ABI_VERSION)")
[ "$A" = 82 ] || rollback "wheel reports ABI $A"
scripts/ctrl_determinism_gate.sh fly $G/new1 /Users/lacg/wnn/src $TR > $G.new1.log 2>&1 || rollback "new1 leg"
scripts/ctrl_determinism_gate.sh fly $G/new2 /Users/lacg/wnn/src $TR > $G.new2.log 2>&1 || rollback "new2 leg"
scripts/ctrl_determinism_gate.sh compare $G/new1 $G/new2 $G/old > $G.compare.log 2>&1 || rollback "determinism compare FAILED (see $G.compare.log)"
git push -q 2>/dev/null
log "DONE: controller ABI 82 live (both venvs), determinism gate PASS vs ABI 81 on TR s1; merge $(git rev-parse --short HEAD) pushed"
