#!/usr/bin/env bash
# CTRL-101 ABI-78 install waiter (Luiz 01/12 ~15:30 EST: "install overnight with the fail-safe script").
# After the CTRL-102 ladder's 'C102Q DONE' line and a quiet box:
#   merge the main branch into ctrl101-tracking (worktree) -> cargo test ram_controller (full, incl. parity)
#   -> keep a copy of the ABI-76 wheel -> determinism gate leg on 76 -> maturin develop (controller only, 78)
#   -> gate legs x2 on 78 + compare (flag-off identity) -> python tracking + layout suites
#   -> merge ctrl101-tracking into the main tree + push.
# Every step is a "C101I:" line in ctrl48/runs.log; any failure restores the ABI-76 wheel and REFUSES ('!!' for
# the tick). Launches NOTHING after the install (TR arms wait for the CTRL-101 prereg freeze).
set -u
R=/Users/lacg/wnn
WT=/Users/lacg/wnn/.claude/worktrees/agent-ab0f32d589607769b
BR=ctrl101-tracking
RUNS=$R/logs/controller/ctrl48/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
SITE=$VENV/lib/python3.13/site-packages
KEEP76=/Users/lacg/wnn-abi76-wheel-keep
G=$R/logs/controller/detgate
BASE_OUT=$R/logs/controller/ctrl48/C-S2-d_wposx2_a76_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_h2_full_s1.out
END_RE='^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}Z C102Q DONE queue'
say() { echo "$(date -u +%FT%TZ) C101I: $*" >> "$RUNS"; echo "[c101i] $(TZ=America/New_York date '+%d/%m %H:%M %Z') $*"; }
fail() { say "!! REFUSED: $*"; exit 1; }
abi() { "$VENV/bin/python" -c "import ram_controller as c; print(c.ABI_VERSION)" 2>/dev/null; }
restore76() {
	if [ -d "$KEEP76/ram_controller" ]; then
		rm -rf "$SITE/ram_controller" "$SITE"/ram_controller-*.dist-info
		cp -a "$KEEP76"/ram_controller "$KEEP76"/ram_controller-*.dist-info "$SITE"/
		say "restored the ABI-76 wheel (now ABI $(abi))"
	fi
}

wait_for_ladder() {
	say "armed (pid $$): waits for 'C102Q DONE', then ABI 78 (ctrl101-tracking) install + gate; launches nothing"
	until grep -qE "$END_RE" "$RUNS"; do
		grep -qE "C102Q ABORT" "$RUNS" && fail "the CTRL-102 ladder ABORTED — not installing on a broken ladder"
		sleep 60
	done
	say "CTRL-102 DONE line seen"
	sleep 90
	[ -f "$R/.git/MERGE_HEAD" ] && fail "the main tree is mid-merge — not touching it"
	pgrep -f "wnn.control.phased_g[a]" >/dev/null && fail "a phased_ga is running"
	pgrep -f "ctrl102/queue_horizo[n]" >/dev/null && fail "the CTRL-102 driver is still alive"
	[ "$(abi)" = 76 ] || fail "installed wheel is ABI $(abi), expected 76"
	[ -f "$BASE_OUT" ] || fail "gate base $BASE_OUT missing"
}

test_branch() {
	MAINBR=$(git -C "$R" rev-parse --abbrev-ref HEAD)
	git -C "$WT" merge --no-edit "$MAINBR" >/dev/null 2>&1 || { git -C "$WT" merge --abort >/dev/null 2>&1; fail "merging $MAINBR into $BR conflicts"; }
	say "merged $MAINBR into $BR: $(git -C "$WT" log --oneline -1 | cut -c1-90)"
	( cd "$WT/src/wnn/ram/strategies/accelerator" && PYO3_PYTHON=$VENV/bin/python nice -n 5 cargo test -p ram_controller --lib --no-default-features ) > "$G/c101_cargo_test.log" 2>&1 \
		|| fail "cargo test -p ram_controller failed on $BR (see $G/c101_cargo_test.log)"
	say "cargo test ram_controller: $(grep 'test result' "$G/c101_cargo_test.log" | tail -1)"
}

gate_and_install() {
	rm -rf "$KEEP76" && mkdir -p "$KEEP76" && cp -a "$SITE"/ram_controller "$SITE"/ram_controller-*.dist-info "$KEEP76"/ || fail "cannot keep a copy of the ABI-76 wheel"
	GATE="$WT/scripts/ctrl_determinism_gate.sh"
	rm -rf "$G/c101_abi76" "$G/c101_abi78a" "$G/c101_abi78b"
	bash "$GATE" fly "$G/c101_abi76" "$R/src" "$BASE_OUT" >> "$G/c101_gate.log" 2>&1 || fail "gate leg ABI 76 failed (see $G/c101_gate.log)"
	say "gate leg ABI 76 done"
	( cd "$R" && unset CONDA_PREFIX && source wnn/bin/activate && cd "$WT/src/wnn/ram/strategies/accelerator" && maturin develop --release -m controller/Cargo.toml ) >> "$G/c101_gate.log" 2>&1 \
		|| { restore76; fail "maturin develop (ABI 78) failed"; }
	[ "$(abi)" = 78 ] || { restore76; fail "ABI 78 did not install (got $(abi))"; }
	say "ABI 78 installed"
	for r in c101_abi78a c101_abi78b; do
		bash "$GATE" fly "$G/$r" "$WT/src" "$BASE_OUT" >> "$G/c101_gate.log" 2>&1 || { restore76; fail "gate leg $r failed"; }
	done
	GATE_SRC=$WT/src bash "$GATE" compare "$G/c101_abi78a" "$G/c101_abi78b" "$G/c101_abi76" >> "$G/c101_gate.log" 2>&1 \
		|| { restore76; fail "determinism gate FAIL (flag-off 78 x2 vs 76) — ABI 76 restored, nothing merged (see $G/c101_gate.log)"; }
	say "determinism gate PASS (flag-off ABI 78 x2 vs ABI 76, l2bnmp mocap h2 base)"
}

python_suites() {
	: > "$G/c101_pytest.log"
	for t in tests/controller_feature_layout.py tests/controller_ctrl101_tracking.py; do
		( cd "$WT" && PYTHONPATH=$WT/src $VENV/bin/python "$t" ) >> "$G/c101_pytest.log" 2>&1 \
			|| { restore76; fail "python $t failed on ABI 78 — ABI 76 restored (see $G/c101_pytest.log)"; }
	done
	say "python: $(grep -cE 'tests passed' "$G/c101_pytest.log")/2 suites passed (layout + ctrl101 tracking)"
}

merge_main() {
	git -C "$R" merge --ff-only "$BR" >/dev/null 2>&1 || git -C "$R" merge --no-edit "$BR" >/dev/null 2>&1 \
		|| { git -C "$R" merge --abort >/dev/null 2>&1; restore76; fail "merging $BR into $MAINBR failed — ABI 76 restored"; }
	say "merged $BR into $MAINBR: $(git -C "$R" log --oneline -1 | cut -c1-90)"
	PYTHONPATH=$R/src $VENV/bin/python -c "import ram_controller as c, wnn.control._accel as a; assert c.ABI_VERSION == 78 == a.EXPECTED_ABI" \
		|| fail "main tree facade / wheel are not both ABI 78 after the merge"
	git -C "$R" push -q origin "$MAINBR" "$BR" >/dev/null 2>&1 && say "pushed $MAINBR and $BR" || say "WARNING: push failed (merge is local)"
	say "DONE — controller ABI 78 live; nothing launched (TR arms wait for the CTRL-101 prereg freeze)"
}

wait_for_ladder
test_branch
gate_and_install
python_suites
merge_main
