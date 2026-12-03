#!/bin/bash
# CTRL-107 lever 2 ABI-83 install waiter (--track-T-dist; prereg docs/ctrl107_t35_track_input_range_prereg.md,
# "Amendment TRL2"). Pattern: ctrl101/install_abi78_after_c102.sh + ctrl103/install_abi82.sh.
# TRL2 amendment (Luiz 03/12 ~14:20 EST): installs in the GAP between 'N5Q DONE' and C107Q's first run. C107Q
# (ctrl107/queue_trl.sh) waits while this waiter is alive (/tmp/c107i.pid), then reads its outcome: 'C107I: DONE'
# -> ABI 83 (15 runs); 'C107I: !! REFUSED' -> fallback (a), TRL / TRPL on ABI 82, TRL2 skipped.
#
#   DRY RUN NEEDS EXACTLY:  C107I_DRY=1 logs/controller/ctrl107/install_abi83_after_c107.sh
#   (DRY checks the static preconditions and prints the plan; it writes NOTHING to runs.log, installs nothing,
#   touches no tree. Any other value ARMS the waiter.)
#
# Live, in order (every step a 'C107I:' line in ctrl48/runs.log; any failure after the install reinstalls the
# ABI-82 wheel in BOTH venvs and logs '!! REFUSED'):
#   1. wait: the N5Q driver (/tmp/queue_n5.pid) gone AND its last arm ended 'N5Q DONE' (ABORT / STOPPED -> REFUSED:
#      Luiz's call), no other controller queue driver alive (/tmp/queue_*.pid; queue_trl excepted: C107Q waits on
#      THIS waiter, it cannot fly before the outcome), no phased_ga (`pgrep -f "MacOS/Python -u -m
#      wnn.control.phased_g[a]"`), no scorer holding /tmp/c101q_score.lock. Nothing is touched before 'N5Q DONE'
#      (N5Q's last run, TRP s5, checks src/wnn/control per run);
#   2. merge the main tree's branch into $BR (worktree $WT); REFUSED if it conflicts or if the merge brings ANY change
#      under src/wnn/ram/strategies/accelerator relative to the commit the wheel was built from ($BUILT: the
#      prebuilt wheel would be stale) or the merged facade is not EXPECTED_ABI 83;
#   3. gate leg OLD on ABI 82 (the main tree's src, scripts/ctrl_determinism_gate.sh, TR s1 base);
#   4. install the pinned ABI-83 wheel ($W83, sha256 checked) into BOTH venvs the ABI-82 install used
#      (ctrl103/install_abi82.sh: the SN850X venv + <repo>/wnn); both must report ABI 83;
#   5. gate legs NEW1 + NEW2 on ABI 83 ($WT/src) + compare NEW1 NEW2 OLD (flag-off identity);
#   6. python: tests/controller_ctrl107_track_T_dist.py (base = main src on the unpacked ABI-82 wheel, new = $WT/src
#      on the installed 83) + tests/controller_ctrl101_tracking.py;
#   7. merge $BR into the main tree (--no-ff; refuses on a dirty src/ or tests/, or a conflict), check facade == wheel
#      == 83, push. A failure here REVERTS the merge commit (git revert -m 1) and reinstalls 82, so a REFUSED waiter
#      always leaves the main tree at facade 82 + wheel 82 (what fallback (a) flies on). Launches NOTHING.
# Order vs the amendment's "merge -> install -> gate": the main tree is merged LAST (after every gate) so that a refusal
# never has to undo a merge under a waiting queue; the gates run on the merged branch worktree ($WT = main + lever 2).
set -u
R=/Users/lacg/wnn
WT=/Users/lacg/wnn-ctrl107-l2
BR=ctrl107-lever2
BUILT=a922310d4bd510ca59d155ae2c340a07a5bd0e27                       # the $BR commit the ABI-83 wheel was built from (maturin build, 03/12)
RUNS=$R/logs/controller/ctrl48/runs.log
VENV=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv
PY1=$VENV/bin/python; PY2=$R/wnn/bin/python
W82=/Volumes/20260401-WDBlack-SN850X-2TB/ctrl103col34_wheel/ram_controller-2026.212.37-cp311-abi3-macosx_11_0_arm64.whl
W83=/Volumes/20260401-WDBlack-SN850X-2TB/ctrl107lever2_wheel/ram_controller-2026.212.37-cp311-abi3-macosx_11_0_arm64.whl
W83_SHA=6bb8bef24e9dcad06ebc71455a916b1bf6728ddf3b55e12230e31a464f54326a
G=$R/logs/controller/ctrl107/gate_abi83
TRS1=$R/logs/controller/ctrl48/C-S2-d_wposx2_a78_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_tr_full_s1.out
GATE=$R/scripts/ctrl_determinism_gate.sh
U82=/tmp/c107i_w82
IDLE_RE="MacOS/Python -u -m wnn.control.phased_g[a]"
DRY=${C107I_DRY:-0}
say() { [ "$DRY" = 1 ] || echo "$(date -u +%FT%TZ) C107I: $*" >> "$RUNS"; echo "[c107i] $(TZ=America/New_York date '+%d/%m %H:%M %Z') $*"; }
refuse() { say "!! REFUSED: $*"; exit 1; }
abi_of() { (cd /tmp && "$1" -c "import ram_controller as c; print(c.ABI_VERSION)" 2>/dev/null); }
inst() { "$PY1" -m pip install -q --force-reinstall --no-deps "$1" && "$PY2" -m pip install -q --force-reinstall --no-deps "$1"; }
rollback()
{
	git -C "$WT" merge --abort >/dev/null 2>&1
	inst "$W82" >/dev/null 2>&1
	refuse "$1 — ABI-82 wheel reinstalled (now $(abi_of "$PY1") / $(abi_of "$PY2")); main tree at facade 82 (never merged, or the merge reverted)"
}
n5q_live() { [ -f /tmp/queue_n5.pid ] && kill -0 "$(cat /tmp/queue_n5.pid)" 2>/dev/null; }
n5q_done() { awk '/ N5Q armed \(pid /{d=0} / N5Q DONE /{d=1} / N5Q (ABORT|STOPPED)/{d=0} END{exit !d}' "$RUNS"; }
other_queue() { for p in /tmp/queue_*.pid; do [ "$p" = /tmp/queue_trl.pid ] && continue; [ -f "$p" ] && kill -0 "$(cat "$p")" 2>/dev/null && { echo "$p"; return 0; }; done; return 1; }
box_busy() { pgrep -f "$IDLE_RE" >/dev/null || [ -d /tmp/c101q_score.lock ] || other_queue >/dev/null; }

static_checks()
{
	[ -f "$W82" ] || refuse "ABI-82 rollback wheel $W82 missing"
	[ -f "$W83" ] || refuse "ABI-83 wheel $W83 missing"
	[ "$(shasum -a 256 "$W83" | cut -d' ' -f1)" = "$W83_SHA" ] || refuse "ABI-83 wheel sha256 is not the pinned $W83_SHA"
	[ -f "$TRS1" ] || refuse "gate base $TRS1 missing"
	[ -x "$GATE" ] || refuse "gate script $GATE missing"
	[ -x "$PY1" ] && [ -x "$PY2" ] || refuse "a venv python is missing ($PY1 / $PY2)"
	git -C "$WT" rev-parse --verify -q "$BUILT^{commit}" >/dev/null || refuse "built commit $BUILT unknown"
	git -C "$WT" merge-base --is-ancestor "$BUILT" "$BR" || refuse "$BR no longer contains the built commit $BUILT"
	rm -rf "$U82" && mkdir -p "$U82" && (cd "$U82" && unzip -q "$W82") || refuse "cannot unpack $W82"
	[ "$(PYTHONPATH=$U82 abi_of "$PY1")" = 82 ] || refuse "the rollback wheel is not ABI 82"
	local u83=/tmp/c107i_w83; rm -rf $u83 && mkdir -p $u83 && (cd $u83 && unzip -q "$W83") || refuse "cannot unpack $W83"
	[ "$(PYTHONPATH=$u83 abi_of "$PY1")" = 83 ] || refuse "the ABI-83 wheel does not report ABI 83"
	rm -rf $u83
}

wait_for_n5q()
{
	say "armed (pid $$): waits for 'N5Q DONE' + an idle box, then ABI 83 ($BR @ ${BUILT:0:8}) gate + install in the gap before C107Q's first run; launches nothing"
	local warned=0
	while n5q_live; do sleep 60; done
	local i; for i in 1 2 3 4 5 6 7 8 9 10; do n5q_done && break; sleep 30; done   # the driver removes its pid file just before logging DONE
	n5q_done || refuse "N5Q ended without 'N5Q DONE' (ABORT / STOPPED) — not installing; Luiz's call"
	say "N5Q DONE seen"
	while box_busy; do
		[ $warned = 1 ] || { say "WAIT idle: phased_ga / scorer lock / queue driver $(other_queue) busy"; warned=1; }
		sleep 120
	done
	sleep 90
	box_busy && refuse "the box went busy again during the settle (a new run or queue) — not installing under it"
	[ -f "$R/.git/MERGE_HEAD" ] && refuse "the main tree is mid-merge"
	[ "$(abi_of "$PY1") $(abi_of "$PY2")" = "82 82" ] || refuse "installed wheels are '$(abi_of "$PY1") $(abi_of "$PY2")', expected '82 82'"
}

merge_into_branch()
{
	MAINBR=$(git -C "$R" rev-parse --abbrev-ref HEAD)
	git -C "$R" diff --quiet HEAD -- src tests || refuse "the main tree has uncommitted edits under src/ or tests/"
	git -C "$WT" merge --no-edit "$MAINBR" >/dev/null 2>&1 || { git -C "$WT" merge --abort >/dev/null 2>&1; refuse "merging $MAINBR into $BR conflicts"; }
	git -C "$WT" diff --quiet "$BUILT" HEAD -- src/wnn/ram/strategies/accelerator \
		|| refuse "the merge changed the Rust sources since the wheel was built ($BUILT) — rebuild the ABI-83 wheel first"
	[ "$(sed -n 's/^EXPECTED_ABI = //p' "$WT/src/wnn/control/_accel.py")" = 83 ] || refuse "merged facade is not EXPECTED_ABI 83"
	say "merged $MAINBR into $BR: $(git -C "$WT" log --oneline -1 | cut -c1-90)"
}

gate_and_install()
{
	mkdir -p "$G"; rm -rf "$G/old" "$G/new1" "$G/new2"
	"$GATE" fly "$G/old" "$R/src" "$TRS1" > "$G.old.log" 2>&1 || refuse "gate leg OLD (ABI 82) failed (see $G.old.log); nothing installed"
	say "gate leg OLD done (ABI 82, $R/src)"
	inst "$W83" > "$G.install.log" 2>&1 || rollback "pip install of the ABI-83 wheel failed"
	[ "$(abi_of "$PY1") $(abi_of "$PY2")" = "83 83" ] || rollback "wheels report '$(abi_of "$PY1") $(abi_of "$PY2")' after the install"
	say "ABI 83 installed in both venvs"
	"$GATE" fly "$G/new1" "$WT/src" "$TRS1" > "$G.new1.log" 2>&1 || rollback "gate leg NEW1 failed (see $G.new1.log)"
	"$GATE" fly "$G/new2" "$WT/src" "$TRS1" > "$G.new2.log" 2>&1 || rollback "gate leg NEW2 failed (see $G.new2.log)"
	GATE_SRC=$WT/src "$GATE" compare "$G/new1" "$G/new2" "$G/old" > "$G.compare.log" 2>&1 \
		|| rollback "determinism gate FAIL (flag-off ABI 83 x2 vs ABI 82, see $G.compare.log)"
	say "determinism gate PASS (flag-off ABI 83 x2 vs ABI 82, TR s1 base; $G.compare.log)"
}

python_suites()
{
	: > "$G.pytest.log"
	( cd "$WT" && C107L2_BASE_PYTHONPATH=$U82:$R/src C107L2_NEW_PYTHONPATH=$WT/src PYTHONPATH=$WT/src "$PY1" tests/controller_ctrl107_track_T_dist.py ) >> "$G.pytest.log" 2>&1 \
		|| rollback "tests/controller_ctrl107_track_T_dist.py failed on ABI 83 (see $G.pytest.log)"
	( cd "$WT" && PYTHONPATH=$WT/src "$PY1" tests/controller_ctrl101_tracking.py ) >> "$G.pytest.log" 2>&1 \
		|| rollback "tests/controller_ctrl101_tracking.py failed on ABI 83 (see $G.pytest.log)"
	say "python: $(grep -cE 'tests passed' "$G.pytest.log")/2 suites passed (ctrl107 T-dist flag-off cross-tree+wheel, ctrl101 tracking)"
}

merge_main()
{
	box_busy && rollback "the box went busy during the gate — not merging under a run"
	git -C "$R" diff --quiet HEAD -- src tests || rollback "the main tree got uncommitted src/ or tests/ edits during the gate"
	git -C "$R" merge --no-ff --no-edit -m "CTRL-107 TRL2: merge $BR (controller ABI 83, --track-T-dist) after N5Q DONE, gate PASS (C107I)" "$BR" >/dev/null 2>&1 \
		|| { git -C "$R" merge --abort >/dev/null 2>&1; rollback "merging $BR into $MAINBR failed"; }
	say "merged $BR into $MAINBR: $(git -C "$R" log --oneline -1 | cut -c1-90)"
	if ! (cd /tmp && PYTHONPATH=$R/src "$PY1" -c "import ram_controller as c, wnn.control._accel as a; assert c.ABI_VERSION == 83 == a.EXPECTED_ABI"); then
		git -C "$R" revert -m 1 --no-edit HEAD >/dev/null 2>&1 || refuse "main facade / wheel not both 83 after the merge AND the revert failed — fix by hand (main merged, wheel 83)"
		rollback "main tree facade / wheel not both ABI 83 after the merge — merge reverted"
	fi
	git -C "$R" push -q origin "$MAINBR" "$BR" >/dev/null 2>&1 && say "pushed $MAINBR and $BR" || say "WARNING: push failed (merge is local)"
	say "DONE — controller ABI 83 live (--track-T-dist, default = ABI 82 bit-identical); nothing launched"
}

dry()
{
	echo "DRY static: wheels / sha / ABIs / base / gate / venvs / built commit OK"
	echo "DRY wheels: rollback $W82 = ABI 82; install $W83 = ABI 83 (sha256 ${W83_SHA:0:16}..)"
	echo "DRY installed now: '$(abi_of "$PY1") $(abi_of "$PY2")' (live needs '82 82' at install time)"
	MAINBR=$(git -C "$R" rev-parse --abbrev-ref HEAD)
	if git -C "$R" merge-tree --write-tree "$MAINBR" "$BR" >/dev/null 2>&1; then
		echo "DRY merge: $BR <-> $MAINBR merges clean today"
	else
		echo "DRY merge: $BR <-> $MAINBR CONFLICTS today (a live run would REFUSE at step 2)"
	fi
	local mt; mt=$(git -C "$R" merge-tree --write-tree "$MAINBR" "$BR" 2>/dev/null | head -1)
	[ -n "$mt" ] && { git -C "$R" diff --quiet "$BUILT" "$mt" -- src/wnn/ram/strategies/accelerator \
		&& echo "DRY rust: the merged tree's accelerator sources == the built commit (the prebuilt wheel is current)" \
		|| echo "DRY rust: the merged tree's accelerator sources DIFFER from $BUILT (a live run would REFUSE: rebuild)"; }
	n5q_live && echo "DRY N5Q: driver pid $(cat /tmp/queue_n5.pid) alive -> would WAIT for it, then require 'N5Q DONE'" \
		|| { n5q_done && echo "DRY N5Q: DONE seen -> would proceed to the idle gate" || echo "DRY N5Q: ended without DONE -> would REFUSE"; }
	box_busy && echo "DRY idle: busy now (phased_ga '$(pgrep -f "$IDLE_RE" | tr '\n' ' ')', score lock $([ -d /tmp/c101q_score.lock ] && echo held || echo free), queue $(other_queue || echo none))" \
		|| echo "DRY idle: quiet now"
	echo "DRY plan: wait N5Q DONE + idle -> merge $MAINBR into $BR -> gate OLD (82) -> install 83 x2 venvs -> gate NEW1/NEW2 + compare -> python x2 -> merge into $MAINBR + push; rollback to 82 on any failure"
}

static_checks
if [ "$DRY" = 1 ]; then dry; exit 0; fi
[ -f /tmp/c107i.pid ] && kill -0 "$(cat /tmp/c107i.pid)" 2>/dev/null && { echo "another C107I waiter is alive (pid $(cat /tmp/c107i.pid))" >&2; exit 1; }
echo $$ > /tmp/c107i.pid
wait_for_n5q
merge_into_branch
gate_and_install
python_suites
merge_main
