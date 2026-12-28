#!/bin/bash
# CTRL-170 (docs/ctrl170_prereg.md section 38): the TEST reads of the R3 contenders, hold and figure-8, each memory once, R3-B first. Three at once (a read
# uses one core). A read that exists is skipped, a failed one is listed in `failed` and not repeated. CTRL-190 s7 to s9 follow as their trainings end.
#   (nohup scripts/ctrl170_test_reads.sh PID... > /dev/null 2>&1 < /dev/null &)   PID... = the launchers that still train CTRL-190
#   scripts/ctrl170_test_reads.sh one STORY REGISTRY_ARM ARM SEED 15k|final hold|15|5.5|3.5 [ARTIFACT_DIR]     one read (CTRL-196's launcher uses it)
# Stop before the next read: touch logs/controller/ctrl170/test_reads/stop
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO" || exit 2
W=/Volumes/20260401-WDBlack-SN850X-2TB SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_path
C=/Users/lacg/wnn/logs/controller; L=$C/ctrl170/test_reads; mkdir -p "$L"
export PYTHONPATH=$SITE:$REPO/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap RAYON_NUM_THREADS=1
one() {
	local story=$1 reg=$2 arm=$3 s=$4 mem=$5 what=$6 dir=${7:-$C/$1/data} name=$2_s$4_$5 out=$C/$1/data/test npz cell
	npz=$dir/ctrl170${arm}_s$s; [ "$mem" = 15k ] && npz=${npz}__it15000
	cell=__track_all+pos-mocap_fig8_T$what.yaml; [ "$what" = hold ] && cell=__all+pos-mocap__10s.yaml
	[ -e "$L/stop" ] || [ -e "$out/$name$cell" ] && return 0
	local o=(--arm "$arm" --seed "$s" --artifact "$npz.npz" --name "$name" --out-dir "$out") m=test_read
	[ "$what" = hold ] || { m=track_test_read; o+=(--T "$what"); }
	(cd /tmp && nice -n 15 "$W/wnn/venv/bin/python" -m wnn.control_bench.teacher_free.$m "${o[@]}" 2>&1) | grep -E '^TEST|Error|exists|test_read:'
	[ -e "$out/$name$cell" ] || { echo "$*" >> "$L/failed"; echo "FAILED $*"; return 1; }
}
[ "${1:-}" = one ] && { shift; one "$@"; exit; }
exec >> "$L/reads.out" 2>&1
say() { echo "[test-reads] $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
four() { local w; for w in hold 3.5 5.5 15; do echo "one $1 $2 $3 $4 $5 $w"; done; }
story() { local s; for s in $4; do four "$1" "$2" "$3" "$s" 15k; done; }
fly() { xargs -P 3 -L 1 "$REPO/scripts/ctrl170_test_reads.sh"; }
say "started, CTRL-190's launchers: $*"
{
	story ctrl187 ctrl187r3bp r3b "1 2 3 4 5 6 7 8 9"; story ctrl191 ctrl191r3ba r3b "1 2 3"; four ctrl191 ctrl191r3ba r3b 3 final
	story ctrl190 ctrl190r3bt r3b "1 2 3 4 5 6"; story ctrl194 ctrl194r3bh r3b "1 2 3"
	story ctrl187 ctrl187r3qp r3q "1 2 3 4 5 6 7 8 9"; story ctrl191 ctrl191r3qa r3q "1 2 3"
	story ctrl190 ctrl190r3qt r3q "1 2 3 4 5 6"; story ctrl194 ctrl194r3qh r3q "1 2 3"
} | fly
say "the finished memories are read"
for s in 7 8 9; do
	for a in b q; do
		until [ -e "$C/ctrl190/ctrl190r3${a}t_s$s.done" ] || [ -e "$L/stop" ]; do
			alive=0; for p in "$@"; do kill -0 "$p" 2> /dev/null && alive=1; done
			[ $alive = 1 ] || break
			sleep 30
		done
		if [ -e "$C/ctrl190/ctrl190r3${a}t_s$s.done" ]; then four ctrl190 "ctrl190r3${a}t" "r3$a" "$s" 15k | fly; else say "ctrl190r3${a}t s$s: not trained, not read"; fi
	done
done
touch "$L/reads_done"; say "done, failed: $(cat "$L/failed" 2> /dev/null | wc -l)"
