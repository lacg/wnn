#!/bin/bash
# CTRL-211 (docs/ctrl170_prereg.md section 45): CTRL-196's R3-B (128 start positions, both hints) with one iteration in four flown from starts tilted up to 60 deg in roll and in pitch. Lane a = s1 then s3, b = s2.
# Each 15 000 it memory gets its TEST read (hold and figure-8) as soon as it is saved, then its attitude columns, while the training may go on. No VAL read.
# Then CTRL-202's two starts (5 deg; 60 deg and spinning): 1000 flights each for the memory and its parent of the same seed, the first 20 being CTRL-202's own; lane b also flies the classical
# rivals. They fly in a cargo test on the copy of the controller sources in STARTS, built beforehand (no wheel); one core. MPCOF's flights are in STARTS/mpcof.
# Starts when every PID in the arguments has ended.
#   scripts/detach_launch.py /dev/null REPO -- scripts/ctrl211_tilted.sh a PID...      Stop both lanes before their next run: touch logs/controller/ctrl211/stop
# The driver is started as experiment.__main__ for the reason given in scripts/ctrl184_mass.sh. One log tag, so one driver lock, per lane; slots = 2 keeps
# at most two trainings on the machine. ctrl170_test_attitude.sh's own loop does not look at this story, so the columns are asked for here, file by file.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
A=${1:-}; case $A in a) SEEDS="1 3" ;; b) SEEDS="2" ;; *) echo "lane a or b" >&2; exit 2 ;; esac
shift; SITE=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site118_path PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
REG=ctrl211r3bu L=$PWD/logs/controller/ctrl211; D=$L/data/tilted T=$L/data/test; mkdir -p "$D" "$T"
STARTS=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/ctrl211 STORED=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/ctrl202b/starts/starts.yaml
export PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap
exec >> "$L/driver_$A.out" 2>&1
say() { echo "[ctrl211] lane $A: $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
count() { ls "$@" 2> /dev/null | wc -l | tr -d ' '; }
starts() {   # NAME CONTROLLERS: their flights from the two starts, into data/starts/NAME, checked against CTRL-202's
	local o=$L/data/starts/$1
	[ -e "$o/starts.yaml" ] && { say "starts $1 exist, not repeated"; return 1; }
	mkdir -p "$o"
	env -u WNN_CTRL_SITE "$PY" mcu/ctrl202/record_ticks.py --work "$STARTS" --keep-workspace --out "$o" --starts "$o" --start-episodes 1000 --start-records 0 --episodes 0 --units 99990101 --cells hold --controllers "$2" > "$o/fly.log" 2>&1 \
		&& ! grep -q DIFFERENT "$o/fly.log" && "$PY" mcu/ctrl202/starts_table.py "$o/starts.yaml" --same-as "$STORED" > "$o/table.txt" 2>&1 \
		&& "$PY" mcu/ctrl202/starts_table.py "$o/starts.yaml" --first 20 >> "$o/table.txt" && say "starts $1 done" || { say "STARTS $1 FAILED, see $o"; return 1; }
}
say "armed, seeds $SEEDS, after $*"
for p in "$@"; do while kill -0 "$p" 2> /dev/null; do sleep 20; done; done
[ -e "$L/stop" ] && { say "stop file, nothing flown"; exit 0; }
nice -n 15 "$PY" -u -m wnn.control_bench.experiment.__main__ "experiments/controller/ctrl211_tilted_$A.toml" & DRV=$!
n=0 want=0
for s in $SEEDS; do
	m=$D/ctrl170r3b_s${s}__it15000.npz want=$((want + 1))
	until [ -e "$m" ] || ! kill -0 $DRV 2> /dev/null; do sleep 20; done
	[ -e "$m" ] || { say "s$s has no 15 000 it memory, stopping the reads"; break; }
	sleep 20   # the file is written in place
	for w in hold 3.5 5.5 15; do echo "one ctrl211 $REG r3b $s 15k $w $D"; done | xargs -P 2 -L 1 scripts/ctrl170_test_reads.sh
	have=$(count "$T/${REG}_s${s}_15k__"*.yaml)
	[ "$have" -eq 4 ] && n=$((n + 1)) && say "s$s read on TEST" || say "s$s TEST READ INCOMPLETE, $have of 4"
	[ "$have" -gt 0 ] && printf 'one %s\n' "$T/${REG}_s${s}_15k__"*.yaml | xargs -P 2 -L 1 scripts/ctrl170_test_attitude.sh
	cols=$(count "$T"/{level,path}_attitude/"${REG}_s${s}_15k__"*.yaml)
	[ "$cols" -eq "$have" ] && say "s$s attitude columns done" || say "s$s ATTITUDE COLUMNS INCOMPLETE, $cols of $have"
	[ "$have" -eq 4 ] && starts "s$s" "r3b:196:$s,r3b:211:$s"
done
wait $DRV
[ "$A" = b ] && [ ! -e "$L/stop" ] && starts rivals pidabp,fpid,fgeo
say "done, $n of $want read"
