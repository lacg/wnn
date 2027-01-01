#!/bin/bash
# The R3-B arms that wait for their base (docs/ctrl170_prereg.md section 49), on the base, wheel and TEST reader set in experiments/controller/r3b_arms.toml. One story per call, lane a = s1 then s3, b = s2:
#   208 ten more cuts on each sideways position-error input | 216 ten more on each tilt and heading error input | 212 the height-error input's cuts within 0.6 m, then those and 208's
#   223 both 216's and 208's cuts (Luiz, 30/12/2026) | 224 those and ten more on each of the roll and pitch turn-rate inputs | 225 223's cuts and the stricter calm reward (31/12/2026) | 226 223's cuts and calm reward weight 3 (31/12/2026) | 227 223's cuts and a reward for the lean the path needs (31/12/2026) | 231 227 and calm reward weight 2 (01/01/2027) | 232 and 233 227 with its lean reward at weight 1.5 and 2 (01/01/2027)
#   211 one iteration in four from starts tilted up to 60 deg | 209 a reward term for the last centimetres
# Each 15 000 it memory gets its TEST read (hold and figure-8) as soon as it is saved, then its attitude columns, while the training may go on. No VAL read.
# 211 also flies CTRL-202's two starts (5 deg; 60 deg and spinning), 1000 flights each, for the memory and its base of the same seed, and lane b for the classical rivals, in a cargo test
# on the copy of the controller sources in STARTS, built beforehand (no wheel); one core.
# While a setting there is empty, or the specs are not written (python -m wnn.control_bench.experiment.write_arm_specs write STORY...), nothing starts.
# Starts when every PID in the arguments has ended.
#   scripts/detach_launch.py /dev/null REPO -- scripts/r3b_arms.sh STORY a PID...      Stop both lanes of a story before their next run or read: touch logs/controller/ctrlSTORY/stop
#   scripts/r3b_arms.sh STORY read REGISTRY_ARM MEMORY_DIR SEED hold|15|5.5|3.5        one read and its attitude columns (what the lanes call)
# The driver is started as experiment.__main__ for the reason given in scripts/ctrl184_mass.sh. One log tag, so one driver lock, per arm and lane; slots = 2 keeps
# at most two trainings on the machine.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python STORED=/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/ctrl202b/starts/starts.yaml
N=${1:-} A=${2:-}
case $N in 208|209|211|212|216|223|224|225|226|227|231|232|233) ;; *) echo "story 208, 209, 211, 212, 216, 223, 224, 225, 226, 227, 231, 232 or 233" >&2; exit 2 ;; esac
case $A in a) SEEDS="1 3" ;; b) SEEDS="2" ;; read) ;; *) echo "lane a or b, or read REGISTRY_ARM MEMORY_DIR SEED TASK" >&2; exit 2 ;; esac
shift 2; PLAN=${R3B_PLAN:-}   # a lane hands its reads the settings it started with
[ -n "$PLAN" ] || PLAN=$(PYTHONPATH=$PWD/src "$PY" -m wnn.control_bench.experiment.write_arm_specs plan "$N") || exit 2
of() { sed -n "s/^$1 //p" <<< "$PLAN"; }
SITE=$(of site) TRAIN=$(of train) READER=$(of reader) TAG=$(of read_tag) ARMS=$(of arm | tr ' ' :) STARTS=$(of starts_build) FLY=$(of starts_controllers)
[ "$A" = read ] || for a in $ARMS; do [ -e "experiments/controller/${a##*:}_$A.toml" ] || { echo "no spec ${a##*:}_$A.toml: write_arm_specs write $N first" >&2; exit 2; }; done
L=$PWD/logs/controller/ctrl$N; T=$L/data/test; mkdir -p "$T"
export R3B_PLAN=$PLAN PYTHONPATH=$SITE:$PWD/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap
run() { (cd /tmp && RAYON_NUM_THREADS=1 exec nice -n 15 "$PY" -m "$@" 2>&1) | grep --line-buffered -vE '^\[CTBR\]|^\[ctrl170-test'; return "${PIPESTATUS[0]}"; }
if [ "$A" = read ]; then
	REG=${1:?registry arm} D=${2:?memory dir} s=${3:?seed} t=${4:?task}; name=${REG}_s${s}_15k; f=$T/${name}__track_${TAG}+pos-mocap_fig8_T$t.yaml kind=path
	[ "$t" = hold ] && f=$T/${name}__${TAG}+pos-mocap__10s.yaml kind=level
	[ -e "$L/stop" ] && exit 0
	[ -e "$f" ] || run "$READER" --arm r3b --seed "$s" --artifact "$D/ctrl170r3b_s${s}__it15000.npz" --name "$name" --task "$t" --out-dir "$T" \
		|| { echo "FAILED $name $t"; exit 1; }
	[ -e "$T/${kind}_attitude/$(basename "$f")" ] || run "wnn.control_bench.scoring.${kind}_attitude" "$f" || { echo "NO ATTITUDE COLUMNS $name $t"; exit 1; }
	exit 0
fi
exec >> "$L/driver_${ARMS##*:}_$A.out" 2>&1
say() { echo "[ctrl$N ${ARMS##*:}] lane $A: $* $(date '+%d/%m/%Y %H:%M:%S %Z')"; }
count() { ls "$@" 2> /dev/null | wc -l | tr -d ' '; }
starts() {   # NAME CONTROLLERS: their flights from the two starts, into data/starts_${ARMS##*:}/NAME, checked against CTRL-202's
	local o=$L/data/starts_${ARMS##*:}/$1
	[ -e "$L/stop" ] && return 0
	[ -e "$o/starts.yaml" ] && { say "starts $1 exist, not repeated"; return 1; }
	mkdir -p "$o"
	env -u WNN_CTRL_SITE "$PY" mcu/ctrl202/record_ticks.py --work "$STARTS" --keep-workspace --out "$o" --starts "$o" --start-episodes 1000 --start-records 0 --episodes 0 --units 99990101 --cells hold --controllers "$2" > "$o/fly.log" 2>&1 \
		&& ! grep -q DIFFERENT "$o/fly.log" && "$PY" mcu/ctrl202/starts_table.py "$o/starts.yaml" --same-as "$STORED" > "$o/table.txt" 2>&1 \
		&& "$PY" mcu/ctrl202/starts_table.py "$o/starts.yaml" --first 20 >> "$o/table.txt" && say "starts $1 done" || { say "STARTS $1 FAILED, see $o"; return 1; }
}
fly() {   # SPEC REGISTRY_ARM: this lane's seeds of one arm, trained and read
	local REG=$2 D=$L/data/$2 DRV n=0 want=0 s m have cols; mkdir -p "$D"
	[ -e "$L/stop" ] && { say "stop file, $1 not flown"; return; }
	PYTHONPATH=$TRAIN:$PWD/src WNN_CTRL_SITE=$TRAIN nice -n 15 "$PY" -u -m wnn.control_bench.experiment.__main__ "experiments/controller/${REG}_$A.toml" & DRV=$!
	for s in $SEEDS; do
		m=$D/ctrl170r3b_s${s}__it15000.npz want=$((want + 1))
		until [ -e "$m" ] || ! kill -0 $DRV 2> /dev/null; do sleep 20; done
		[ -e "$m" ] || { say "$1 s$s has no 15 000 it memory, stopping the reads"; break; }
		sleep 20   # the file is written in place
		printf "$N read $REG $D $s %s\n" hold 3.5 5.5 15 | xargs -P 2 -L 1 scripts/r3b_arms.sh
		have=$(count "$T/${REG}_s${s}_15k__"*.yaml) cols=$(count "$T"/{level,path}_attitude/"${REG}_s${s}_15k__"*.yaml)
		[ "$have" -eq 4 ] && n=$((n + 1)) && say "$1 s$s read on TEST" || say "$1 s$s TEST READ INCOMPLETE, $have of 4"
		[ "$cols" -eq 4 ] && say "$1 s$s attitude columns done" || say "$1 s$s ATTITUDE COLUMNS INCOMPLETE, $cols of 4"
		[ -n "$STARTS" ] && [ "$have" -eq 4 ] && starts "s$s" "${FLY//\{seed\}/$s}"
	done
	wait $DRV
	say "$1 done, $n of $want read"
}
say "armed, seeds $SEEDS, after $*"
for p in "$@"; do while kill -0 "$p" 2> /dev/null; do sleep 20; done; done
for a in $ARMS; do fly "${a%%:*}" "${a##*:}"; done
[ -n "$STARTS" ] && [ "$A" = b ] && starts rivals pidabp,fpid,fgeo
say "done"
