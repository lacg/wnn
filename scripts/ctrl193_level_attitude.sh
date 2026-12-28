#!/bin/bash
# CTRL-193: fill the hold table's attitude columns (stable %, err, tilt, heading from level flight after arrival; perfect = 0) by repeating the
# stored reads (scoring/level_attitude.py; it refuses a flight whose position numbers moved). Lane val = R3's VAL reads and their classical rows;
# lane test = the rows of the standard TEST table, the 16k DWC last. When a lane is complete it looks again every 10 min, so new reads
# (CTRL-188, CTRL-190, the DWC seeds) get their columns too. Stop: touch logs/controller/ctrl193/stop
#   (nohup scripts/ctrl193_level_attitude.sh val|test > /dev/null 2>&1 < /dev/null &)
set -uo pipefail
LANE=$1; REPO=$(cd "$(dirname "$0")/.." && pwd); W=/Volumes/20260401-WDBlack-SN850X-2TB; SITE=$W/wnn7/site118_path
L=/Users/lacg/wnn/logs/controller; OUT=$L/ctrl193; mkdir -p "$OUT"; exec >> "$OUT/$LANE.out" 2>&1
export PYTHONPATH=$SITE:$REPO/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap RAYON_NUM_THREADS=2
shopt -s nullglob; cd "$REPO" || exit 2
T=$L/ctrl176/allin; P=__all+pos-mocap-087307d6__10s.yaml
reads() {
	if [ "$LANE" = val ]; then
		printf '%s\n' "$L"/r3_val/classical/*+ai-pi__all*__10s.yaml "$L"/ctrl187/data/val/*r3bp*__10s__val.yaml "$L"/ctrl1{88,90,91,94}/data/val/*__10s__val.yaml \
			"$L"/ctrl187/data/val/*__10s__val.yaml "$L"/ctrl1{84,85,86,89}/data/val/*__10s__val.yaml "$L"/ctrl170/data/hold_val/*__10s*.yaml
	else
		printf '%s\n' "$T"/*+ai-pi$P "$L"/ctrl170/data/test/ctrl170r3[qb]l_s*__10s.yaml "$T"/l2bnmp*$P "$T"/ps167*$P "$T"/mlpdwcb[12]_s*$P \
			"$T"/mlpdwcp*$P "$T"/mlpps*$P "$T"/mlptr*$P "$T"/mlpdwcb1x_s*$P
	fi
}
done_file() { echo "$(dirname "$1")/level_attitude/$(basename "$1")"; }
echo "[ctrl193] $LANE armed $(date '+%d/%m/%Y %H:%M:%S %Z')"
while [ ! -e "$OUT/stop" ]; do
	new=0
	while IFS= read -r f; do
		[ -e "$OUT/stop" ] && break
		[ -e "$(done_file "$f")" ] && continue
		grep -qxF "$f" "$OUT/refused_$LANE" 2> /dev/null && continue
		new=1
		(cd /tmp && nice -n 15 "$W/wnn/venv/bin/python" -m wnn.control_bench.scoring.level_attitude "$f" 2>&1) | grep -E '^\[level-attitude\]|^level_attitude|Error'
		[ -e "$(done_file "$f")" ] || { echo "$f" >> "$OUT/refused_$LANE"; echo "[ctrl193] REFUSED $f"; }
	done < <(reads | awk '!seen[$0]++')
	[ $new = 0 ] && sleep 600
done
echo "[ctrl193] $LANE stopped $(date '+%d/%m/%Y %H:%M:%S %Z')"
