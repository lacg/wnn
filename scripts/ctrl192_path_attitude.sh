#!/bin/bash
# CTRL-192: fill the figure-8 attitude columns (tilt vs path, heading; perfect = 0) of the standard tables by repeating the stored reads
# (scoring/path_attitude.py; it refuses a flight whose position numbers moved). Lane val = R3's VAL reads and their classical rows; lane test =
# the rows of the standard TEST table, cheap ones first, the 16k DWC and the undisturbed cell last. When a lane is complete it looks again every
# 10 min, so new reads (CTRL-188, CTRL-190, the DWC seeds) get their columns too. Stop: touch logs/controller/ctrl192/stop
#   (nohup scripts/ctrl192_path_attitude.sh val|test > /dev/null 2>&1 < /dev/null &)
set -uo pipefail
LANE=$1; REPO=$(cd "$(dirname "$0")/.." && pwd); W=/Volumes/20260401-WDBlack-SN850X-2TB; SITE=$W/wnn7/site118_path
L=/Users/lacg/wnn/logs/controller; OUT=$L/ctrl192; mkdir -p "$OUT"; exec >> "$OUT/$LANE.out" 2>&1
export PYTHONPATH=$SITE:$REPO/src WNN_CTRL_SITE=$SITE WNN_CONTROLLER_GPU_EVAL=0 ALLIN_POS_SENSOR=mocap RAYON_NUM_THREADS=2
shopt -s nullglob; cd "$REPO" || exit 2
T=$L/ctrl176/track; P=+pos-mocap-087307d6
reads() {
	if [ "$LANE" = val ]; then
		printf '%s\n' "$L"/r3_val/classical/*__track_all*_fig8_T*.yaml "$L"/ctrl187/data/val/*r3bp*_15k__track_all*.yaml "$L"/ctrl1{88,90,91,94}/data/val/*__track_all*.yaml \
			"$L"/ctrl187/data/val/*__track_all*.yaml "$L"/ctrl1{84,85,86,89}/data/val/*__track_all*.yaml "$L"/ctrl170/data/track_mix_15k/*__track_all*.yaml
	else
		printf '%s\n' "$T"/*__track_all$P+ai-pi_fig8_T*.yaml "$L"/ctrl170/data/test/ctrl170r3[qb]l_s*__track_all*.yaml "$T"/l2bnmp*__track_all${P}_fig8_T*.yaml \
			"$T"/ps167*__track_all${P}_fig8_T*.yaml "$T"/mlpdwcb[12]_s*__track_all${P}_fig8_T*.yaml "$T"/mlpdwcp*__track_all${P}_fig8_T*.yaml \
			"$T"/mlpps*__track_all${P}_fig8_T*.yaml "$T"/mlptr*__track_all${P}_fig8_T*.yaml "$T"/mlpdwcb1x_s*__track_all${P}_fig8_T*.yaml "$T"/*__track_nom${P}*_fig8_T*.yaml
	fi
}
echo "[ctrl192] $LANE armed $(date '+%d/%m/%Y %H:%M:%S %Z')"
while [ ! -e "$OUT/stop" ]; do
	new=0
	while IFS= read -r f; do
		[ -e "$OUT/stop" ] && break
		[ -e "$(dirname "$f")/path_attitude/$(basename "$f")" ] && continue
		grep -qxF "$f" "$OUT/refused_$LANE" 2> /dev/null && continue
		new=1
		(cd /tmp && nice -n 15 "$W/wnn/venv/bin/python" -m wnn.control_bench.scoring.path_attitude "$f" 2>&1) | grep -E '^\[path-attitude\]|^path_attitude|Error'
		[ -e "$(dirname "$f")/path_attitude/$(basename "$f")" ] || { echo "$f" >> "$OUT/refused_$LANE"; echo "[ctrl192] REFUSED $f"; }
	done < <(reads | awk '!seen[$0]++')
	[ $new = 0 ] && sleep 600
done
echo "[ctrl192] $LANE stopped $(date '+%d/%m/%Y %H:%M:%S %Z')"
