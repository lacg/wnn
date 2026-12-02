#!/bin/bash
# CTRL-101: re-score mpcofB (rows A/B/B88) so B88 carries MEDxy (probe now prints it). Gate: every other field
# must reproduce the old cache exactly, else the old cache is restored and a '!!' line is logged.
cd /Users/lacg/wnn/logs/controller/ctrl101
V=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python; SLOCK=/tmp/c101q_score.lock; BK=data/b88_premed_backup
RUNS=/Users/lacg/wnn/logs/controller/ctrl48/runs.log; log() { echo "$(date -u +%FT%TZ) $*" >> $RUNS; }
export ALLIN_POS_SENSOR=mocap PYTHONPATH=/Users/lacg/wnn/src RAYON_NUM_THREADS=3
until mkdir $SLOCK 2>/dev/null; do sleep 30; done
trap 'rmdir $SLOCK 2>/dev/null' EXIT
mkdir -p $BK
for c in all nom; do
	mv data/mpcofB__track_${c}+pos-mocap-*_fig8_T*.json $BK/ 2>/dev/null
	nice -n 15 $V track.py score mpcofB --T 15,5.5,3.5 --cell $c > /dev/null 2>&1
done
v=$($V - <<'PY'
import json,glob,os
bad=[]
for old in glob.glob("data/b88_premed_backup/*.json"):
	new="data/"+os.path.basename(old)
	if not os.path.exists(new): bad.append(f"missing {new}"); continue
	o,n=json.load(open(old)),json.load(open(new))
	for k in ("rmse3","rmse_xy","rmse_xy_pooled","max3","fails","success_pct"):
		if o.get(k)!=n.get(k): bad.append(f"{os.path.basename(old)} {k} {o.get(k)} != {n.get(k)}")
	for r in o["rows"]:
		for k in ("rmse3","fails"):
			if o["rows"][r][k]!=n["rows"][r][k]: bad.append(f"{os.path.basename(old)} row {r} {k}")
print("OK" if not bad else "BAD "+"; ".join(bad[:4]))
PY
)
if [ "$v" = OK ]; then log "C101Q B88 MEDxy re-score OK (identical RMSE/max/fails; MEDxy added)"
else cp $BK/*.json data/; log "C101Q B88 MEDxy re-score !! $v — old caches restored"; fi
