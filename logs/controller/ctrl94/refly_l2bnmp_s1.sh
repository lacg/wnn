#!/bin/bash
# 29/11/2026: re-fly l2bnmp s1 (failed rc=1: privileged-teacher refusal hit the MEMORY recorder; fixed in
# ga_memory._recorder_plant_kwargs) once the Q94 queue is DONE and no controller runs.
cd /Users/lacg/wnn
until grep -qE "^[0-9TZ:-]+ Q94 (DONE|ABORT)" logs/controller/ctrl48/runs.log && ! pgrep -f "MacOS/Python -u -m wnn.control.phased_g[a]" >/dev/null && ! pgrep -f "queue_v7[3]" >/dev/null; do sleep 120; done
echo "$(date -u +%FT%TZ) Q94b re-fly l2bnmp s1 (recorder fix)" >> logs/controller/ctrl48/runs.log
Q94_QUEUE="l2bnmp:1" bash logs/controller/ctrl94/queue_v73.sh
