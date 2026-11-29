#!/bin/bash
# After a controller END (Luiz 28/11/2026): score ONE new WNN winner on THE experiment "all-in" at 120 s
# (cell `all`, 35 TEST units x 100 eps, ctrl83/allin.py -> ctrl93/long_score.py), add pos over the non-failed episodes
# (ctrl83/allin_pos.py) and print THE standard table.
# REPORT-ONLY, nice 15, CPU, one core (~7 min per winner at 120 s). Does not touch any running driver.
#   allin_after_end.sh <run tag | controller id>     e.g. l2bnmi_s2  or  C-S2-d_..._gt_l2bnmi_full_s2
#   ALLIN_H=60 allin_after_end.sh <id>               a variant horizon ("all-in + 60 s" in the table)
#   ALLIN_TABLE_ARGS='--legacy-l2b' ...              extra args for the table
# A cached winner is not re-scored. Exit 2 = a scorer gate failed (nothing cached; the table still prints).
PY=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python
D=/Users/lacg/wnn/logs/controller/ctrl83
H=${ALLIN_H:-120}
[ -n "$1" ] || { echo "usage: $0 <run tag | controller id>" >&2; exit 1; }
K=$(cd $D && $PY allin.py tag "$1") || exit 1
W=/Users/lacg/wnn/logs/controller/ctrl48/$(cd $D && $PY -c "import cells as C; print(C.wnn_tag('$K'))")_winner.yaml.gz
[ -f "$W" ] || { echo "no winner yet for $K ($W)" >&2; exit 1; }
(cd $D && RAYON_NUM_THREADS=1 nice -n 15 $PY allin.py score "$K" --horizon $H)
rc=$?
# pos over the NON-FAILED episodes (allin_pos.py: prefix differencing on the failed episodes only, ~15 s per unit with fails)
if [ $rc -eq 0 ] && ! grep -q '"pos_ok"' $D/data/${K}__all__${H}s.json; then
	(cd $D && PYTHONPATH=/Users/lacg/wnn/src RAYON_NUM_THREADS=1 nice -n 15 $PY allin_pos.py "$K" --horizon $H | grep '^\[allin-pos\]'; exit ${PIPESTATUS[0]})
	rc=$?
fi
python3 /Users/lacg/wnn/scripts/ctrl_seed_table.py --experiment all-in --horizon $H $ALLIN_TABLE_ARGS
exit $rc
