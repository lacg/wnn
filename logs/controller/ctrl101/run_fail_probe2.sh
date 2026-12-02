#!/bin/bash
# CTRL-101 fail probe v2 (H1 z split + H3 TR-a): TR s1, TR-a s1, MPCOF est-fed; nom/all x T 15, 5.5. Under the C101Q score lock.
cd /Users/lacg/wnn/logs/controller/ctrl101
V=/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python; SLOCK=/tmp/c101q_score.lock
export ALLIN_POS_SENSOR=mocap PYTHONPATH=/Users/lacg/wnn/src RAYON_NUM_THREADS=2
until mkdir $SLOCK 2>/dev/null; do sleep 30; done
trap 'rmdir $SLOCK 2>/dev/null' EXIT
for c in nom all; do for T in 15 5.5; do
	for k in l2bnmp_mocap_tr_s1 l2bnmp_mocap_trna_s1 mpcofA; do nice -n 15 $V fail_probe.py dump $k --T $T --cell $c 2>&1 | grep failprobe; done
done; done
echo "FAILPROBE2 DONE $(date -u +%FT%TZ)"
