#!/bin/bash
# CTRL-176: re-score the standard results the CTRL-172 pilot and its G-H1a gate use on controller ABI 117 (exact attitude
# error, one exact hold reference, one 40 deg clamp) into a SEPARATE folder; the old caches are never touched.
#   scripts/ctrl176_rescore.sh <site dir with the ABI-117 wheel> <python> <out dir>   (detach: nohup ... &)
# 10 workers share one queue (a claim = mkdir): 8 on the CPU, 2 on the GPU (WNN_BENCH_DEVICE; both give the same bytes).
# ALLIN_ONLY="id1 id2 .." scores only those WNN / head ids (CTRL-172 amendment A3; ABI 118 reproduces 117 bit for bit).
# The comparator (cargo probe) goes last, one at a time, so its row-A gate finds the MPCOF A results. Resumable.
set -u
SITE=$1 V=$2 OUT=$3
R=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT"/{allin,track,claims,logs}; rm -rf "$OUT"/claims/*
export WNN_CTRL_SITE=$SITE WNN_CTRL_PYTHON=$V PYTHONPATH=$SITE:$R/src PYTHONDONTWRITEBYTECODE=1
export ALLIN_DATA=$OUT/allin TRACK_DATA=$OUT/track ALLIN_POS_SENSOR=mocap
cd "$R" || exit 2
$V -c "import ram_controller as c, sys; sys.exit(0 if c.ABI_VERSION in (117, 118) else 2)" || { echo "wheel is not ABI 117 / 118"; exit 2; }
say() { echo "$(date '+%d/%m/%Y %H:%M:%S') $*" >> "$OUT/rescore.log"; }
JOBS=()
for t in 15 5.5 3.5 hold; do for a in mlptrc5 mlptrsfr l2bnmp_mocap_trpl2h5otb10twtmmg; do for s in 1 2 3 4 5; do JOBS+=("${a}_s$s $t off"); done; done; done
for t in 15 5.5 3.5 hold; do for k in mpcofA pid lqi; do JOBS+=("$k $t off"); done; JOBS+=("mpcofA $t pi"); done
if [ -n "${ALLIN_ONLY:-}" ]; then JOBS=(); for t in 15 5.5 3.5 hold; do for k in $ALLIN_ONLY; do JOBS+=("$k $t off"); done; done; fi
fly() {   # controller, task, altitude integral
	local ai=(); [ "$3" = off ] || ai=(--alt-integral "$3")
	if [ "$2" = hold ]; then "$V" -m wnn.control_bench.scoring.allin score "$1" --horizon 10 ${ai[@]+"${ai[@]}"}
	else "$V" -m wnn.control_bench.scoring.track score "$1" --T "$2" ${ai[@]+"${ai[@]}"}; fi
}
job() {
	local t0=$SECONDS name="$1__$2__$3" rc
	fly "$1" "$2" "$3" > "$OUT/logs/$name.log" 2>&1; rc=$?
	say "$name on ${WNN_BENCH_DEVICE:-cpu} rc=$rc $((SECONDS - t0))s"
	[ $rc -eq 0 ] || touch "$OUT/FAILED"
}
worker() {   # device
	export WNN_BENCH_DEVICE=$1 RAYON_NUM_THREADS=1
	local j k t ai
	for j in "${JOBS[@]}"; do
		read -r k t ai <<< "$j"
		case "$1:$k" in gpu:mpcof*|gpu:pid|gpu:lqi) continue;; esac
		mkdir "$OUT/claims/${k}__${t}__$ai" 2>/dev/null || continue
		job "$k" "$t" "$ai"
	done
}
rm -f "$OUT/FAILED"; say "start $(cat "$R/COMMIT" 2>/dev/null || git -C "$R" rev-parse --short HEAD) jobs ${#JOBS[@]}${ALLIN_ONLY:- + 4 comparator}"
G=${RESCORE_GPU:-2}   # how many of the 10 workers use the GPU (0 = it is busy)
for ((i = 0; i < 10; i++)); do if [ $i -lt "$G" ]; then worker gpu & else worker cpu & fi; done; wait
export RAYON_NUM_THREADS=10
[ -n "${ALLIN_ONLY:-}" ] || { job mpcofBt hold pi; for t in 15 5.5 3.5; do job mpcofB $t pi; done; }
if [ -e "$OUT/FAILED" ]; then say "END with failures"; exit 1; else say "END ok"; fi
