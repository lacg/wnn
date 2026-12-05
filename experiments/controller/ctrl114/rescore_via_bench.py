"""CTRL-114 re-score through wnn.control_bench (04/12/2026).

The first waiter ran a frozen snapshot of the OLD scripts; after the WNN-7 merge its allin.py called the live
scripts/ctrl_gap_student_trace.py, which now imports wnn.control_bench (absent from the snapshot) -> rc=1 on row 1,
nothing scored. This replaces it with the package scorer (WNN-7 Gate 1b: old vs new scorer, all 16 columns identical
on this ABI-84 wheel). Same contract: new caches in a SEPARATE data dir (ALLIN_DATA), the standard caches are never
written, every existing column must reproduce the standard cache (rescore_gate), first mismatch = '!!' + stop.

Order: waits until no C109Q scorer is alive (Luiz 04/12: C109Q scores first), then each row inside the shared
scoring slot (one heavy scorer at a time). 'C114R' lines go to runs.log.
Run: nohup python experiments/controller/ctrl114/rescore_via_bench.py <data dir> &
"""
import os
import subprocess
import sys
import time

from wnn.control_bench.experiment import host_guard as H
from wnn.control_bench.paths import BenchPaths

ROWS = ("l2bnmp_mocap_trl2_s1 l2bnmp_mocap_trl2_s2 l2bnmp_mocap_trl2_s3 l2bnmp_mocap_trl2_s4 l2bnmp_mocap_trl2_s5 "
	"l2bnmp_mocap_s1 l2bnmp_mocap_s2 l2bnmp_mocap_s3 l2bnmp_mocap_s4 l2bnmp_mocap_s5 mpcofA pid lqi "
	"mlptrc5_s1 mlptrc5_s2 mlptrc5_s3 mlptrc5_s4 mlptrc5_s5 mlptrc_s1 mpcofB").split()
C109Q_SCORERS = ("score-run trl2r:", "score-run trpl2:")


def log(P, msg):
	line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} C114R {msg}"
	with open(P.runs_log, "a") as f:
		f.write(line + "\n")
	print(line, flush=True)


def c109q_busy() -> bool:
	ps = subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout
	return any(p in ps for p in C109Q_SCORERS)


def run(P, mod, args, env):
	p = subprocess.run([P.python, "-m", mod, *args], cwd="/tmp", env=env, capture_output=True, text=True)
	return p.returncode, (p.stdout + p.stderr).strip()


def score_row(P, k, data, env):
	t0 = time.time()
	with H.scoring_slot(P.scoring_lock):
		rc, out = run(P, "wnn.control_bench.scoring.allin", ["score", k, "--horizon", "10", "--pos-sensor", "mocap"], env)
	if rc:
		log(P, f"!! {k} score rc={rc}: {' '.join(out.splitlines()[-3:])[:600]}")
		sys.exit(2)
	row = ([l for l in out.splitlines() if l.startswith("[allin]")] or ["?"])[-1]
	grc, gate = run(P, "wnn.control_bench.scoring.rescore_gate", [k, data], env)
	if grc:
		log(P, gate[-600:])
		log(P, f"!! STOPPED at {k}: identity gate failed; nothing after it was scored")
		sys.exit(2)
	log(P, f"{k} {time.time() - t0:.0f}s | {row} | {gate.splitlines()[-1] if gate else ''}")


def main():
	data = os.path.abspath(sys.argv[1])
	rows = tuple(sys.argv[2:]) or ROWS   # optional explicit rows (e.g. arms adopted after the first pass)
	P = BenchPaths.from_env()
	env = {**os.environ, "ALLIN_DATA": data, "ALLIN_POS_SENSOR": "mocap", "WNN_CONTROLLER_GPU_EVAL": "0",
	       "PYTHONPATH": str(P.src)}
	os.makedirs(data, exist_ok=True)
	log(P, f"ARMED (control_bench) pid={os.getpid()} data={data} rows={len(rows)}; waits for the C109Q scorers")
	while c109q_busy():
		time.sleep(120)
	for k in rows:
		env["RAYON_NUM_THREADS"] = "3" if k.startswith(("mpcof", "pid", "lqi")) else "1"
		score_row(P, k, data, env)
	log(P, f"DONE {len(rows)} rows -> {data} (table: scripts/ctrl_seed_table.py overlays it via CTRL114_LIT_DATA)")


if __name__ == "__main__":
	main()
