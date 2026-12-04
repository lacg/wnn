"""CTRL-93 long-flight probe runner (REPORT-ONLY, resumable: a job whose cache exists is skipped).

  run_probe.py            run every stream to completion (streams in parallel, jobs inside a stream serial)
  run_probe.py --list     print the jobs

Horizons per (controller, cell): 10 (first-10 s window), H-10 and H for H in (60, 120) (last-10 s window by
exact differencing — prefix stability gated to 1e-14 deg, data/gate_*), and for the classical rivals H/0.8 = 75,
150 (episodes_hold there = episodes that did not diverge before H). Row B: the cargo probe at 10/50/60/110/120.
Order: the 60 s set first, both cells, then the 120 s set.
Streams: one per WNN seed (the CPU scorer is single-core for one genome) + one rival stream (RAYON 3).
All at nice 15. A failed job (gate) stops its stream.
"""
import os, subprocess, sys, time
from wnn.control_bench.paths import BenchPaths
PY = BenchPaths.from_env().python
DATA = str(BenchPaths.from_env().long_data)
LOG = os.path.join(DATA, "probe.log")
WNN = ("l2bnm_s1", "l2bnm_s2", "l2bnm_s3")
RIVALS = ("mpcofA", "pid", "lqi")
CELLS = ("nom", "all")
SET60, SET120 = (10, 50, 60), (110, 120)
DIV = {60: 75, 120: 150}


def out_path(k, cell, sec):
	return os.path.join(DATA, f"{k}__{cell}__{sec:g}." + ("json" if k == "mpcofB" else "npz"))


def streams():
	S = {k: [] for k in WNN}
	S["rivals"] = []
	for hs, div in ((SET60, (75,)), (SET120, (150,))):
		for cell in CELLS:
			for k in WNN:
				S[k] += [(k, cell, h) for h in hs]
			S["rivals"] += [(k, cell, h) for k in RIVALS for h in hs + div]
			S["rivals"] += [("mpcofB", cell, h) for h in hs]
	return S


def cmd(k, cell, sec):
	if k == "mpcofB":
		return [PY, "-m", "wnn.control_bench.scoring.rowb", "long", cell, str(sec), out_path(k, cell, sec)]
	return [PY, "-m", "wnn.control_bench.scoring.long_score", k, cell, str(sec), out_path(k, cell, sec)]


def log(msg):
	with open(LOG, "a") as f:
		f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + msg + "\n")


def run_stream(name, jobs):
	env = {**os.environ, "PYTHONPATH": str(BenchPaths.from_env().src), "RAYON_NUM_THREADS": "3" if name == "rivals" else "1"}
	for k, cell, sec in jobs:
		if os.path.exists(out_path(k, cell, sec)):
			continue
		t0 = time.time()
		p = subprocess.run(["nice", "-n", "15", *cmd(k, cell, sec)], env=env, capture_output=True, text=True)
		line = [l for l in p.stdout.splitlines() if l.startswith("[ctrl93]")]
		log(f"{name} rc={p.returncode} {time.time() - t0:.0f}s {line[-1] if line else (p.stderr.strip().splitlines() or ['?'])[-1]}")
		if p.returncode != 0:
			log(f"{name} STOPPED on {k} {cell} {sec}: {p.stderr[-500:]}")
			return


def main():
	S = streams()
	if "--list" in sys.argv:
		for n, j in S.items():
			print(n, len(j), j)
		return
	if len(sys.argv) > 2 and sys.argv[1] == "--stream":
		run_stream(sys.argv[2], S[sys.argv[2]])
		return
	os.makedirs(DATA, exist_ok=True)
	log(f"START streams {list(S)}")
	ps = [subprocess.Popen([PY, os.path.abspath(__file__), "--stream", n]) for n in S]
	for p in ps:
		p.wait()
	log("ALL STREAMS DONE")


if __name__ == "__main__":
	main()
