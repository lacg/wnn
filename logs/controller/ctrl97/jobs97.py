"""CTRL-97 scoring work queue (REPORT-ONLY, CPU, nice 15). N lanes share ONE ordered job list; a lane claims the next
READY job atomically (O_EXCL claim file holding its pid; a dead pid's claim is reclaimed), runs score97.py, and moves on.

  jobs97.py lane <name>      run until every job is done or has failed 3 times
  jobs97.py list             print the job list with its state

Order: (1) all-in 10 s + nom for the CAPPED heads, (2) the same for the DR heads (READY once mlp_dr.py has written
the selected payload), (3) the latency curve (allat0..allat12) for l2bnmi s1-s3, mpcofB, PID and the 27 MLP heads
(raw / cap / dr). The WNN DR arm's reads (all-in + curve) are run by its driver after each END (queue_iz.sh), not here.
Lane log: ctrl97/lanes.log; each all-in result also goes to ctrl48/runs.log as 'N97 ...'.
"""
import os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common97 import *

PY = "/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python"
D83 = os.path.join(LOGS, "ctrl83", "data")
CLAIM = os.path.join(DATA, "claims")
LOG = os.path.join(HERE, "lanes.log")
RUNS = os.path.join(LOGS, "ctrl48", "runs.log")
MAX_TRIES = 3
SEEDS = (1, 2, 3)
ARMS = ("b", "c", "a")   # costliest first
MLP_RAW = [f"mlp{a}_s{s}" for a in ARMS for s in SEEDS]
MLP_CAP = [f"mlp{a}cap_s{s}" for a in ARMS for s in SEEDS]
MLP_DR = [f"mlp{a}dr_s{s}" for a in ARMS for s in SEEDS]
CURVE_K = [f"l2bnmi_s{s}" for s in SEEDS] + ["mpcofB", "pid"] + MLP_CAP + MLP_RAW + MLP_DR


def jobs():
	J = [("allin", k) for k in MLP_CAP] + [("nom", k) for k in MLP_CAP]
	J += [("allin", k) for k in MLP_DR] + [("nom", k) for k in MLP_DR]
	J += [("curve", k, ms) for ms in (12, 10, 8, 6, 4, 2, 0) for k in CURVE_K]
	return J


def jid(j):
	return "__".join(str(x) for x in j)


def done(j):
	if j[0] == "allin":
		return os.path.exists(os.path.join(D83, f"{j[1]}__all__10s.json"))
	if j[0] == "nom":
		return os.path.exists(os.path.join(D83, f"{j[1]}__nom.npz"))
	return os.path.exists(os.path.join(CURVE, f"{j[1]}__{lat_cell(j[2])}__10s.json"))


def ready(j):
	return not M.is_mlp(j[1]) or os.path.exists(M.payload_path(j[1]))


def tries(j):
	p = os.path.join(CLAIM, jid(j) + ".fail")
	return len(open(p).read().splitlines()) if os.path.exists(p) else 0


def alive(pid):
	try:
		os.kill(pid, 0)
		return True
	except (OSError, ValueError):
		return False


def claim(j):
	p = os.path.join(CLAIM, jid(j) + ".claim")
	for _ in range(2):
		try:
			fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
			os.write(fd, str(os.getpid()).encode()); os.close(fd)
			return p
		except FileExistsError:
			try:
				pid = int(open(p).read().strip() or 0)
			except (OSError, ValueError):
				pid = 0
			if alive(pid):
				return None
			try:
				os.remove(p)
			except FileNotFoundError:
				pass
	return None


def log(msg):
	with open(LOG, "a") as f:
		f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + msg + "\n")


def run(j, lane):
	env = {**os.environ, "PYTHONPATH": "/Users/lacg/wnn/src", "RAYON_NUM_THREADS": "3" if j[1] == "mpcofB" else "1",
	       "WNN_CONTROLLER_GPU_EVAL": "0"}
	t0 = time.time()
	p = subprocess.run(["nice", "-n", "15", PY, os.path.join(HERE, "score97.py"), *[str(x) for x in j]], env=env,
	                   capture_output=True, text=True, cwd="/tmp")
	out = [l for l in (p.stdout + p.stderr).splitlines() if l.startswith(("[ctrl97]", "[allin]", "[ctrl83]"))]
	line = out[-1] if out else ""
	if p.returncode == 0 and done(j):
		log(f"{lane} OK {jid(j)} {time.time() - t0:.0f}s {line}")
		if j[0] == "allin":
			with open(RUNS, "a") as f:
				f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + f" N97 MLP {j[1]} all-in 10s (CTRL-97; TEST, report-only): {line}\n")
		return True
	err = (p.stderr.strip().splitlines() or ["?"])[-1][:400]
	with open(os.path.join(CLAIM, jid(j) + ".fail"), "a") as f:
		f.write(f"rc={p.returncode} {err}\n")
	log(f"{lane} FAIL {jid(j)} rc={p.returncode} try {tries(j)}/{MAX_TRIES}: {err}")
	return False


def lane(name):
	os.makedirs(CLAIM, exist_ok=True)
	log(f"{name} START pid {os.getpid()}")
	while True:
		todo = [j for j in jobs() if not done(j) and tries(j) < MAX_TRIES]
		if not todo:
			break
		ran = False
		for j in todo:
			if not ready(j) or done(j):
				continue
			c = claim(j)
			if c is None:
				continue
			try:
				if not done(j):
					run(j, name)
			finally:
				os.remove(c)
			ran = True
			break
		if not ran:
			time.sleep(60)
	log(f"{name} DONE (no job left)")
	subprocess.run([PY, os.path.join(HERE, "curve97.py")], cwd="/tmp", env={**os.environ, "PYTHONPATH": "/Users/lacg/wnn/src"},
	               capture_output=True)


if __name__ == "__main__":
	if sys.argv[1] == "lane":
		lane(sys.argv[2])
	else:
		for j in jobs():
			print(jid(j), "done" if done(j) else ("ready" if ready(j) else "waiting"), tries(j))
