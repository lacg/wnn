"""CTRL-97 Amendment 1 follow-up (Luiz 29/11): score the CAPPED (b) heads (2x1148) on the reviewed-pending ABI-74
controller wheel, UNPACKED (never installed), while the running jobs keep the installed ABI-73 wheel.

  jobs97_abi74.py lane <name>   run the capped-(b) jobs (all-in 10 s, nom, the latency curve) until each is done
  jobs97_abi74.py list          print them with their state

Same jobs, same scorers, same caches as jobs97.py (score97.py allin / curve, ctrl83/score_cell.py nom with
score97.nom's exact argv). The ONLY difference is the import path, set from two env vars:
  CTRL97_ABI74_SITE  the unpacked ABI-74 wheel dir (holds ram_controller/)
  CTRL97_ABI74_SRC   the src tree of the ABI-74 commit (wnn/control/_accel.py EXPECTED_ABI = 74)
Every scorer process gets PYTHONPATH = SITE:SRC[:/Users/lacg/wnn/src]; the lane refuses to start unless that path
imports ram_controller ABI 74 from SITE. The jobs97.py .fail files of these jobs (ABI-73 width refusals) are left
untouched, so the ABI-73 lanes keep skipping them; this lane ignores their try count and keeps its own
(claims/abi74__<job>.fail, 3 tries). Each result records ABI_NOTE: the all-in / curve JSON gain "abi_note" (+ abi 74 from
the scorer itself); the nom cache (npz meta abi = 74) gains a sidecar <k>__nom.abi_note.json; lanes.log and runs.log
lines carry it.
"""
import json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobs97 as J
from common97 import M, lat_cell

ABI_NOTE = "scored on reviewed-pending ABI 74 unpacked wheel, flag-off identical to 73"
SITE = os.environ.get("CTRL97_ABI74_SITE", "")
SRC74 = os.environ.get("CTRL97_ABI74_SRC", "")
PYPATH = ":".join((SITE, SRC74))
CAP_B = [f"mlpbcap_s{s}" for s in J.SEEDS]
D83 = os.path.join(J.LOGS, "ctrl83")


def jobs():
	out = [("allin", k) for k in CAP_B] + [("nom", k) for k in CAP_B]
	return out + [("curve", k, ms) for ms in (12, 10, 8, 6, 4, 2, 0) for k in CAP_B]


def fail_path(j):
	return os.path.join(J.CLAIM, "abi74__" + J.jid(j) + ".fail")


def tries(j):
	p = fail_path(j)
	return len(open(p).read().splitlines()) if os.path.exists(p) else 0


def check_env():
	if not (SITE and SRC74 and os.path.isdir(os.path.join(SITE, "ram_controller"))):
		sys.exit("jobs97_abi74: set CTRL97_ABI74_SITE (unpacked wheel dir) and CTRL97_ABI74_SRC (ABI-74 src tree)")
	probe = "import ram_controller as c, wnn.control._accel as a; print(c.ABI_VERSION, a.EXPECTED_ABI, c.__file__)"
	p = subprocess.run([J.PY, "-c", probe], env={**os.environ, "PYTHONPATH": PYPATH}, capture_output=True, text=True, cwd="/tmp")
	got = p.stdout.split()
	if p.returncode != 0 or got[:2] != ["74", "74"] or not got[2].startswith(SITE):
		sys.exit(f"jobs97_abi74: {PYPATH} does not import ABI 74 from {SITE}: {p.stdout.strip()} {p.stderr.strip()[-300:]}")


def result_json(j):
	if j[0] == "allin":
		return os.path.join(J.D83, f"{j[1]}__all__10s.json")
	if j[0] == "curve":
		return os.path.join(J.CURVE, f"{j[1]}__{lat_cell(j[2])}__10s.json")
	return os.path.join(J.D83, f"{j[1]}__nom.abi_note.json")


def stamp(j):
	"""Record ABI_NOTE in the job's result metadata (and refuse a result not produced by ABI 74)."""
	p = result_json(j)
	if j[0] == "nom":
		import numpy as np
		meta = json.loads(str(np.load(os.path.join(J.D83, f"{j[1]}__nom.npz"))["meta"]))
		if int(meta.get("abi", 0)) != 74:
			raise RuntimeError(f"{j[1]} nom cache abi {meta.get('abi')} != 74")
		s = dict(controller=j[1], cache=f"{j[1]}__nom.npz", abi=74, abi_note=ABI_NOTE, site=SITE, src=SRC74)
	else:
		s = json.load(open(p))
		if int(s.get("abi", 0)) != 74:
			raise RuntimeError(f"{p}: abi {s.get('abi')} != 74")
		s.update(abi_note=ABI_NOTE, abi74_site=SITE, abi74_src=SRC74)
	json.dump(s, open(p + ".tmp", "w"), indent=1)
	os.replace(p + ".tmp", p)


def run(j, lane):
	env = {**os.environ, "PYTHONPATH": PYPATH, "CTRL84_SITE": PYPATH, "RAYON_NUM_THREADS": "1", "WNN_CONTROLLER_GPU_EVAL": "0"}
	t0 = time.time()
	if j[0] == "nom":
		# score97.nom's exact call, with the ABI-74 path (score97.env83 pins PYTHONPATH to the installed src).
		out = os.path.join(D83, "data", f"{j[1]}__nom.npz")
		env.update(ALLIN_DATA=os.path.join(D83, "data"))
		cmd = ["nice", "-n", "15", J.PY, os.path.join(D83, "score_cell.py"), j[1], "nom", out]
		p = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=D83)
	else:
		cmd = ["nice", "-n", "15", J.PY, os.path.join(J.HERE, "score97.py"), *[str(x) for x in j]]
		p = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd="/tmp")
	out = [l for l in (p.stdout + p.stderr).splitlines() if l.startswith(("[ctrl97]", "[allin]", "[ctrl83]"))]
	line = out[-1] if out else ""
	if p.returncode == 0 and J.done(j):
		stamp(j)
		J.log(f"{lane} OK {J.jid(j)} {time.time() - t0:.0f}s {line} [{ABI_NOTE}]")
		if j[0] == "allin":
			with open(J.RUNS, "a") as f:
				f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
				        + f" N97 MLP {j[1]} all-in 10s (CTRL-97; TEST, report-only; {ABI_NOTE}): {line}\n")
		return True
	err = (p.stderr.strip().splitlines() or ["?"])[-1][:400]
	with open(fail_path(j), "a") as f:
		f.write(f"rc={p.returncode} {err}\n")
	J.log(f"{lane} FAIL(abi74) {J.jid(j)} rc={p.returncode} try {tries(j)}/{J.MAX_TRIES}: {err}")
	return False


def lane(name):
	check_env()
	os.makedirs(J.CLAIM, exist_ok=True)
	J.log(f"{name} START(abi74) pid {os.getpid()} PYTHONPATH={PYPATH} [{ABI_NOTE}]")
	while True:
		todo = [j for j in jobs() if not J.done(j) and tries(j) < J.MAX_TRIES]
		if not todo:
			break
		ran = False
		for j in todo:
			if not os.path.exists(M.payload_path(j[1])) or J.done(j):
				continue
			c = J.claim(j)
			if c is None:
				continue
			try:
				if not J.done(j):
					run(j, name)
			finally:
				os.remove(c)
			ran = True
			break
		if not ran:
			time.sleep(60)
	J.log(f"{name} DONE(abi74) (no capped-(b) job left)")
	subprocess.run([J.PY, os.path.join(J.HERE, "curve97.py")], cwd="/tmp", env={**os.environ, "PYTHONPATH": PYPATH},
	               capture_output=True)


if __name__ == "__main__":
	if sys.argv[1] == "lane":
		lane(sys.argv[2])
	else:
		for j in jobs():
			print(J.jid(j), "done" if J.done(j) else "ready", tries(j))
