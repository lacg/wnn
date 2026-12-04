"""CTRL-108: the MLP baseline as a classical rival in the CURRENT (mocap tracking) tables. Campaign driver. REPORT-ONLY.

  campaign.py [--seeds 1,2,3] [--pair tr] [--arm c] [--dry-run]

Per seed, in order (seed-major: s1 end to end first, so its rows appear as soon as possible):
  1. TRAIN  ctrl84/mlp_baseline.py --pair tr --arm c --seed N: DAgger (MPCOF teacher; the paired run's packed trainer
            config) under the paired TR sN run's OWN argv / EpisodeConfig (lab-mocap position sensor, the figure-8 tracking
            reference + ev / ar rows, its training conditions verbatim), the same CRN fold seeds (train_seed*100 + k, k < 5,
            accumulated) and feature layout, the CTRL-84 8-config HP grid, selection on the run's 20 VAL units (fewest
            fails, then err, then steady)                                   -> ctrl108/data/mlptrc_sN.npz (+ __val.json)
  2. ALLIN  ctrl83/allin.py score mlptrc_sN --horizon 10 --pos-sensor mocap (the rivals' scorer + gates, ctrl93/long_score.py)
                                                                            -> ctrl83/data/mlptrc_sN__all+pos-mocap-<h>__10s.json
  3. TRACK  ctrl101/track.py score mlptrc_sN --T <T> --cell all, ALLIN_POS_SENSOR=mocap, T = 15, 5.5, 3.5 (one call per T);
            the head flies the paired spec's own tracking law and clamp     -> ctrl101/data/mlptrc_sN__track_all+pos-mocap-<h>_fig8_T<T>.json
Each step skips when its output exists (resumable). One line per step in ctrl48/runs.log, prefixed 'C108 MLP'.

LIGHT by construction (the box carries the IDS worker + one controller phased_ga; this is never a heavy runner): every
child is nice 15, WNN_CONTROLLER_GPU_EVAL=0 (CPU scorer), RAYON_NUM_THREADS=2, OMP/torch threads 2 (the fitter uses
torch 'auto' = MPS, as CTRL-84). Memory: a step starts only with >= START_GB available; while one runs, available
< KILL_GB kills its process group and the campaign stops ('C108 MLP KILLED-MEM'; the controller is the sacrifice).
Scoring steps start only while C107Q's scorer lock (/tmp/c101q_score.lock) is free (waited on, never taken: a killed
campaign can never leave C107Q blocked). Stop before the next step: touch logs/controller/ctrl108/stop.

CTRL-110: --pair trsf flies the SimpleFlight arms (mlp_ids.PAIRS['trsf']) through the same three steps; an arm whose
method is "ppo" (arm r) TRAINs with ctrl110/ppo_sf.py instead of ctrl84/mlp_baseline.py (both write <cid>.npz +
<cid>__val.json in the pair's data dir). CAMPAIGN_TAG (env, default "C108 MLP") prefixes the runs.log lines.
"""
import argparse, json, os, signal, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SHARED = "/Users/lacg/wnn/logs/controller"
PY = "/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python"
RUNS = os.path.join(SHARED, "ctrl48", "runs.log")
STOP = os.path.join(HERE, "stop")
SCORE_LOCK = "/tmp/c101q_score.lock"
START_GB, KILL_GB = 20.0, 12.0
POLL_S = 30
PERIODS = ("15", "5.5", "3.5")
SENSOR = "mocap"


def avail_gb() -> float:
	import psutil
	return psutil.virtual_memory().available / 1024 ** 3


def stamp() -> str:
	return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def runs_log(msg: str) -> None:
	tag = os.environ.get("CAMPAIGN_TAG", "C108 MLP")
	with open(RUNS, "a") as f:
		f.write(f"{stamp()} {tag} {msg}\n")
	print(f"[{tag} {stamp()}] {msg}", flush=True)


def child_env() -> dict:
	env = {**os.environ, "PYTHONPATH": os.path.join(REPO, "src"), "WNN_CONTROLLER_GPU_EVAL": "0", "RAYON_NUM_THREADS": "2",
	       "OMP_NUM_THREADS": "2", "ALLIN_DATA": os.path.join(SHARED, "ctrl83", "data")}
	env.pop("TRACK_UNITS", None)   # never a smoke unit cap in the campaign
	return env


def wait_gate(what: str, scoring: bool) -> None:
	"""Block until >= START_GB available (and, for a scoring step, C107Q's scorer lock is free)."""
	warned = set()
	while True:
		if os.path.exists(STOP):
			runs_log(f"STOPPED before {what} (ctrl108/stop)")
			sys.exit(0)
		a = avail_gb()
		if a < START_GB:
			if "mem" not in warned:
				runs_log(f"WAIT-MEM {what}: available {a:.1f} GiB < {START_GB:.0f} GiB (yields to the IDS worker + the controller run)")
				warned.add("mem")
		elif scoring and os.path.isdir(SCORE_LOCK):
			if "lock" not in warned:
				print(f"[c108 {stamp()}] {what}: C107Q scorer lock held, waiting", flush=True)
				warned.add("lock")
		else:
			return
		time.sleep(POLL_S)


def run_step(what: str, cmd: list, env: dict, log_path: str, scoring: bool) -> str:
	"""Run one step under the memory guard; returns the last non-empty output line."""
	wait_gate(what, scoring)
	with open(log_path, "a") as lf:
		lf.write(f"\n# {stamp()} {what}: {' '.join(cmd)}\n")
		lf.flush()
		p = subprocess.Popen(["nice", "-n", "15"] + cmd, cwd="/tmp", env=env, stdout=lf, stderr=subprocess.STDOUT,
		                     start_new_session=True)
		while p.poll() is None:
			a = avail_gb()
			if a < KILL_GB:
				os.killpg(p.pid, signal.SIGKILL)
				p.wait()
				runs_log(f"KILLED-MEM {what}: available {a:.1f} GiB < {KILL_GB:.0f} GiB; campaign stopped (controller-side work is the sacrifice)")
				sys.exit(3)
			time.sleep(POLL_S)
	lines = [l.strip() for l in open(log_path, errors="replace").read().splitlines() if l.strip()]
	if p.returncode != 0:
		runs_log(f"FAILED {what} rc={p.returncode}: {lines[-1][:300] if lines else ''} (log {log_path}); campaign stopped")
		sys.exit(p.returncode)
	return lines[-1] if lines else ""


def train(cid: str, pair: str, arm: str, seed: int, data: str, env: dict, log_path: str) -> None:
	if os.path.exists(os.path.join(data, f"{cid}.npz")):
		return
	import mlp_ids as M
	t0 = time.time()
	spec = M.arm_spec(M.PAIRS[pair]["arms"], arm)
	if spec["method"] == "ppo":   # CTRL-110 arm r: SimpleFlight's own learner, the recipe's DECLARED budget
		cmd = [PY, os.path.join(SHARED, "ctrl110", "ppo_sf.py"), "--arm", arm, "--seed", str(seed),
		       "--iterations", str(int(spec["iterations"]))]
	else:
		cmd = [PY, os.path.join(SHARED, "ctrl84", "mlp_baseline.py"), "--pair", pair, "--arm", arm, "--seed", str(seed)]
	run_step(f"{cid} TRAIN", cmd, env, log_path, scoring=False)
	v = json.load(open(os.path.join(data, f"{cid}__val.json")))
	row = next(r for r in v["rows"] if r["hp"] == v["selected"])["val"]
	runs_log(f"{cid} TRAIN done ({(time.time() - t0) / 60:.0f} min): selected hp{v['selected']} {v['grid'][v['selected']]} on VAL "
	         f"({len(v['val_units'])} units x {v['val_episodes']} eps; VAL = tuning, not a result): stable {row['stable']:.2f} "
	         f"err {row['err']:.3f} steady {row['steady']:.3f} fails {row['fails']} | paired {v['paired']}")


def allin(cid: str, env: dict, log_path: str, abi: str) -> None:
	line = run_step(f"{cid} ALLIN", [PY, os.path.join(SHARED, "ctrl83", "allin.py"), "score", cid, "--horizon", "10",
	                                 "--pos-sensor", SENSOR], env, log_path, scoring=True)
	if line.startswith("[allin]"):
		runs_log(f"{cid} ALLIN all-in 10 s + pos sensor {SENSOR} (TEST, report-only, ABI {abi}): {line}")


def track(cid: str, env: dict, log_path: str, abi: str) -> None:
	for t in PERIODS:
		line = run_step(f"{cid} TRACK T={t}", [PY, os.path.join(SHARED, "ctrl101", "track.py"), "score", cid, "--T", t,
		                                         "--cell", "all"], {**env, "ALLIN_POS_SENSOR": SENSOR}, log_path, scoring=True)
		if line.startswith("[track]"):
			runs_log(f"{cid} TRACK fig8 all + {SENSOR} T={t} (TEST, report-only, ABI {abi}; paired spec's own clamp): {line}")


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--seeds", default="1,2,3")
	ap.add_argument("--pair", default="tr")
	ap.add_argument("--arm", default="c")
	ap.add_argument("--dry-run", action="store_true")
	o = ap.parse_args()
	sys.path.insert(0, os.path.join(SHARED, "ctrl84"))
	import mlp_ids as M
	P = M.PAIRS[o.pair]
	if o.arm not in P["arms"]:
		sys.exit(f"--arm {o.arm} is not an arm of pair {o.pair} ({sorted(P['arms'])})")
	env = child_env()
	abi = subprocess.run([PY, "-c", "import ram_controller as c, wnn.control._accel as A; print(c.ABI_VERSION, A.EXPECTED_ABI)"],
	                     cwd="/tmp", env=env, capture_output=True, text=True).stdout.strip()
	if len(set(abi.split())) != 1:
		sys.exit(f"ram_controller / facade ABI mismatch: {abi!r}")
	abi = abi.split()[0]
	seeds = [int(s) for s in o.seeds.split(",")]
	os.makedirs(P["data"], exist_ok=True)
	plan = f"pair {o.pair} (paired {P['base_arm']} sN) arm {o.arm} {P['arms'][o.arm]} seeds {seeds} | ABI {abi} | avail {avail_gb():.1f} GiB"
	if o.dry_run:
		print(f"[c108] DRY RUN: {plan}; per seed: TRAIN -> ALLIN 10 s {SENSOR} -> TRACK T={','.join(PERIODS)}; data {P['data']}")
		return
	os.nice(15)
	runs_log(f"START (pid {os.getpid()}): {plan}; light (nice 15, RAYON 2, CPU scorer); log {P['data']}/<id>.log")
	for s in seeds:
		cid = f"mlp{o.pair}{o.arm}_s{s}"
		log_path = os.path.join(P["data"], f"{cid}.log")
		train(cid, o.pair, o.arm, s, P["data"], env, log_path)
		allin(cid, env, log_path, abi)
		track(cid, env, log_path, abi)
		runs_log(f"{cid} DONE (train + all-in 10 s {SENSOR} + track T={','.join(PERIODS)}); rows: scripts/ctrl_seed_table.py --experiment all-in|track --pos-sensor {SENSOR}")
	runs_log(f"DONE seeds {seeds}")


if __name__ == "__main__":
	main()
