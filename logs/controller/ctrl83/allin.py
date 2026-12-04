"""THE controller experiment "all-in" (Luiz 28/11/2026): one standard readout for every controller. REPORT-ONLY.

all-in = cell `all` of cells.py (Amendment 5; the internal id stays `all` so the flying CTRL-91b driver and
run_grid.py keep working). Every perturbation is drawn at once, per episode: loss-only wear U(0.64, 1.00), mass
±38 %, plant lag T_e ~ U(0.16, 0.24) s, sensor noise x1.2, inertia ±20 %, control latency 8-12 ms, T/W >= 1.44 floor
with pool resampling. Default horizon 10 s = THE standard (Luiz 28/11 ~22:00 EST; Molchanov 2019, Crazyflie 10 s
hover; literature 5-50 s: Zhang 2022 5 s, L1Quad 2023 5 s, RAPTOR 2025 50 s). steps_per_episode only, no Rust change.
--horizon 50 = the ENDURANCE check (RAPTOR), FINAL WINNERS ONLY, never a normal arm. The 120 s caches (28/11) stay as
history and are not shown by default. 35 TEST units x 100 episodes = 3500 episodes per controller. A variant is "all-in + <what differs>"
(e.g. "all-in + 2 s" = the ctrl83 2 s caches).

  allin.py score <controller> [--horizon 10]    score one controller (skips when its cache exists)
  allin.py run [--horizon 10]  [--controllers k1,k2] [--streams 3]   score the standard set, resumable
  allin.py tag <run tag | controller id>        print the controller id (for allin_after_end.sh)

controller = a cells.py id: l2bnm_sN / l2bnmi_sN / l2bnmr_sN / wnn_sN (legacy l2b) | mpcofA | pid | lqi | mpcofB
             | mlpa_sN / mlpb_sN / mlpc_sN (CTRL-84 MLP baseline, ctrl84/mlp_ids.py: the VAL-selected head on the paired
               l2bnm sN run's plant, the same long_score.py call + gates; summary tag = None, paired = the WNN tag).
Env: CTRL84_SITE is PREPENDED to the scorer's PYTHONPATH (an UNPACKED wheel, e.g. ABI 71 beside the installed
one; never installed); the src tree is THIS checkout's. ALLIN_DATA overrides the cache dir (default ./data).
Scorers (never reimplemented): WNN + rivals = ctrl93/long_score.py (ControllerEvaluator.score_genomes /
classical_baseline.teacher_metrics, the score_cell.py gates G1/G2/G5), row B = ctrl93/rowb_long.py (cargo probe,
self-check + row-A gate).
Cache (beside the 2 s caches): data/<k>__all__<H>s.npz (per unit) + data/<k>__all__<H>s.json (the summary the
standard table reads: stable floored from fails, err / steady / pos means, fails, track_fail, tag). Row B:
data/mpcofB__all__<H>s.json. CTRL-110: track_fail = episodes that diverged or strayed > 1 m from the hold setpoint
(controller/track_fail.rs) — the SAME verdict for every row; pos keeps charging those episodes (stricter than
SimpleFlight's success-only error). A pre-CTRL-110 cache has no track_fail (the table prints "?").
CTRL-114 (two column blocks, Luiz 04/12): the summary also carries the LITERATURE block — n_succ (episodes not
track-failed), tilt (roll/pitch-only err, every episode), tilt_succ / pos_succ (over the n_succ episodes), err_roll /
err_pitch (deg) — from long_score.py columns 10-15; a pre-CTRL-114 cache has none ("?").
Reproduction gate: when the ctrl93 probe cache of the same (controller, horizon) exists, err / steady / fails must
match it (exit 2, nothing kept).
"""
import argparse, json, math, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ctrl84"))
import cells as C
import mlp_ids as M  # CTRL-84: the MLP baseline as a scorable controller kind

PY = "/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python"
P93 = os.path.join(HERE, "..", "ctrl93")
DATA = os.environ.get("ALLIN_DATA", os.path.join(HERE, "data"))
SRC = os.path.abspath(os.path.join(HERE, "..", "..", "..", "src"))  # this checkout's src tree
LOG = os.path.join(DATA, "allin.log")
CELL = "all"           # internal id of the all-in cell (cells.py, Amendment 5)
EXPERIMENT = "all-in"


def experiment():
	"""The experiment name the summary carries: "all-in", or "all-in + pos sensor <SPEC>" (CTRL-100)."""
	spec = C.pos_sensor_spec()
	return EXPERIMENT + (f" + pos sensor {spec}" if spec else "")
RIVAL_IDS = ("mpcofB", "mpcofA", "pid", "lqi")
STANDARD_WNN = ("l2bnm_s1", "l2bnm_s2", "l2bnm_s3", "l2bnmi_s1", "l2bnmi_s2", "l2bnmi_s3",
                "l2bnmr_s1", "l2bnmr_s2", "l2bnmr_s3")


def base(k, h):
	# CTRL-100: a pos-sensor variant ("all-in + pos sensor") caches beside, never over, the standard one.
	return os.path.join(DATA, f"{k}__{CELL}{C.pos_sensor_tag()}__{h:g}s")


def done(k, h):
	return os.path.exists(base(k, h) + ".json")


def controller_id(x):
	"""A cells.py controller id from a controller id or a full run tag."""
	if x in C.ALL_CONTROLLERS or M.is_mlp(x):
		return x
	for k in C.ALL_CONTROLLERS:
		if C.is_wnn(k) and C.wnn_tag(k) == x:
			return k
	sys.exit(f"allin: {x} is neither a cells.py controller id nor the tag of one (add its arm to cells.EXTRA_WNN)")


def floor_pct(fails, n):
	return math.floor(10000 * (1 - fails / n) + 1e-9) / 100


def summary_npz(k, h, npz):
	import numpy as np
	z = np.load(npz)
	U, meta = z["units"], json.loads(str(z["meta"]))
	if U.shape[1] < 9:
		sys.exit(f"allin: {npz} has no pos column (pre-28/11 long_score)")
	n = int(len(U) * meta["episodes"])
	fails = int(U[:, 4].sum())
	extra = dict(paired=meta["tag"], mlp_payload=meta.get("mlp_payload")) if M.is_mlp(k) else {}
	track_fail = int(U[:, 9].sum()) if U.shape[1] >= 10 else None   # CTRL-110 column (long_score.py)
	# CTRL-114: the literature block (long_score.py columns 9-13); a pre-CTRL-114 cache has none (the table prints "?").
	lit = {k2: v for k2, v in lit_block(U).items() if k2 != "track_fail"} if U.shape[1] >= 16 else {}
	return dict(controller=k, tag=meta["tag"] if C.is_wnn(k) else None, **extra, experiment=experiment(), cell=CELL, horizon_s=h,
	            units=int(len(U)), episodes=n, stable=floor_pct(fails, n), err=float(U[:, 2].mean()),
	            steady=float(U[:, 3].mean()), pos=float(U[:, 8].mean()), fails=fails, track_fail=track_fail, **lit,
	            abi=meta["abi"], wall_s=meta["wall_s"])


def lit_block(U):
	"""score_cell.lit_summary on long_score's layout (LIT_COLS from column 9) + the roll / pitch split (columns 14-15).
	Imported lazily: score_cell pulls in the scorer stack, which the table-only commands never need."""
	import score_cell as S
	return {**S.lit_summary(U, 9), "err_roll": float(U[:, 14].mean()), "err_pitch": float(U[:, 15].mean())}


def gate_vs_probe(k, h, s):
	"""The ctrl93 probe cache at the same (controller, horizon) must be reproduced (prefix-identical scorer calls)."""
	import numpy as np
	p = os.path.join(P93, "data", f"{k}__{CELL}{C.pos_sensor_tag()}__{h:g}.npz")
	if not os.path.exists(p):
		return "probe gate n/a"
	U = np.load(p)["units"]
	if abs(U[:, 2].mean() - s["err"]) > 1e-9 or abs(U[:, 3].mean() - s["steady"]) > 1e-9 or int(U[:, 4].sum()) != s["fails"]:
		print(f"ALLIN GATE FAIL: {k} {h:g}s does not reproduce the ctrl93 probe cache {p}", file=sys.stderr)
		sys.exit(2)
	return "probe gate ok"


def score(k, h):
	if done(k, h):
		return
	env = {**os.environ, "PYTHONPATH": ":".join(x for x in (os.environ.get("CTRL84_SITE"), SRC) if x)}
	if k == "mpcofB":
		out = base(k, h) + ".json"
		tmp = base(k, h) + ".probe.json"
		p = subprocess.run(["nice", "-n", "15", PY, os.path.join(P93, "rowb_long.py"), CELL, str(h), tmp], env=env,
		                   capture_output=True, text=True)
		if p.returncode != 0:
			sys.stderr.write(p.stderr[-2000:]); sys.exit(p.returncode)
		r = json.load(open(tmp))
		b = r["rows"]["B"]
		s = dict(controller=k, tag=None, experiment=experiment(), cell=CELL, horizon_s=h, units=35, episodes=b["episodes"],
		         stable=floor_pct(b["fails"], b["episodes"]), err=b["err"], steady=b["steady"], pos=b["pos"],
		         fails=b["fails"], track_fail=b.get("track_fail"),
		         **{k2: b[k2] for k2 in ("n_succ", "tilt", "tilt_succ", "pos_succ") if k2 in b},   # CTRL-114 (probe)
		         abi=r["abi_wheel"], gate=r["gate"])
		json.dump(s, open(out + ".tmp", "w"), indent=1)
		os.replace(out + ".tmp", out)
		os.remove(tmp)
		print(f"[allin] {k:10s} {h:g}s stable {s['stable']:.2f} err {s['err']:.3f} steady {s['steady']:.3f} pos {s['pos']:.3f} "
		      f"fails {s['fails']}/{s['episodes']} | {r['gate']}", flush=True)
		return
	npz = base(k, h) + ".npz"
	p = subprocess.run(["nice", "-n", "15", PY, os.path.join(P93, "long_score.py"), k, CELL, str(h), npz], env=env,
	                   capture_output=True, text=True)
	if p.returncode != 0:
		sys.stderr.write(p.stderr[-2000:]); sys.exit(p.returncode)
	s = summary_npz(k, h, npz)
	s["gate"] = gate_vs_probe(k, h, s)
	json.dump(s, open(base(k, h) + ".json.tmp", "w"), indent=1)
	os.replace(base(k, h) + ".json.tmp", base(k, h) + ".json")
	print(f"[allin] {k:10s} {h:g}s stable {s['stable']:.2f} err {s['err']:.3f} steady {s['steady']:.3f} pos {s['pos']:.3f} "
	      f"fails {s['fails']}/{s['episodes']} | {s['gate']} | {s['wall_s']}s", flush=True)


def log(msg):
	with open(LOG, "a") as f:
		f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + msg + "\n")


def available(ks):
	"""WNN ids whose winner exists (an arm not yet flown is skipped, not an error)."""
	out = []
	for k in ks:
		if not C.is_wnn(k) or os.path.exists(f"/Users/lacg/wnn/logs/controller/ctrl48/{C.wnn_tag(k)}_winner.yaml.gz"):
			out.append(k)
	return out


def run(h, ks, streams):
	"""Score ks with `streams` serial streams in parallel (the WNN scorer is 1 core per genome; rivals RAYON 3)."""
	todo = [k for k in available(ks) if not done(k, h)]
	log(f"RUN {h:g}s {len(todo)} pending: {todo}")
	lanes = [todo[i::streams] for i in range(streams)]
	procs = []
	for lane in lanes:
		if lane:
			procs.append(subprocess.Popen([PY, os.path.abspath(__file__), "lane", str(h), ",".join(lane)]))
	rc = max([p.wait() for p in procs] or [0])
	log(f"RUN {h:g}s done rc={rc}")
	return rc


def lane(h, ks):
	for k in ks:
		t0 = time.time()
		env_r = "3" if not (C.is_wnn(k) or M.is_mlp(k)) else "1"
		os.environ["RAYON_NUM_THREADS"] = env_r
		p = subprocess.run([PY, os.path.abspath(__file__), "score", k, "--horizon", str(h)], capture_output=True, text=True)
		line = [l for l in p.stdout.splitlines() if l.startswith("[allin]")]
		log(f"{k} rc={p.returncode} {time.time() - t0:.0f}s {line[-1] if line else p.stderr.strip()[-400:]}")
		print(line[-1] if line else f"[allin] {k} rc={p.returncode}", flush=True)
		if p.returncode != 0:
			return p.returncode
	return 0


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("cmd", choices=("score", "run", "tag", "lane"))
	ap.add_argument("what", nargs="*")
	ap.add_argument("--horizon", type=float, default=10.0,
	                help="episode seconds: 10 = THE standard; 50 = endurance, final winners only; 120 = 28/11 history")
	ap.add_argument("--controllers", default=",".join(STANDARD_WNN + RIVAL_IDS))
	ap.add_argument("--streams", type=int, default=3)
	ap.add_argument("--pos-sensor", default=None, metavar="SPEC",
	                help="CTRL-100 (controller ABI >= 75): 'all-in + pos sensor' — every controller (WNN, MLP, "
	                     "rivals, row B) reads the position sensor SPEC: a preset (mocap | flow, "
	                     "docs/position_sensor_params_sources.md) or 11 comma-separated values "
	                     "sigma_pos,sigma_vel,sigma_alt,sigma_vz,delay_ms,rate_xy_hz,rate_z_hz,mode(0 white|1 integrated),"
	                     "vel_scale_err,alt_offset_m,drop_prob. Cached as <k>__all+pos-<SPEC>__<H>s. Unset = the standard all-in.")
	o = ap.parse_args()
	if o.pos_sensor:
		os.environ["ALLIN_POS_SENSOR"] = o.pos_sensor  # inherited by every lane / scorer subprocess
	os.makedirs(DATA, exist_ok=True)
	if o.cmd == "tag":
		print(controller_id(o.what[0]))
	elif o.cmd == "score":
		score(controller_id(o.what[0]) if o.what[0] != "mpcofB" else "mpcofB", o.horizon)
	elif o.cmd == "lane":
		sys.exit(lane(float(o.what[0]), o.what[1].split(",")))
	else:
		sys.exit(run(o.horizon, o.controllers.split(","), o.streams))


if __name__ == "__main__":
	main()
