"""CTRL-147 / CTRL-170: the VAL feasibility gate for ONE arm / seed — prints PASS or FAIL.

  python -m wnn.control_bench.teacher_free.val_gate --arm rq|rb|r2q|r2b|gq|gb|r3q|r3b|rpiq|rpib --seed 1
            [--gate d4|hold] [--iterations N] [--generations G] [--rounds R]
            [--artifact PATH] [--replicates 5] [--val-units U] [--val-episodes V] [--threads T] [--out-dir DIR]
            [--mga-population P] [--mga-eval-episodes E] [--mga-grow-every N]  (G only; SMOKE shrinks)

Trains the arm at the GATE budget unless --artifact names a trained run — arm R / R2 (rq / rb / r2q / r2b):
--iterations (default the arm's: R 300, R2 its declared 20,000 — prereg docs/ctrl147_r2_prereg.md §3; rw_train.py);
arm G (gq / gb, WNN-15 a2): --generations (default the design §3 gate budget 60; mga_train.py) — then
scores it on the run's VAL units (the paired base run's 20 stage-select units x its test_episodes, the CPU scorer, the
self-flown ladder) and applies the three declared criteria — ALL must hold:
  (a) VAL mean SimpleFlight return per episode > the EMPTY controller's + 3 SD, the EMPTY controller (same connections,
      same ladder, no cells) scored on --replicates IC replicates of the VAL units (replicate 0 = the VAL units, r > 0 =
      the same count of fresh IC seeds, disjoint from TEST and the train/test seeds) — mean and SD over replicates;
  (b) VAL track-fail <= 50 % of the VAL episodes (lost: diverged or > 1 m from the reference; track_fail.rs);
  (c) VAL stable >= 20 % — the house attitude criterion, TEACHER-REFERENCED (AttErrRef tilt), a sanity floor only.
CTRL-170 arms (r3q / r3b: R3, --iterations default its declared 5,000; rpiq / rpib: route 1, --rounds default 20) fly
the HOLD regime and are judged by the HOLD gate (hold_gate.py, docs/ctrl170_prereg.md §3) — --gate defaults to `hold`
for them and to `d4` (above) for the CTRL-147 arms: (a) as above; (b) VAL succ >= 80 %; (c) VAL hold pos median
<= 0.5 m; err / stable reported, labelled teacher-referenced, never gated.
A FAIL is a result: log it on the story; the arm is not re-tuned on VAL. --val-units / --val-episodes shrink the read
for a SMOKE (the verdict is then labelled SMOKE, never a gate result).
"""
import argparse, math, os, sys, time

from wnn.io import research_yaml as ry

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")

TRACK_FAIL_MAX = 0.50   # D4
STABLE_MIN = 0.20       # D4
SD_K = 3.0              # design §5 (a)
REPLICATE_STRIDE = 10_000_019


def log(msg):
	print(f"[ctrl147-gate {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class SfTap:
	"""Arm the CPU scorer's measurement-only sinks (fail_out, sf_out) on the ONE call made inside the block."""
	def __enter__(self):
		import wnn.control._accel as A
		self.A, self.real, self.fail, self.sf = A, A.score_controllers_cpu, [], []

		def tapped(*aa, **kk):
			return self.real(*aa, **{**kk, "fail_out": self.fail, "sf_out": self.sf})
		A.score_controllers_cpu = tapped
		return self

	def __exit__(self, *exc):
		self.A.score_controllers_cpu = self.real

	def one(self) -> tuple:
		if len(self.fail) != 2 or len(self.sf) != 3:
			raise RuntimeError(f"SfTap: expected one scorer call on one controller (fail {len(self.fail)}, sf {len(self.sf)})")
		return self.fail[0], self.sf[0] / max(self.sf[2], 1.0), self.sf[1] / max(self.sf[2], 1.0)


def score_unit(run, genome, unit: int, episodes: int) -> dict:
	"""One VAL unit through the TEST evaluator construction (scoring/cell_score.py), score-only."""
	from wnn.control.evaluator import ControllerEvaluator
	from wnn.control.phased_ga import _rg_config
	a, ec0 = run.a, run.ec0
	ev = ControllerEvaluator(run.spec, num_eval_episodes=episodes, seed=unit, episode_config=ec0, thresholds=run.thresholds,
	                         rg_config=_rg_config(a, ec0, unit), max_train_workers=1, num_eval_folds=a.num_eval_folds,
	                         max_eval_workers_gpu=False)
	with SfTap() as tap:
		m = ev.score_genomes([genome])[0]
	lost, ret, dec = tap.one()
	return dict(unit=unit, stable=float(m.stable_rate), err=float(m.mean_attitude_error_deg), pos=float(m.mean_position_error_m),
	            lost=float(lost), sf_return=float(ret), sf_decisions=float(dec), episodes=episodes)


def score_units(run, genome, units: list, episodes: int) -> dict:
	rows = [score_unit(run, genome, u, episodes) for u in units]
	n = len(rows)
	return dict(rows=rows, sf_return=sum(r["sf_return"] for r in rows) / n, stable=sum(r["stable"] for r in rows) / n,
	            track_fail=sum(r["lost"] for r in rows) / (n * episodes), err=sum(r["err"] for r in rows) / n,
	            pos=sum(r["pos"] for r in rows) / n)


def replicate_units(run, units: list, r: int) -> list:
	"""Replicate r of the VAL units: r = 0 the units, else fresh IC seeds disjoint from TEST and train/test."""
	if r == 0:
		return list(units)
	out = [int(u) + r * REPLICATE_STRIDE for u in units]
	taken = set(int(s) for s in (getattr(run.a, "test_seeds", None) or [])) | {int(run.seeds.train), int(run.seeds.test)}
	if taken & set(out):
		raise SystemExit(f"CTRL-147 gate: replicate {r} seeds collide with TEST / train / test seeds")
	return out


def score_empties(run, units: list, episodes: int, replicates: int) -> list:
	"""The EMPTY controller (the run's connections and ladder, no cells) on `replicates` IC replicates of the units."""
	empty = run.genome.clone()
	empty.cells = None
	empties = []
	for r in range(replicates):
		e = score_units(run, empty, replicate_units(run, units, r), episodes)
		empties.append(e)
		log(f"EMPTY replicate {r}: sf_return {e['sf_return']:.2f} | track-fail {100 * e['track_fail']:.1f}% | "
		    f"stable {100 * e['stable']:.1f}%")
	return empties


def trained_genome(run, artifact: str):
	"""The artifact's memory on the run's genome (the connections must be the artifact's, else refuse)."""
	import numpy as np
	z = np.load(artifact, allow_pickle=False)
	sc, oc = run.genome.to_connections()
	if list(map(int, z["output_conns"])) != list(map(int, oc)) or list(map(float, z["thresholds"])) != [float(np.float32(t)) for t in run.thresholds]:
		raise SystemExit(f"CTRL-147 gate: {artifact} was not trained on this run's connections / ladder")
	from wnn.control.recurrent_genome import MemoryPayload
	g = run.genome.clone()
	g.cells = MemoryPayload.from_triples([], [[int(n), int(a), int(v)] for n, a, v in z["output_cells"]])
	return g, ry.loads(str(z["meta"]))   # YAML meta (a pre-WNN-12 artifact's JSON meta parses too)


def verdict(trained: dict, empties: list) -> dict:
	mu = sum(e["sf_return"] for e in empties) / len(empties)
	sd = math.sqrt(sum((e["sf_return"] - mu) ** 2 for e in empties) / max(len(empties) - 1, 1))
	bar = mu + SD_K * sd
	crit = dict(a=trained["sf_return"] > bar, b=trained["track_fail"] <= TRACK_FAIL_MAX, c=trained["stable"] >= STABLE_MIN)
	return dict(empty_mean=mu, empty_sd=sd, bar=bar, criteria=crit, passed=all(crit.values()))


def parse():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	from wnn.control_bench.teacher_free.run_setup import ARMS
	ap.add_argument("--arm", choices=sorted(ARMS), required=True)
	ap.add_argument("--seed", type=int, default=1)
	ap.add_argument("--iterations", type=int, default=None, help="arm R / R2 gate budget (default the arm's: R 300, R2 20000)")
	ap.add_argument("--generations", type=int, default=None, help="arm G's gate budget (default: design §3, 60)")
	ap.add_argument("--rounds", type=int, default=None, help="route 1's budget (default: its declared 20)")
	ap.add_argument("--gate", choices=("d4", "hold"), default=None, help="default: hold for the CTRL-170 arms, d4 otherwise")
	ap.add_argument("--mga-population", type=int, default=None, help="arm G: SMOKE ONLY population")
	ap.add_argument("--mga-eval-episodes", type=int, default=None, help="arm G: SMOKE ONLY episodes per CRN pool")
	ap.add_argument("--mga-grow-every", type=int, default=None, help="arm G: SMOKE ONLY growth period")
	ap.add_argument("--artifact", default=None, help="score this trained run instead of training one")
	ap.add_argument("--replicates", type=int, default=5)
	ap.add_argument("--val-units", type=int, default=None, help="SMOKE ONLY: the first U VAL units")
	ap.add_argument("--val-episodes", type=int, default=None, help="SMOKE ONLY: episodes per VAL unit")
	ap.add_argument("--threads", type=int, default=2)
	ap.add_argument("--n-ics", type=int, default=None, help="default: the arm's")
	ap.add_argument("--eval-every", type=int, default=None, help="default: the arm's")
	ap.add_argument("--episode-s", type=float, default=None, help="R3 only: rw_train --episode-s, the length of a TRAINING episode (default: the arm's, 5 s; the gate cell does not move)")
	ap.add_argument("--heading-weight", type=float, default=0.0, help="R3 only: rw_train --heading-weight (0 = off)")
	ap.add_argument("--start-yaw-deg", type=float, default=None, help="heading arm only: rw_train --start-yaw-deg")
	ap.add_argument("--binary-credit", choices=("window", "bank"), default="window", help="heading arm on BINARY only: rw_train --binary-credit")
	ap.add_argument("--train-mix", choices=("hold", "base"), default="hold", help="heading arm only: rw_train --train-mix (the gate cell stays HOLD)")
	from wnn.control_bench.teacher_free.rw_train import add_drones_and_near, add_length_and_mass, add_rate
	add_length_and_mass(ap)
	add_rate(ap)
	add_drones_and_near(ap)
	ap.add_argument("--out-dir", default=None)
	return ap.parse_args()


def budget_of(config: dict) -> str:
	"""The trained budget of an artifact's config in one phrase."""
	for key, unit in (("iterations", "it"), ("generations", "gens"), ("rounds", "rounds")):
		if key in config:
			return f"{config[key]} {unit}"
	return "?"


def train_rpi(o, out_dir: str) -> str:
	"""Route 1 at its declared budget (rpi_train.py)."""
	from wnn.control.rollout_improvement_config import DECLARED_ROUNDS
	from wnn.control_bench.teacher_free import rpi_train as P
	argv = ["--arm", o.arm, "--seed", str(o.seed), "--rounds", str(o.rounds or DECLARED_ROUNDS), "--threads", str(o.threads),
	        "--out-dir", out_dir]
	_, _, _, path = P.train(P.parse(argv), log=log)
	return path


def train_g(o, out_dir: str) -> str:
	"""Arm G at the gate budget (mga_train.py); the SMOKE knobs shrink it (the verdict is then SMOKE)."""
	from wnn.control.memory_ga_config import GATE_GENERATIONS
	from wnn.control_bench.teacher_free import mga_train as G
	argv = ["--arm", o.arm, "--seed", str(o.seed), "--generations", str(o.generations or GATE_GENERATIONS),
	        "--threads", str(o.threads), "--out-dir", out_dir]
	for flag, v in (("--population", o.mga_population), ("--eval-episodes", o.mga_eval_episodes), ("--grow-every", o.mga_grow_every)):
		if v is not None:
			argv += [flag, str(v)]
	_, _, _, path = G.train(G.parse(argv), log=log)
	return path


def main():
	o = parse()
	from wnn.control.teacher_free_guard import TeacherFreeGuard
	from wnn.control_bench.registry import run_log as T
	from wnn.control_bench.teacher_free import rw_train as R
	from wnn.control_bench.teacher_free import run_setup as S
	out_dir = o.out_dir or R.data_dir(o.arm)
	gate = o.gate or ("hold" if o.arm in S.HOLD_ARMS else "d4")
	smoke = o.val_units is not None or o.val_episodes is not None
	smoke = smoke or any(v is not None for v in (o.mga_population, o.mga_eval_episodes, o.mga_grow_every))
	if o.heading_weight and not o.arm.startswith("r3"):
		sys.exit("--heading-weight: R3 arms only")
	if o.episode_s is not None and not o.arm.startswith("r3"):
		sys.exit("--episode-s: R3 arms only")
	if o.start_yaw_deg is not None and not o.heading_weight:
		sys.exit("--start-yaw-deg: the heading arm only (needs --heading-weight > 0)")
	if o.binary_credit != "window" and not (o.heading_weight and o.arm == "r3b"):
		sys.exit("--binary-credit: the BINARY heading arm only (r3b with --heading-weight > 0)")
	if o.train_mix != "hold" and not o.heading_weight:
		sys.exit("--train-mix: the heading arm only (needs --heading-weight > 0)")
	if (o.rate_weight or o.rate_half is not None or o.rate_against != "rest") and not o.heading_weight:
		sys.exit("--rate-weight / --rate-half / --rate-against: the heading arm only (needs --heading-weight > 0)")
	if o.tilt_inputs != "law" and not o.heading_weight:
		sys.exit("--tilt-inputs: the heading arm only (needs --heading-weight > 0)")
	if o.alt_inputs != "law" and not o.heading_weight:
		sys.exit("--alt-inputs: the heading arm only (needs --heading-weight > 0)")
	if o.finer_cuts != "none" and not o.heading_weight:
		sys.exit("--finer-cuts: the heading arm only (needs --heading-weight > 0)")
	if o.heading_half_deg is not None and not o.heading_weight:
		sys.exit("--heading-half-deg: the heading arm only (needs --heading-weight > 0)")
	if R.drones_and_near_argv(o) and not o.heading_weight:
		sys.exit("--train-mass-range / --train-lag-range / --train-delay-ms / --near-weight / --near-half-m / --lean-weight / --lean-half-deg / --start-tilt-deg / --start-tilt-every: the heading arm only (needs --heading-weight > 0)")
	path = o.artifact
	if path is None and o.arm.startswith("g"):
		path = train_g(o, out_dir)
	elif path is None and o.arm.startswith("rpi"):
		path = train_rpi(o, out_dir)
	elif path is None:
		from wnn.control.reward_write_config import gate_iterations
		iterations = o.iterations if o.iterations is not None else gate_iterations(o.arm)
		argv = ["--arm", o.arm, "--seed", str(o.seed), "--iterations", str(iterations), "--threads", str(o.threads), "--out-dir", out_dir,
		        "--heading-weight", str(o.heading_weight), "--binary-credit", o.binary_credit, "--train-mix", o.train_mix]
		for flag, v in (("--n-ics", o.n_ics), ("--episode-s", o.episode_s), ("--eval-every", o.eval_every), ("--start-yaw-deg", o.start_yaw_deg),
		                ("--train-mass-jitter", o.train_mass_jitter), ("--patience", o.patience or None), ("--compare-at", o.compare_at),
		                ("--rate-weight", o.rate_weight or None), ("--rate-half", o.rate_half),
		                ("--rate-against", None if o.rate_against == "rest" else o.rate_against),
		                ("--tilt-inputs", None if o.tilt_inputs == "law" else o.tilt_inputs),
		                ("--alt-inputs", None if o.alt_inputs == "law" else o.alt_inputs),
		                ("--finer-cuts", None if o.finer_cuts == "none" else o.finer_cuts),
		                ("--heading-half-deg", o.heading_half_deg)):
			if v is not None:
				argv += [flag, str(v)]
		targs = R.parse(argv + R.drones_and_near_argv(o))
		_, _, _, path = R.train(targs, log=log)
	with TeacherFreeGuard() as guard:
		run = S.setup(o.arm, o.seed, log=log, **S.inputs_of(path))
		genome, meta = trained_genome(run, path)
		units = T.val_units(run.tag)[: (o.val_units or 20)]
		eps = int(o.val_episodes or run.a.test_episodes)
		t0 = time.time()
		trained = score_units(run, genome, units, eps)
		budget = f"{meta['trained_iterations']} it" if "trained_iterations" in meta and "iterations" in meta["config"] else budget_of(meta["config"])
		log(f"trained ({budget}): VAL sf_return {trained['sf_return']:.2f} | track-fail "
		    f"{100 * trained['track_fail']:.1f}% | stable {100 * trained['stable']:.1f}% (teacher-referenced) | "
		    f"err {trained['err']:.2f} | pos {trained['pos']:.3f} m | {time.time() - t0:.0f} s")
		empties = score_empties(run, units, eps, int(o.replicates))
		if guard.calls:
			sys.exit(f"CTRL-147: teacher paths were called: {guard.calls}")
	tag = "SMOKE " if smoke else ""
	if gate == "hold":
		from wnn.control_bench.teacher_free import hold_gate as H
		v = H.verdict(trained, empties)
		print(f"{tag}{'PASS' if v['passed'] else 'FAIL'}  {R.cid(o.arm, o.seed)}  HOLD gate  {H.line(trained, v)}", flush=True)
	else:
		v = verdict(trained, empties)
		c = v["criteria"]
		print(f"{tag}{'PASS' if v['passed'] else 'FAIL'}  {R.cid(o.arm, o.seed)}  (a) sf_return {trained['sf_return']:.2f} > EMPTY "
		      f"{v['empty_mean']:.2f} + 3 SD {v['empty_sd']:.2f} = {v['bar']:.2f}: {c['a']} | (b) track-fail "
		      f"{100 * trained['track_fail']:.1f}% <= 50%: {c['b']} | (c) stable {100 * trained['stable']:.1f}% >= 20% "
		      f"(teacher-referenced): {c['c']}", flush=True)
	gate_path = os.path.join(out_dir, R.cid(o.arm, o.seed) + ("__smoke_gate.yaml" if smoke else "__val_gate.yaml"))
	ry.dump(dict(cid=R.cid(o.arm, o.seed), artifact=path, smoke=smoke, units=units, episodes=eps, trained=trained,
	             empties=empties, **v), gate_path, default=float)
	log(f"-> {gate_path}")


if __name__ == "__main__":
	main()
