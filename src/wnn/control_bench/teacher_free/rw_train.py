"""CTRL-147 arm R: train ONE teacher-free WNN (R-Q or R-B) by reward-modulated writes, paired with the base sN run.

  python -m wnn.control_bench.teacher_free.rw_train --arm rq|rb|r2q|r2b|r3q|r3b --seed N --iterations I [--n-ics K]
            [--threads T] [--eval-every E] [--eval-episodes V] [--episode-s S] [--kappa K] [--z-commit Z] [--min-iters M]
            [--diag-z D] [--diag-every N] [--bank-delta D] [--step-evidence reset|keep] [--heading-weight W] [--start-yaw-deg A] [--binary-credit window|bank] [--train-mix hold|base] [--out-dir DIR] [--dry-run]

Arms r2q / r2b are CTRL-147 arm R2 (docs/ctrl147_r2_prereg.md): evidence accumulates across iterations (kappa unused;
commit at |z| >= --z-commit after --min-iters visited iterations; split-half diagnostic every --diag-every). Every
knob left unset takes the ARM's default (RewardWriteConfig.for_arm), so the prereg's declared values are the defaults.
Arms r3q / r3b are CTRL-170 arm R3 (docs/ctrl170_prereg.md): R2's ledger with the antithetic BANK coin (--bank-delta,
raw decode units) instead of the cell coins, flown in the HOLD regime (run_setup.HOLD_ARMS); artifacts under ctrl170/.

Teacher-free by construction (--teacher none, the only value): the whole run executes inside TeacherFreeGuard (every
Python teacher entry point raises) and the Rust trainer flies under TEACHER_NONE (every teacher builder panics). The
run's world, architecture and ladder are run_setup's (the paired base run's argv + the arm's overrides; frozen base
shape; calibration regime `self`). SELECTION: the FINAL memory at --iterations — the declared budget (ruling D4: 2000;
the VAL feasibility gate: 300). Nothing here reads VAL or TEST.

LIGHT, LOW PRIORITY: run it under `nice -n 15` (the IDS worker keeps priority); --threads rayon workers (default 2).
Writes <out-dir>/ctrl147<arm>_s<N>.npz: meta (argv, base tag, config, history, learning curve), the thresholds, the
connections, the output cells — what val_gate.py scores (and, later, the TEST scorer).
"""
import argparse, dataclasses as dc, os, sys, time

from wnn.io import research_yaml as ry

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")
LOGS = "/Users/lacg/wnn/logs/controller"
DATA = f"{LOGS}/ctrl147/data"


def data_dir(arm: str) -> str:
	"""The arm's artifact directory (logs/controller/<story>/data)."""
	from wnn.control_bench.teacher_free.run_setup import story_of
	return f"{LOGS}/{story_of(arm)}/data"


# The trainer knobs settable from the command line (name, type); None = the arm's default.
KNOBS = (("n_ics", int), ("threads", int), ("eval_every", int), ("eval_episodes", int), ("episode_s", float),
         ("kappa", int), ("gamma", float), ("write_cap", float), ("z_commit", float), ("min_iters", int),
         ("diag_z", float), ("diag_every", int), ("bank_delta", float), ("step_evidence", str))


def log(msg):
	print(f"[ctrl147 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cid(arm: str, seed: int) -> str:
	from wnn.control_bench.teacher_free.run_setup import story_of
	return f"{story_of(arm)}{arm}_s{seed}"


def add_length_and_mass(ap) -> None:
	"""CTRL-184 / CTRL-186, heading arm only (heading_reward_config.py); val_gate passes them through."""
	ap.add_argument("--train-mass-jitter", type=float, default=None, help="heading arm only: TRAINING mass x (1 + U(-M, M)) (default: the paired run's own)")
	ap.add_argument("--patience", type=int, default=0, help="heading arm only: stop after this many checks of 500 it without a gain; --iterations is then a cap (0 = off)")
	ap.add_argument("--compare-at", type=int, default=None, help="heading arm only: also save the memory at this iteration, and do not stop before it")


def add_rate(ap) -> None:
	"""CTRL-185, heading arm only (heading_reward_config.py); val_gate passes them through."""
	from wnn.control_bench.teacher_free.finer_cuts import FINER_CUTS
	ap.add_argument("--rate-weight", type=float, default=0.0, help="heading arm only: the roll/pitch-rate term of the TRAINING reward; 0 = off")
	ap.add_argument("--rate-half", type=float, default=None, help="heading arm only: the roll/pitch rate (rad/s) where the rate term pays half (needed with --rate-weight)")
	ap.add_argument("--rate-against", choices=("rest", "path"), default="rest", help="with --rate-weight: the rate itself, or its distance from the rate the target path needs")
	ap.add_argument("--tilt-inputs", choices=("law", "level"), default="law", help="heading arm only (CTRL-188): the roll/pitch error inputs measured against the classical position law's tilt, or level flight")
	ap.add_argument("--alt-inputs", choices=("law", "plain"), default="law", help="heading arm only (CTRL-191): the altitude-error input with the classical altitude law's integral, or the plain error")
	ap.add_argument("--finer-cuts", choices=FINER_CUTS, default="none", help="heading arm only: tilt_heading (CTRL-198) = ten more cuts on the roll, pitch and heading error inputs, inside their wide gap near zero; position (CTRL-208) = ten more on each sideways position-error input, inside its wide gap; height (CTRL-212) = the height-error input's ten cuts moved to within 0.6 m; position_height = both; tilt_heading_position (CTRL-223) = tilt_heading, then position on it")
	ap.add_argument("--heading-half-deg", type=float, default=None, help="heading arm only (CTRL-194): the heading error (deg) where the heading term pays half (default: e^(-|heading|), half at 40)")


def add_drones_and_near(ap) -> None:
	"""CTRL-207 / CTRL-209 / CTRL-211 / CTRL-218 / CTRL-219 / CTRL-221, heading arm only (heading_reward_config.py); val_gate passes them through."""
	from wnn.control_bench.ordinary_day.cells import CONDITIONS
	from wnn.control_bench.teacher_free.nominal_hover import HOVER_COMMANDS
	from wnn.control_bench.teacher_free.sideways_sum import SIDEWAYS_SUMS
	ap.add_argument("--train-mass-range", type=float, nargs=2, metavar=("LO", "HI"), default=None, help="heading arm only (CTRL-207): TRAINING mass drawn evenly between LO and HI x the nominal mass; replaces --train-mass-jitter")
	ap.add_argument("--train-lag-range", type=float, nargs=2, metavar=("LO", "HI"), default=None, help="heading arm only (CTRL-207): TRAINING motor lag (s) drawn evenly per episode (default: the paired run's one lag)")
	ap.add_argument("--train-delay-ms", type=float, nargs=2, metavar=("LO", "HI"), default=None, help="heading arm only (CTRL-207): TRAINING command delay (ms, whole physics steps) drawn evenly per episode (default: none)")
	ap.add_argument("--train-lag-delay-trade", action="store_true", help="with both ranges (CTRL-207): slow motors only with short delays; the two at their high end together no controller flies")
	ap.add_argument("--near-weight", type=float, default=0.0, help="heading arm only (CTRL-209): the near-path term of the TRAINING reward; 0 = off")
	ap.add_argument("--near-half-m", type=float, default=None, help="heading arm only (CTRL-209): the distance to the path (m) where the near-path term pays half (needed with --near-weight)")
	ap.add_argument("--lean-weight", type=float, default=0.0, help="heading arm only (CTRL-227): the TRAINING reward's term for the lean the path needs; 0 = off")
	ap.add_argument("--lean-half-deg", type=float, default=None, help="heading arm only (CTRL-227): the angle off the path's lean (deg) where that term pays half (needed with --lean-weight)")
	ap.add_argument("--start-tilt-deg", type=float, default=None, help="heading arm only (CTRL-211): the tilted iterations' TRAINING episodes start with a roll and a pitch within +- this angle each (the others: the paired run's own +-30)")
	ap.add_argument("--start-tilt-every", type=int, default=None, help="with --start-tilt-deg: one iteration in this many flies the tilted starts")
	ap.add_argument("--hover-command", choices=HOVER_COMMANDS, default="varied", help="heading arm only (CTRL-218): the hover command the controller assumes: wrong by up to +-10 percent per flight and told to it as an input, or the nominal one in every flight and no such input")
	ap.add_argument("--ordinary-day", choices=tuple(CONDITIONS), default=None, help="heading arm only (CTRL-219): the TRAINING episodes fly these conditions (day = the ruled ones); needs --hover-command nominal and no other drone range")
	ap.add_argument("--sideways-sum", choices=SIDEWAYS_SUMS, default="none", help="heading arm only (CTRL-221): two more inputs, the running sum of the measured sideways position error (world x, world y); near = cuts for 5 s training flights, wide = for 15 s")


def drones_and_near(o) -> dict:
	"""Those flags as the config's fields."""
	pair = lambda v: None if v is None else tuple(float(x) for x in v)
	return dict(train_mass_range=pair(o.train_mass_range), train_lag_range=pair(o.train_lag_range), train_delay_ms=pair(o.train_delay_ms), train_lag_delay_trade=o.train_lag_delay_trade,
	            near_weight=o.near_weight, near_half_m=o.near_half_m, lean_weight=o.lean_weight, lean_half_deg=o.lean_half_deg, start_tilt_deg=o.start_tilt_deg, start_tilt_every=o.start_tilt_every,
	            hover_command=o.hover_command, ordinary_day=o.ordinary_day, sideways_sum=o.sideways_sum)


def drones_and_near_argv(o) -> list[str]:
	"""Those flags as given on a command line (val_gate hands them to this trainer)."""
	out = []
	for flag, v in (("--train-mass-range", o.train_mass_range), ("--train-lag-range", o.train_lag_range), ("--train-delay-ms", o.train_delay_ms)):
		out += [] if v is None else [flag, *(str(x) for x in v)]
	out += ["--train-lag-delay-trade"] if o.train_lag_delay_trade else []
	for flag, v in (("--near-weight", o.near_weight or None), ("--near-half-m", o.near_half_m), ("--lean-weight", o.lean_weight or None), ("--lean-half-deg", o.lean_half_deg), ("--start-tilt-deg", o.start_tilt_deg), ("--start-tilt-every", o.start_tilt_every),
	                ("--hover-command", None if o.hover_command == "varied" else o.hover_command), ("--ordinary-day", o.ordinary_day),
	                ("--sideways-sum", None if o.sideways_sum == "none" else o.sideways_sum)):
		out += [] if v is None else [flag, str(v)]
	return out


def parse(argv=None):
	from wnn.control.reward_write_config import ARMS
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--arm", choices=sorted(ARMS), required=True)
	ap.add_argument("--seed", type=int, required=True)
	ap.add_argument("--teacher", choices=["none"], default="none", help="CTRL-147: teacher-free (the only value)")
	ap.add_argument("--iterations", type=int, required=True, help="the DECLARED budget (R: D4 2000, VAL gate 300; R2: 20000 = its VAL gate)")
	for name, typ in KNOBS:
		ap.add_argument("--" + name.replace("_", "-"), type=typ, default=None, help="default: the arm's (RewardWriteConfig.for_arm)")
	ap.add_argument("--heading-weight", type=float, default=0.0, help="R3 only: the heading term of the TRAINING reward (heading_reward_config.py); 0 = off")
	ap.add_argument("--start-yaw-deg", type=float, default=None, help="heading arm only: TRAINING episodes start within +- this heading (default: the paired run's own, 5)")
	ap.add_argument("--binary-credit", choices=("window", "bank"), default="window", help="heading arm on BINARY only: the cells a decision credits")
	ap.add_argument("--train-mix", choices=("hold", "base"), default="hold", help="heading arm only: TRAINING episodes all holds, or the paired run's own mix of holds and figure-8s")
	add_length_and_mass(ap)
	add_rate(ap)
	add_drones_and_near(ap)
	ap.add_argument("--out-dir", default=None, help="default: logs/controller/<story>/data")
	ap.add_argument("--dry-run", action="store_true")
	return ap.parse_args(argv)


def config_of(o):
	"""The arm's config with every knob the command line set (unset knobs keep the arm's defaults)."""
	from wnn.control.reward_write_config import RewardWriteConfig
	over = {name: getattr(o, name) for name, _ in KNOBS if getattr(o, name, None) is not None}
	if o.heading_weight:
		from wnn.control_bench.teacher_free.heading_reward_config import HeadingRewardConfig
		return HeadingRewardConfig.for_arm(o.arm, iterations=o.iterations, seed=o.seed, heading_weight=o.heading_weight,
		                                  start_yaw_deg=o.start_yaw_deg, binary_credit=o.binary_credit,
		                                  train_mix=o.train_mix, train_mass_jitter=o.train_mass_jitter, patience=o.patience,
		                                  compare_at=o.compare_at, rate_weight=o.rate_weight, rate_half=o.rate_half,
		                                  rate_against=o.rate_against, tilt_inputs=o.tilt_inputs, alt_inputs=o.alt_inputs,
		                                  heading_half_deg=o.heading_half_deg, finer_cuts=o.finer_cuts, **drones_and_near(o), **over)
	if drones_and_near_argv(o):
		raise SystemExit("--train-mass-range / --train-lag-range / --train-delay-ms / --near-weight / --near-half-m / --lean-weight / --lean-half-deg / --start-tilt-deg / --start-tilt-every / --hover-command / --ordinary-day / --sideways-sum: the heading arm only (needs --heading-weight > 0)")
	if o.train_mass_jitter is not None or o.patience or o.compare_at is not None:
		raise SystemExit("--train-mass-jitter / --patience / --compare-at: the heading arm only (needs --heading-weight > 0)")
	if o.rate_weight or o.rate_half is not None or o.rate_against != "rest":
		raise SystemExit("--rate-weight / --rate-half / --rate-against: the heading arm only (needs --heading-weight > 0)")
	if o.tilt_inputs != "law":
		raise SystemExit("--tilt-inputs: the heading arm only (needs --heading-weight > 0)")
	if o.alt_inputs != "law":
		raise SystemExit("--alt-inputs: the heading arm only (needs --heading-weight > 0)")
	if o.finer_cuts != "none":
		raise SystemExit("--finer-cuts: the heading arm only (needs --heading-weight > 0)")
	if o.heading_half_deg is not None:
		raise SystemExit("--heading-half-deg: the heading arm only (needs --heading-weight > 0)")
	if o.start_yaw_deg is not None:
		raise SystemExit("--start-yaw-deg: the heading arm only (needs --heading-weight > 0)")
	if o.binary_credit != "window":
		raise SystemExit("--binary-credit: the heading arm only (needs --heading-weight > 0)")
	if o.train_mix != "hold":
		raise SystemExit("--train-mix: the heading arm only (needs --heading-weight > 0)")
	return RewardWriteConfig.for_arm(o.arm, iterations=o.iterations, seed=o.seed, **over)


def trainer_of(cfg):
	"""The trainer class of the config: the heading arm's, or R / R2 / R3's."""
	if getattr(cfg, "heading_weight", 0.0):
		from wnn.control_bench.teacher_free.heading_reward_trainer import HeadingRewardTrainer
		return HeadingRewardTrainer
	from wnn.control.reward_write_trainer import RewardWriteTrainer
	return RewardWriteTrainer


def save(path: str, run, cfg, trainer, c, train_s: float, budget: str | None = None) -> None:
	import numpy as np
	_, out = c.export_cells()
	sc, oc = run.genome.to_connections()
	meta = dict(cid=os.path.basename(path)[:-4], paired=run.tag, arm=run.arm, seed=run.seed, argv=run.argv,
	            drop_auto=list(getattr(run.a, "_drop_auto", ()) or ()), constant=list(run.constant), config=dc.asdict(cfg),
	            trained_iterations=len(trainer.history), train_s=round(train_s, 1), history=trainer.history, curve=trainer.curve,
	            selection=f"FINAL memory at the declared budget ({budget or f'{cfg.iterations} iterations'}; CTRL-110 rule)")
	np.savez_compressed(path, meta=ry.dumps(meta, default=float), thresholds=np.asarray(run.thresholds, dtype=np.float32),
	                    state_conns=np.asarray(sc, dtype=np.int64), output_conns=np.asarray(oc, dtype=np.int64),
	                    output_cells=np.asarray(out, dtype=np.int64).reshape(-1, 3))


def eps_tag(cfg) -> str:
	"""The exploration eps in one phrase: R / R2 its anneal, R3 n/a (the bank coin is its only noise)."""
	return f"eps {cfg.eps_start:g}->{cfg.eps_end:g}" if cfg.reads_eps else "eps n/a (R3 reads none)"


def rule_tag(cfg) -> str:
	"""The commit rule in one phrase: R's kappa, or R2's / R3's accumulated z test."""
	if cfg.perturb:
		head = f"heading weight {cfg.heading_weight:g} in the training reward; " if getattr(cfg, "heading_weight", 0.0) else ""
		if getattr(cfg, "heading_half_deg", None) is not None:
			head += f"heading term half at {cfg.heading_half_deg:g} deg; "
		if getattr(cfg, "rate_weight", 0.0):
			head += f"roll/pitch-rate weight {cfg.rate_weight:g}, half at {cfg.rate_half:g} rad/s{" from the rate the path needs" if cfg.rate_against == "path" else ""}; "
		if getattr(cfg, "start_yaw_deg", None) is not None:
			head += f"training starts within +-{cfg.start_yaw_deg:g} deg of heading; "
		if getattr(cfg, "binary_credit", "window") != "window":
			head += f"BINARY credit {cfg.binary_credit}; "
		if getattr(cfg, "train_mix", "hold") != "hold":
			head += "training on the paired run's mix of holds and figure-8s; "
		if getattr(cfg, "train_mass_jitter", None) is not None:
			head += f"training mass +-{100 * cfg.train_mass_jitter:g} %; "
		if getattr(cfg, "train_mass_range", None) is not None:
			head += "training mass x{:g} to x{:g}, drawn evenly; ".format(*cfg.train_mass_range)
		if getattr(cfg, "train_lag_range", None) is not None:
			head += "training motor lag {:g} to {:g} s; ".format(*cfg.train_lag_range)
		if getattr(cfg, "train_delay_ms", None) is not None:
			head += "training command delay {:g} to {:g} ms; ".format(*cfg.train_delay_ms)
		if getattr(cfg, "train_lag_delay_trade", False):
			head += "slow motors only with short delays; "
		if getattr(cfg, "near_weight", 0.0):
			head += f"near-path weight {cfg.near_weight:g}, half at {cfg.near_half_m:g} m; "
		if getattr(cfg, "lean_weight", 0.0):
			head += f"lean weight {cfg.lean_weight:g}, half at {cfg.lean_half_deg:g} deg off the lean the path needs; "
		if getattr(cfg, "start_tilt_deg", None) is not None:
			head += f"1 iteration in {cfg.start_tilt_every} starts within +-{cfg.start_tilt_deg:g} deg of roll and of pitch; "
		if getattr(cfg, "tilt_inputs", "law") != "law":
			head += "roll/pitch error inputs against level flight; "
		if getattr(cfg, "alt_inputs", "law") != "law":
			head += "plain altitude-error input, no integral; "
		if getattr(cfg, "finer_cuts", "none") != "none":
			head += {"tilt_heading": "ten more cuts on the roll, pitch and heading error inputs; ", "position": "ten more cuts on each sideways position-error input; ",
			         "height": "the height-error input's ten cuts within 0.6 m; ",
			         "position_height": "ten more cuts on each sideways position-error input, the height-error input's ten cuts within 0.6 m; ",
			         "tilt_heading_position": "ten more cuts on the roll, pitch and heading error inputs and on each sideways position-error input; ",
			         "tilt_heading_position_rate": "ten more cuts on the roll, pitch and heading error inputs, on each sideways position-error input and on the roll and pitch turn rates; "}[cfg.finer_cuts]
		if getattr(cfg, "hover_command", "varied") != "varied":
			head += "the nominal hover command in every flight, not an input; "
		if getattr(cfg, "ordinary_day", None) is not None:
			head += f"training on the ordinary day ({cfg.ordinary_day}); "
		if getattr(cfg, "sideways_sum", "none") != "none":
			head += f"the running sum of the measured sideways position error as two more inputs, {cfg.sideways_sum} cuts; "
		if getattr(cfg, "patience", 0):
			head += f"patience {cfg.patience} checks of 500 it at {cfg.patience_gain_pct:g} % more return; "
		return (head + f"R3 bank coin +-{cfg.bank_delta:g} (raw decode), greedy cells, step evidence {cfg.step_evidence}; accumulate: |S|/sqrt(Q) >= {cfg.z_commit:g} "
		        f"after >= {cfg.min_iters} visited it, cap by |z|, split-half every {cfg.diag_every} (|z_half| >= {cfg.diag_z:g})")
	if cfg.accumulate:
		return (f"R2 accumulate: |S|/sqrt(Q) >= {cfg.z_commit:g} after >= {cfg.min_iters} visited it, cap by |z|, "
		        f"split-half every {cfg.diag_every} (|z_half| >= {cfg.diag_z:g})")
	return f"kappa {cfg.kappa}"


def train(o, log=log):
	"""Set up, train, save. Returns (run, controller, trainer, path)."""
	from wnn.control.teacher_free_guard import TeacherFreeGuard
	from wnn.control_bench.teacher_free import run_setup as S
	cfg = config_of(o)
	with TeacherFreeGuard() as guard:
		run = S.setup(o.arm, o.seed, log=log, hold=False if getattr(cfg, "train_mix", "hold") == "base" else None,
		              tilt_inputs=getattr(cfg, "tilt_inputs", "law"), alt_inputs=getattr(cfg, "alt_inputs", "law"),
		              finer_cuts=getattr(cfg, "finer_cuts", "none"), hover_command=getattr(cfg, "hover_command", "varied"), sideways_sum=getattr(cfg, "sideways_sum", "none"))
		if getattr(cfg, "train_mass_jitter", None) is not None:
			run.ec0 = dc.replace(run.ec0, train_mass_jitter=float(cfg.train_mass_jitter))   # after setup: the ladder does not move
		if getattr(cfg, "train_lag_range", None) is not None:
			run.ec0 = dc.replace(run.ec0, train_motor_lag_range=cfg.train_lag_range)
		if getattr(cfg, "train_delay_ms", None) is not None:
			run.ec0 = dc.replace(run.ec0, train_latency_ms=cfg.train_delay_ms)
		if getattr(cfg, "ordinary_day", None) is not None:
			from wnn.control_bench.ordinary_day.cells import CONDITIONS
			run.ec0 = dc.replace(CONDITIONS[cfg.ordinary_day].trained(run.ec0), teacher_privileged=False, teacher_drop_infeasible=False)   # nothing here has a teacher
		c = S.build(run)
		packed = S.train_evaluator(run).packed_train_config()
		tr = trainer_of(cfg)(c, packed, cfg, log=log)
		log(f"{cid(o.arm, o.seed)}: paired {run.tag} | {run.spec.memory_mode} + antagonist | "
		    f"{run.spec.num_motors * run.spec.levels_per_motor} output neurons x {run.spec.output_bits_per_neuron} bits, sn 0 "
		    f"(frozen base shape, fresh RF connections, seed {run.seeds.train}) | ladder: calibration regime self | "
		    f"{cfg.iterations} it x {cfg.n_ics} ICs x 2 twins x {cfg.episode_s:g} s | {eps_tag(cfg)} | "
		    f"{rule_tag(cfg)} | write cap {100 * cfg.write_cap:g}% | gamma {cfg.gamma:g} | threads {cfg.threads} | teacher none")
		if o.dry_run:
			log("dry run: nothing trained")
			return run, c, tr, None
		out_dir = o.out_dir or data_dir(o.arm)
		os.makedirs(out_dir, exist_ok=True)
		path, t0 = os.path.join(out_dir, cid(o.arm, o.seed) + ".npz"), time.time()
		if getattr(cfg, "compare_at", None):
			at = f"{path[:-4]}__it{cfg.compare_at}.npz"
			tr.on_compare = lambda: save(at, run, cfg, tr, c, time.time() - t0, budget=f"{cfg.compare_at} iterations")
		tr.train()
		train_s, done = time.time() - t0, len(tr.history)
		if guard.calls:
			sys.exit(f"CTRL-147: teacher paths were called: {guard.calls}")
	save(path, run, cfg, tr, c, train_s, budget=f"{done} iterations" if done != int(cfg.iterations) else None)
	log(f"{cid(o.arm, o.seed)}: trained {train_s / 60:.1f} min ({train_s / max(done, 1):.1f} s/it); "
	    f"{len(c.export_cells()[1])} output cells -> {path}")
	return run, c, tr, path


def main():
	train(parse())


if __name__ == "__main__":
	main()
