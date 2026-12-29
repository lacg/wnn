"""CTRL-84 driver: DAgger-train the MLP baseline for ONE (size, seed), select its hyperparameters on
the VAL units, and save the selected head for the TEST scorer. Prereg: docs/ctrl84_mlp_baseline_prereg.md.

  python -m wnn.control_bench.rivals.mlp_trainer --arm a|b|c --seed N [--pair P] [--hp all|i,j] [--dry-run] [--rounds R --episodes E --folds K]
                  [--val-units U] [--val-episodes V] [--device auto|mps|cpu] [--out-dir DIR]

CTRL-108 --pair P (mlp_ids.PAIRS, e.g. tr = the mocap tracking base l2bnmp_mocap_tr): the SAME driver paired with
that base arm's sN run instead of l2bnm sN — its argv / EpisodeConfig verbatim (position sensor, tracking reference
and rows, training conditions recorded by mlp_ids.pair_train_conditions, never edited), its arms (PAIRS[P]['arms']),
id mlp<P><arm>_s<N>, out-dir PAIRS[P]['data']. VAL selection is unchanged: the run's 20 VAL units under the run's own
config (for a tracking run: its VAL figure, as the WNN's stage-select). Without --pair: the CTRL-84 behaviour.

Pairing: the MLP for seed N trains under the l2bnm sN run's OWN argv (parsed from its .out header;
l2bnm = l2b + --anchor-mass nominal = the base, reverted by Luiz 28/11): the same EpisodeConfig (cf21,
L4C weather, nominal-mass anchor, specific-force IMU, rotor drag) and NO training spread (l2bnm flew
none: training, search, VAL and TEST all fly the preset wear +-20 % and lag 0.20 s);
mlp_ids.check_base_train refuses a parse with any training range set. The trainer evaluator is built
train_spread=True as phased_ga's search evaluator (a no-op with no range set: byte-identical calls).
The same trainer config (ControllerEvaluator.packed_train_config: mpcof teacher, rounds x episodes,
tilt curriculum 8->30 deg, gate off, checkpoint rule), the same CRN training fold seeds
(train_seed*100 + k, k < 5, accumulated) and the same feature layout (the winner's spec). No GA.
Per pre-declared HP config: train, then score on the run's 20 VAL units (the stage-select units,
same evaluator construction as TEST). Selection (lexicographic, VAL only): fewest fails, then lowest
mean err, then lowest steady. The TEST units are never touched here — run_mlp.sh scores the selected
head once on all-in (scoring/allin.py, PRIMARY) and once on nom (scoring/cell_score.py, reference).

Writes (out-dir, default mlp_ids.DATA): mlp<arm>_s<N>__hp<i>.npz per config, mlp<arm>_s<N>.npz = the
selected head, mlp<arm>_s<N>__val.yaml = the VAL table + selection + timings.

CTRL-110 (controller ABI 84) --pair trsf: the SimpleFlight rival. Its arms (mlp_ids.arm_spec) carry the head KIND
(elu+ln), the observation (sf / sf28 / sfpure, controller/mlp_obs.rs) and the action-change weight (0.4); the
same driver, folds, HP grid and VAL rule. The heads are CPU-scored (the Metal kernel refuses them) and their VAL /
TEST tables carry the preview tail (mlp_payload.with_preview_tail).
"""
import argparse, itertools, math, os, time

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")  # CPU scorer (the GPU belongs to the IDS worker)
import numpy as np

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.registry import controller_ids as ids
from wnn.control_bench.registry import mlp_ids as M
from wnn.control_bench.registry import run_log as T
from wnn.control_bench.rivals import day_plant
from wnn.io import research_yaml as ry

# Pre-declared HP grid (docs/ctrl84_mlp_baseline_prereg.md §HP grid). Index = config id.
GRID_LR = (1e-3, 3e-4)
GRID_EPOCHS = (4, 16)
GRID_WD = (0.0, 1e-4)
HP_GRID = tuple(dict(lr=lr, epochs=ep, weight_decay=wd) for lr, ep, wd in itertools.product(GRID_LR, GRID_EPOCHS, GRID_WD))
BATCH = 1024
ACT = "relu"  # the CTRL-84 / CTRL-108 arms' kind (mlp_ids.arm_spec default); CTRL-110 arms carry their own


def log(msg):
	print(f"[ctrl84 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_pair(seed: int, base_arm: str = M.BASE_ARM):
	"""(tag, args, ec0, spec, seeds) of the paired <base_arm> sN run (default l2bnm, CTRL-84)."""
	from wnn.control import phased_ga as P
	from wnn.seeds import resolve_seed_set
	tag = ids.wnn_tag(f"{base_arm}_s{seed}")
	_, a, ec0 = T.run_args(tag)
	P._resolve_ctbr(a, ec0)
	seeds = resolve_seed_set(base=a.base_seed, run_index=0, train=a.train_seed, test=a.test_seed, val=a.val_seed)
	spec = P._ctl_load(str(BenchPaths.from_env().winner(tag)))["spec"]
	return tag, a, ec0, spec, seeds


def thresholds_for(a, ec0, spec, seeds):
	from wnn.control.phased_ga import _test_thresholds
	# The WNN's published address function (train-seed fit); the head never reads it, the controller
	# constructor needs one — the same one the paired WNN is scored with.
	return _test_thresholds(a, ec0, spec, 99990101, seeds.train, use_score=True)


def train_evaluator(a, ec0, spec, seeds, thr, day=None):
	"""`day` (CTRL-219): the conditions of the training flights; None = the paired run's own."""
	from wnn.control.evaluator import ControllerEvaluator
	from wnn.control.phased_ga import _rg_config
	ec0 = day_plant.training_config(ec0, day)
	ev = ControllerEvaluator(spec, num_eval_episodes=a.eval_episodes, seed=seeds.train, episode_config=ec0,
	                           thresholds=thr, rg_config=_rg_config(a, ec0, seeds.train), max_train_workers=1,
	                           num_eval_folds=a.num_eval_folds, score_crn=True, max_eval_workers_gpu=False,
	                           train_spread=True)  # the WNN's SEARCH evaluator construction (phased_ga, CTRL-87)
	return day_plant.armed(ev, day)


# U columns (score_units): 0 unit, 1 stable, 2 err, 3 steady, 4 pos, 5 alt, 6 pos_hold, 7 fails, then (CTRL-110)
# 8 track-fail (episodes lost: diverged or > 1 m from the reference — controller/track_fail.rs), 9-11 the err split
# roll / pitch / yaw (deg, controller/axis_split.rs: decomposes column 2).
U_TRACK_FAIL, U_AXES = 8, slice(9, 12)


class ScorerTap:
	"""CTRL-110: arm the CPU scorer's measurement-only outputs (fail_out = track-fail, axis_out = the per-axis err
	split) on every call made inside the `with` block. The rows are unchanged by them (pinned in cargo:
	ctrl110_track_fail_tests, ctrl56_axis_split_tests), so the scored metrics are the untapped call's."""
	def __init__(self, extra: "dict | None" = None):
		self.extra = extra or {}

	def __enter__(self):
		import wnn.control._accel as A
		self.A, self.real, self.fail, self.axes = A, A.score_controllers_cpu, [], []

		def tapped(*aa, **kk):
			return self.real(*aa, **{**kk, **self.extra, "fail_out": self.fail, "axis_out": self.axes})
		A.score_controllers_cpu = tapped
		return self

	def __exit__(self, *exc):
		self.A.score_controllers_cpu = self.real

	def one(self) -> tuple:
		"""(lost, [roll, pitch, yaw] err deg) of the single controller scored in one call."""
		if len(self.fail) != 2 or len(self.axes) != 14:
			raise RuntimeError(f"ScorerTap: expected one scorer call on one controller, got fail {len(self.fail)} axes {len(self.axes)}")
		return self.fail[0], [math.degrees(v) for v in self.axes[:3]]


def score_units(a, ec0, spec, thr, payload, units, episodes, day=None):
	"""Per unit [unit, stable, err, steady, pos, alt, pos_hold, fails, track_fail, err_roll, err_pitch, err_yaw] —
	the TEST evaluator construction (scoring/cell_score.py score_wnn) on these units. `day` (CTRL-219): the conditions the VAL flights fly."""
	from wnn.control.evaluator import ControllerEvaluator
	from wnn.control.phased_ga import _rg_config
	from wnn.control.mlp_payload import with_preview_tail
	ec0 = day_plant.val_config(ec0, day)
	ec0 = with_preview_tail(ec0, payload)   # CTRL-110: a preview head's VAL tables carry its tail
	U = []
	for unit in units:
		ev = ControllerEvaluator(spec, num_eval_episodes=episodes, seed=unit, episode_config=ec0, thresholds=thr,
		                         rg_config=_rg_config(a, ec0, unit), max_train_workers=1, num_eval_folds=a.num_eval_folds,
		                         max_eval_workers_gpu=False)
		with ScorerTap(day_plant.scorer_kwargs(day)) as tap:
			m = ev.score_mlp([payload])[0]
		lost, axes = tap.one()
		st = float(m.stable_rate)
		U.append([unit, st, m.mean_attitude_error_deg, m.mean_steady_error_deg, m.mean_position_error_m,
		          m.mean_altitude_error_m, m.mean_position_hold_m, round((1 - st) * episodes), lost, *axes])
	return np.array(U, dtype=float)


def obs_dim(spec, obs: str) -> int:
	"""The head's input width for observation `obs` on this spec — Rust's (WnnController.mlp_obs_width), never
	re-derived. "feat" = the feature count (CTRL-84 / CTRL-108)."""
	if obs == "feat":
		return int(spec.num_features())
	from wnn.control._accel import WnnController
	return int(WnnController.mlp_obs_width(obs, int(spec.num_features()), int(spec.num_motors)))


def summary(U):
	m = U.mean(0)
	return dict(stable=100 * m[1], err=m[2], steady=m[3], pos=m[4], alt=m[5], fails=int(U[:, 7].sum()), units=len(U),
	            track_fail=int(U[:, U_TRACK_FAIL].sum()), err_roll=m[9], err_pitch=m[10], err_yaw=m[11])


def select(rows):
	"""Pre-declared VAL rule: fewest fails, then lowest err, then lowest steady."""
	return min(rows, key=lambda r: (r["val"]["fails"], r["val"]["err"], r["val"]["steady"]))["hp"]


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--arm", choices=sorted(set(M.ARMS) | {a for P in M.PAIRS.values() for a in P["arms"]}), required=True)
	ap.add_argument("--seed", type=int, choices=M.all_seeds(), required=True)
	ap.add_argument("--pair", choices=sorted(M.PAIRS), default=None, help="CTRL-108: pair with mlp_ids.PAIRS[P]['base_arm'] (default: l2bnm, CTRL-84)")
	ap.add_argument("--hp", default="all", help="'all' or comma-separated HP_GRID indices")
	ap.add_argument("--dry-run", action="store_true", help="resolve the pair, print the plan, train/score nothing")
	ap.add_argument("--rounds", type=int, default=None, help="SMOKE ONLY: override the trainer's rounds")
	ap.add_argument("--episodes", type=int, default=None, help="SMOKE ONLY: override episodes per round")
	ap.add_argument("--folds", type=int, default=None, help="SMOKE ONLY: train on the first K fold seeds")
	ap.add_argument("--val-units", type=int, default=None, help="SMOKE ONLY: score the first U val units")
	ap.add_argument("--val-episodes", type=int, default=None, help="SMOKE ONLY: episodes per val unit")
	ap.add_argument("--device", default="auto")
	ap.add_argument("--out-dir", default=None, help="default mlp_ids.DATA (CTRL-84) / PAIRS[P]['data'] (--pair P)")
	o = ap.parse_args()
	pair = M.PAIRS[o.pair] if o.pair else None
	arms = pair["arms"] if pair else M.ARMS
	if o.arm not in arms:
		ap.error(f"--arm {o.arm}: not an arm of {o.pair or 'CTRL-84'} ({sorted(arms)})")
	if o.seed not in (M.arm_seeds(pair, o.arm) if pair else M.SEEDS):
		ap.error(f"--seed {o.seed}: not a seed of {o.pair or 'CTRL-84'} {o.arm} (CTRL-167: the paper set has its own)")
	o.out_dir = o.out_dir or (pair["data"] if pair else M.DATA)
	base_arm = pair["base_arm"] if pair else M.BASE_ARM
	smoke = any(v is not None for v in (o.rounds, o.episodes, o.folds, o.val_units, o.val_episodes))
	hps = list(range(len(HP_GRID))) if o.hp == "all" else [int(i) for i in o.hp.split(",")]
	cid = f"mlp{o.pair or ''}{o.arm}_s{o.seed}"
	from wnn.control.mlp_payload import param_count, layer_norm
	tag, a, ec0, spec, seeds = load_pair(o.seed, base_arm)
	spread = M.pair_train_conditions(o.pair, ec0) if pair else M.check_base_train(ec0)
	day = pair.get("ordinary_day") if pair else None
	val_units = T.val_units(tag)
	K = int(a.num_eval_folds)
	fold_seeds = [seeds.train * 100 + k for k in range(K)][: (o.folds or K)]
	units = val_units[: (o.val_units or len(val_units))]
	v_eps = int(o.val_episodes or a.test_episodes)
	arm = M.arm_spec(arms, o.arm)
	if arm["method"] != "dagger":
		ap.error(f"--arm {o.arm} is a {arm['method']} arm: train it with python -m wnn.control_bench.rivals.ppo_trainer")
	hidden, kind, obs, smooth = arm["hidden"], arm["kind"], arm["obs"], arm["smooth"]
	nf = obs_dim(spec, obs)
	log(f"{cid}: paired WNN {tag} | obs {obs} = {nf} inputs -> {hidden} -> {spec.num_motors} ({kind}"
	    f"{f', action-change weight {smooth:g}' if smooth else ''}) = "
	    f"{param_count(nf, hidden, spec.num_motors, layer_norm(kind))} params | train folds {fold_seeds} | "
	    f"VAL {len(units)} units {units[0]}..{units[-1]} x {v_eps} eps | HP {hps} of {len(HP_GRID)}"
	    + (" | SMOKE (shrunk; not a cohort result)" if smoke else ""))
	log(f"  training conditions (= {base_arm}): anchor {spread['anchor_mass']} | training spread {spread['spread']} | "
	    f"train/VAL/TEST plant wear +-{float(ec0.disturbance.motor_asym_mag):.2f}, lag {float(ec0.motor_lag_s):.2f} s")
	if pair:
		log(f"  paired run's own argv (verbatim): pos sensor {spread['pos_sensor']} | track {spread['track']}")
	if day:
		log(f"  the flights are the ordinary day's ({day}), in training and on VAL (rivals/day_plant.py)")
	if o.dry_run:
		for i in hps:
			log(f"  hp{i}: {HP_GRID[i]} batch {BATCH}")
		log("dry run: nothing trained or scored")
		return
	from wnn.control.mlp_dagger import MlpDaggerTrainer
	from wnn.control.mlp_fitter import MlpFitConfig
	os.makedirs(o.out_dir, exist_ok=True)
	thr = thresholds_for(a, ec0, spec, seeds)
	ev = train_evaluator(a, ec0, spec, seeds, thr, day)
	rows = []
	for i in hps:
		hp = HP_GRID[i]
		t0 = time.time()
		fc = MlpFitConfig(hidden=hidden, activation=kind, lr=hp["lr"], epochs=hp["epochs"], weight_decay=hp["weight_decay"],
		                  batch_size=BATCH, seed=o.seed * 1000 + i, device=o.device, obs=obs, smooth_lambda=smooth)
		tr = MlpDaggerTrainer(ev, fc, num_rounds=o.rounds, episodes_per_round=o.episodes)
		payload, stats, fitter = tr.train(fold_seeds, log=log)
		t_train = time.time() - t0
		payload.meta.update(dict(cid=cid, hp=i, paired=tag, smoke=smoke, cost=payload.cost(), **({"ordinary_day": day} if day else {})))
		payload.save(os.path.join(o.out_dir, f"{cid}__hp{i}.npz"))
		t1 = time.time()
		U = score_units(a, ec0, spec, thr, payload, units, v_eps, day)
		val = summary(U)
		rows.append(dict(hp=i, cfg=hp, val=val, train_s=round(t_train, 1), val_s=round(time.time() - t1, 1),
		                 records=fitter.n_records, fit_log=fitter.fit_log[-3:], folds=stats))
		log(f"  hp{i} {hp}: VAL stable {val['stable']:.2f} err {val['err']:.3f} steady {val['steady']:.3f} "
		    f"pos {val['pos']:.4f} fails {val['fails']}/{len(units) * v_eps} | train {t_train:.0f}s val {rows[-1]['val_s']:.0f}s")
	best = select(rows)
	from wnn.control.mlp_payload import MlpPayload
	sel = MlpPayload.load(os.path.join(o.out_dir, f"{cid}__hp{best}.npz"))
	sel.meta["selected_on"] = "VAL: fewest fails, then err, then steady"
	sel.save(os.path.join(o.out_dir, f"{cid}.npz"))
	ry.dump(dict(cid=cid, paired=tag, val_units=units, val_episodes=v_eps, smoke=smoke, selected=best, rows=rows,
	             grid=HP_GRID), os.path.join(o.out_dir, f"{cid}__val.yaml"), default=float)
	log(f"{cid}: selected hp{best} {HP_GRID[best]} on VAL -> {os.path.join(o.out_dir, cid + '.npz')}")


if __name__ == "__main__":
	main()
