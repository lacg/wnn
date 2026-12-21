"""CTRL-170 route 1: train ONE teacher-free WNN by rollout policy improvement (RPI-Q or RPI-B), paired with the base sN run.

  python -m wnn.control_bench.teacher_free.rpi_train --arm rpiq|rpib --seed N --rounds R [--points P] [--delta D]
            [--hold W] [--horizon H] [--draws K] [--dead-band E] [--write-all-banks] [--vote-share T] [--threads T]
            [--eval-episodes V] [--episode-s S] [--out-dir DIR] [--dry-run]

Every knob left unset takes the ARM's default (RolloutImprovementConfig.for_arm), so the prereg's declared values
(docs/ctrl170_prereg.md) are the defaults. Teacher-free by construction (--teacher none, the only value): the whole run
executes inside TeacherFreeGuard, and the Rust round builds no teacher (its regime is TEACHER_NONE, every teacher builder
panics). World, architecture and ladder are run_setup's in the HOLD regime (every TRAIN episode a hold). SELECTION: the
FINAL memory at --rounds. Nothing here reads VAL or TEST.

LIGHT, LOW PRIORITY: run under `nice -n 15` (the IDS worker keeps priority); --threads rayon workers (default 2).
Writes <out-dir>/ctrl170<arm>_s<N>.npz (rw_train.save: meta, thresholds, connections, output cells) — what val_gate.py
scores with --gate hold.
"""
import argparse, os, sys, time

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")

KNOBS = (("points", int), ("delta", float), ("hold", int), ("horizon", int), ("draws", int), ("dead_band", float),
         ("vote_share", float), ("threads", int), ("eval_episodes", int), ("episode_s", float))


def parse(argv=None):
	from wnn.control.rollout_improvement_config import ARMS
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--arm", choices=sorted(ARMS), required=True)
	ap.add_argument("--seed", type=int, required=True)
	ap.add_argument("--teacher", choices=["none"], default="none", help="teacher-free (the only value)")
	ap.add_argument("--rounds", type=int, required=True, help="the DECLARED budget (prereg: 20)")
	for name, typ in KNOBS:
		ap.add_argument("--" + name.replace("_", "-"), type=typ, default=None, help="default: the arm's (RolloutImprovementConfig.for_arm)")
	ap.add_argument("--write-all-banks", action="store_true", default=None, help="also write the other banks toward their current decode")
	ap.add_argument("--out-dir", default=None, help="default: logs/controller/ctrl170/data")
	ap.add_argument("--dry-run", action="store_true")
	return ap.parse_args(argv)


def config_of(o):
	from wnn.control.rollout_improvement_config import RolloutImprovementConfig
	over = {name: getattr(o, name) for name, _ in KNOBS if getattr(o, name, None) is not None}
	if o.write_all_banks:
		over["write_all_banks"] = True
	return RolloutImprovementConfig.for_arm(o.arm, rounds=o.rounds, seed=o.seed, **over)


def train(o, log=None):
	"""Set up, train, save. Returns (run, controller, trainer, path)."""
	from wnn.control.rollout_improvement_trainer import RolloutImprovementTrainer
	from wnn.control.teacher_free_guard import TeacherFreeGuard
	from wnn.control_bench.teacher_free import run_setup as S
	from wnn.control_bench.teacher_free import rw_train as R
	log = log or R.log
	cfg = config_of(o)
	with TeacherFreeGuard() as guard:
		run = S.setup(o.arm, o.seed, log=log)
		c = S.build(run)
		packed = S.train_evaluator(run).packed_train_config()
		tr = RolloutImprovementTrainer(c, packed, cfg, log=log)
		writer = f"vote round {cfg.vote_share:g}" if cfg.vote_share is not None else "the mode's nudge"
		log(f"{R.cid(o.arm, o.seed)}: paired {run.tag} | HOLD regime | {run.spec.memory_mode} + antagonist | "
		    f"{run.spec.num_motors * run.spec.levels_per_motor} output neurons x {run.spec.output_bits_per_neuron} bits, sn 0 | "
		    f"{cfg.rounds} rounds x {cfg.points} branch points | delta {cfg.delta:g} hold {cfg.hold} horizon {cfg.horizon} "
		    f"draws {cfg.draws} dead band {cfg.dead_band:g} | HOLD SWITCH to W = H if acceptance < {100 * cfg.switch_acceptance:g}% "
		    f"over rounds 1..{cfg.switch_after} | banks written: {'all' if cfg.write_all_banks else 'the branched'} | "
		    f"writer: {writer} | threads {cfg.threads} | teacher none")
		if o.dry_run:
			log("dry run: nothing trained")
			return run, c, tr, None
		t0 = time.time()
		tr.train()
		train_s = time.time() - t0
		if guard.calls:
			sys.exit(f"CTRL-170: teacher paths were called: {guard.calls}")
	out_dir = o.out_dir or R.data_dir(o.arm)
	os.makedirs(out_dir, exist_ok=True)
	path = os.path.join(out_dir, R.cid(o.arm, o.seed) + ".npz")
	R.save(path, run, cfg, tr, c, train_s, budget=f"{cfg.rounds} rounds")
	log(f"{R.cid(o.arm, o.seed)}: trained {train_s / 60:.1f} min; {len(c.export_cells()[1])} output cells -> {path}")
	return run, c, tr, path


def main():
	train(parse())


if __name__ == "__main__":
	main()
