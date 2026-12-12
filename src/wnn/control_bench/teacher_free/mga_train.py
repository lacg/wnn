"""CTRL-147 arm G (WNN-15 a2): evolve ONE teacher-free WNN memory (G-Q or G-B) by GA-Memory v2, paired with the base sN run.

  python -m wnn.control_bench.teacher_free.mga_train --arm gq|gb --seed N --generations G [--population P]
            [--eval-episodes E] [--grow-every N] [--capture-episodes C] [--device gpu|cpu] [--threads T]
            [--out-dir DIR] [--dry-run]

Teacher-free by construction (--teacher none, the only value): the run executes inside TeacherFreeGuard (every Python
teacher entry point raises) and every Rust flight is a StudentFlight under TEACHER_NONE. The world, architecture and
ladder are run_setup's (the paired base run's argv + the arm's overrides; frozen base shape, ruling D3; calibration
regime `self`, D2) — the SAME connections and ladder as arm R of the same seed. Fitness = the mean SimpleFlight return
per episode (D6) on the paired run's CRN search pool (5 pools x --eval-episodes, the TRAIN seed, the training spread)
on the Metal rollout scorer. SELECTION: the best genome of the FINAL generation (--generations = the declared budget,
D4: 400). Nothing here reads VAL or TEST.

LOW PRIORITY: run it under `nice -n 15` (the IDS worker keeps priority); --threads rayon workers (default 2).
Writes <out-dir>/ctrl147<arm>_s<N>.npz in arm R's artifact format (meta, thresholds, connections, output cells), so
val_gate.py (and later the TEST scorer) reads it unchanged.
"""
import argparse, contextlib, dataclasses as dc, os, sys, time

from wnn.io import research_yaml as ry

DATA = "/Users/lacg/wnn/logs/controller/ctrl147/data"
REFLY_SEED_OFFSET = 7_919        # the re-flight pool: a disjoint TRAIN seed (never VAL / TEST units)


def log(msg):
	print(f"[ctrl147g {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cid(arm: str, seed: int) -> str:
	return f"ctrl147{arm}_s{seed}"


def parse(argv=None):
	from wnn.control.memory_ga_config import ARMS, MemoryGAConfig
	d = MemoryGAConfig()
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--arm", choices=sorted(ARMS), required=True)
	ap.add_argument("--seed", type=int, required=True)
	ap.add_argument("--teacher", choices=["none"], default="none", help="CTRL-147: teacher-free (the only value)")
	ap.add_argument("--generations", type=int, required=True, help="the DECLARED budget (D4: 400)")
	for name, typ in (("population", int), ("elites", int), ("eval_episodes", int), ("refly_episodes", int), ("grow_every", int),
	                  ("capture_episodes", int), ("k_init", float), ("max_cells", int), ("threads", int)):
		ap.add_argument("--" + name.replace("_", "-"), type=typ, default=getattr(d, name))
	ap.add_argument("--device", choices=["gpu", "cpu"], default=d.device)
	ap.add_argument("--out-dir", default=DATA)
	ap.add_argument("--dry-run", action="store_true")
	return ap.parse_args(argv)


def config_of(o):
	from wnn.control.memory_ga_config import MemoryGAConfig
	return MemoryGAConfig(arm=o.arm, generations=o.generations, population=o.population, elites=o.elites,
	                      eval_episodes=o.eval_episodes, refly_episodes=o.refly_episodes, grow_every=o.grow_every,
	                      capture_episodes=o.capture_episodes, k_init=o.k_init, max_cells=o.max_cells, device=o.device,
	                      threads=o.threads, seed=o.seed)


@contextlib.contextmanager
def scoring_device(device: str):
	"""The evaluator reads its device from WNN_CONTROLLER_GPU_EVAL at construction (eval_mode_from_env)."""
	old = os.environ.get("WNN_CONTROLLER_GPU_EVAL")
	os.environ["WNN_CONTROLLER_GPU_EVAL"] = "1" if device == "gpu" else "0"
	try:
		yield
	finally:
		if old is None:
			os.environ.pop("WNN_CONTROLLER_GPU_EVAL", None)
		else:
			os.environ["WNN_CONTROLLER_GPU_EVAL"] = old


def pool_evaluator(run, cfg, seed: int, episodes: int):
	"""The paired run's SEARCH-pool construction (run_setup.train_evaluator) at G's pool size and device."""
	from wnn.control.evaluator import ControllerEvaluator
	from wnn.control.phased_ga import _rg_config
	a, ec0 = run.a, run.ec0
	with scoring_device(cfg.device):
		return ControllerEvaluator(run.spec, num_eval_episodes=int(episodes), seed=int(seed), episode_config=ec0,
		                           thresholds=run.thresholds, rg_config=_rg_config(a, ec0, int(seed)), max_train_workers=1,
		                           num_eval_folds=a.num_eval_folds, score_crn=True, max_eval_workers_gpu=cfg.device == "gpu",
		                           train_spread=True)


def save(path: str, run, cfg, trainer, pop, train_s: float) -> None:
	import numpy as np
	b = trainer.best_index()
	n, a, v = pop.export(b)
	sc, oc = run.genome.to_connections()
	meta = dict(cid=os.path.basename(path)[:-4], paired=run.tag, arm=run.arm, seed=run.seed, argv=run.argv, trainer="ga_memory_v2",
	            drop_auto=list(getattr(run.a, "_drop_auto", ()) or ()), constant=list(run.constant), config=dc.asdict(cfg),
	            train_s=round(train_s, 1), history=trainer.history, diagnostics=trainer.diagnostics, best_genome=b,
	            universe=int(pop.universe_len), num_eval_folds=int(run.a.num_eval_folds),
	            selection=f"best genome of the FINAL generation ({cfg.generations}) by its TRAIN search-pool fitness (D4)")
	# PyO3 hands a Vec<u8> back as `bytes`.
	vals = np.frombuffer(bytes(v), dtype=np.uint8).astype(np.int64)
	cells = np.stack([np.asarray(n, dtype=np.int64), np.asarray(a, dtype=np.uint64).astype(np.int64), vals], axis=1) if len(n) else np.zeros((0, 3), dtype=np.int64)
	np.savez_compressed(path, meta=ry.dumps(meta, default=float), thresholds=np.asarray(run.thresholds, dtype=np.float32),
	                    state_conns=np.asarray(sc, dtype=np.int64), output_conns=np.asarray(oc, dtype=np.int64), output_cells=cells)


def train(o, log=log):
	"""Set up, evolve, save. Returns (run, population, trainer, path)."""
	from wnn.control import _accel as ra
	from wnn.control.memory_ga_trainer import MemoryGATrainer
	from wnn.control.sf_pool_scorer import SfPoolScorer
	from wnn.control.teacher_free_guard import TeacherFreeGuard
	from wnn.control_bench.teacher_free import run_setup as S
	cfg = config_of(o)
	with TeacherFreeGuard() as guard:
		run = S.setup(o.arm, o.seed, log=log)
		c = S.build(run)
		packed = S.train_evaluator(run).packed_train_config()
		steps = int(run.ec0.steps_per_episode)
		train_seed = int(run.seeds.train)
		search = SfPoolScorer(pool_evaluator(run, cfg, train_seed, cfg.eval_episodes))
		refly = SfPoolScorer(pool_evaluator(run, cfg, train_seed + REFLY_SEED_OFFSET, cfg.refly_episodes))
		log(f"{cid(o.arm, o.seed)}: paired {run.tag} | {run.spec.memory_mode} + antagonist | "
		    f"{run.spec.num_motors * run.spec.levels_per_motor} output neurons x {run.spec.output_bits_per_neuron} bits, sn 0 "
		    f"(frozen base shape, fresh RF connections, seed {train_seed}) | ladder: calibration regime self | "
		    f"{cfg.generations} gens x pop {cfg.population} (elites {cfg.elites}) | fitness: SF return on {run.a.num_eval_folds} CRN pools "
		    f"x {cfg.eval_episodes} eps x {steps} steps ({cfg.device}) | k0 {cfg.k_init:g} (1/5 rule) | grow every {cfg.grow_every} gens "
		    f"(elites x {cfg.capture_episodes} fresh TRAIN eps) | max cells {cfg.max_cells} | threads {cfg.threads} | teacher none")
		if o.dry_run:
			log("dry run: nothing evolved")
			return run, None, None, None
		t0 = time.time()
		pop = ra.MemoryGaPopulation(c, packed, int(cfg.seed) * 1_000_003 + train_seed, population=cfg.population, elites=cfg.elites,
		                            tournament=cfg.tournament, crossover_p=cfg.crossover_p, k_init=cfg.k_init, k_min=cfg.k_min,
		                            k_max=cfg.k_max, one_fifth=cfg.one_fifth, seed_random=cfg.seed_random, max_cells=cfg.max_cells,
		                            keep_rounds=cfg.keep_rounds, capture_episodes=cfg.capture_episodes, episode_steps=steps,
		                            threads=cfg.threads)
		log(f"U0: {pop.universe_len} cells (EMPTY + {cfg.seed_random} random-cell genomes, student-driven) in {time.time() - t0:.0f} s; "
		    f"unwritten cell = {pop.unwritten}")
		tr = MemoryGATrainer(pop, search, refly, cfg, log=log)
		tr.train()
		train_s = time.time() - t0
		if guard.calls:
			sys.exit(f"CTRL-147: teacher paths were called: {guard.calls}")
	os.makedirs(o.out_dir, exist_ok=True)
	path = os.path.join(o.out_dir, cid(o.arm, o.seed) + ".npz")
	save(path, run, cfg, tr, pop, train_s)
	log(f"{cid(o.arm, o.seed)}: evolved {train_s / 60:.1f} min ({train_s / cfg.generations:.1f} s/gen); best genome "
	    f"{tr.best_index()} writes {len(pop.export(tr.best_index())[0])} cells -> {path}")
	return run, pop, tr, path


def main():
	train(parse())


if __name__ == "__main__":
	main()
