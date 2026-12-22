"""The PUBLISHED controller every TEST scorer flies (WNN-7 dedupe: the same prefix was copied into score_cell,
long_score, track, allin_pos, hold_trace, sat_probe and the CTRL-96 helpers, identical call for call).

REPORT-ONLY. No training, no selection: the WNN is the published winner (<runs>/<tag>_winner.yaml.gz) with its
thermometer thresholds fitted on the NOMINAL plant (the train-seed fit the run itself used), so a stressed cell never
re-quantizes the inputs; only the plant the episodes fly is stressed.
"""
import contextlib
import os
from dataclasses import dataclass

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.registry import controller_ids as ids
from wnn.control_bench.registry.run_log import run_args
from wnn.control_bench.scoring import stress_cells as C
from wnn.control_bench.scoring.gates import die

UNITS = list(range(99990101, 99990136))   # the 35 CF2.1 TEST units


@dataclass
class PublishedController:
	tag: str
	txt: str        # the run's .out text
	a: object       # its parsed phased_ga args (ctbr resolved)
	ec0: object     # its NOMINAL EpisodeConfig (as flown)
	spec: object    # the winner's spec
	genome: object  # the winner genome
	thr: object     # thresholds fitted on the NOMINAL 2 s config, unit 1, the run's train seed


def load_run(controller):
	"""(tag, text, args, nominal EpisodeConfig) of a WNN controller's run (a rival reads the reference run's)."""
	from wnn.control import phased_ga as P
	tag = ids.wnn_tag(controller if ids.is_wnn(controller) else "wnn_s1")
	txt, a, ec0 = run_args(tag)
	P._resolve_ctbr(a, ec0)
	if [int(u) for u in a.test_seeds] != UNITS:
		die(f"{tag}: test seeds are not the 35 TEST units")
	return tag, txt, a, ec0


def load_published(controller) -> PublishedController:
	from wnn.control.phased_ga import _ctl_load
	tag, txt, a, ec0 = load_run(controller)
	pay = _ctl_load(str(BenchPaths.from_env().winner(tag)))
	return PublishedController(tag, txt, a, ec0, pay["spec"], pay["best_genome"], train_thresholds(a, ec0, pay["spec"]))


def train_thresholds(a, ec0, spec):
	"""The address function a scored genome of this run reads: the NOMINAL 2 s fit on `spec`, the run's train seed."""
	from wnn.control.phased_ga import _test_thresholds
	from wnn.seeds import resolve_seed_set
	seeds = resolve_seed_set(base=a.base_seed, run_index=0, train=a.train_seed, test=a.test_seed, val=a.val_seed)
	return _test_thresholds(a, ec0, spec, UNITS[0], seeds.train, use_score=True)


def load_candidate(controller, spec, genome) -> PublishedController:
	"""A NON-published genome of the same run (a stage-select candidate from its stage checkpoint) under the same
	thresholds rule as load_published: the train-seed fit on the candidate's own spec (CTRL-116 #0 (c))."""
	tag, txt, a, ec0 = load_run(controller)
	return PublishedController(tag, txt, a, ec0, spec, genome, train_thresholds(a, ec0, spec))



# CTRL-173 (controller ABI 114/115): the WNN scorer per device. Both carry the same sinks and produce the SAME bytes
# (rows, episode tail, axis split, track-fail, literature, tracking sink) — device_identity.py checks it.
SCORER = {"cpu": "score_controllers_cpu", "gpu": "score_controllers_metal"}
EVAL_MODE = {"cpu": "0", "gpu": "1"}


def bench_device():
	"""The device the standard scorers (long_score / track) fly WNN and MLP rows on: WNN_BENCH_DEVICE, "cpu" unless set."""
	device = os.environ.get("WNN_BENCH_DEVICE") or "cpu"
	if device not in SCORER:
		raise ValueError(f"WNN_BENCH_DEVICE must be one of {sorted(SCORER)}, got {device!r}")
	return device


@contextlib.contextmanager
def scoring_device(device):
	"""Score on `device` ("cpu" | "gpu") inside the block: yields the wnn.control._accel scorer name the evaluator
	will call, with WNN_CONTROLLER_GPU_EVAL set for it (restored after). unit_evaluator(gpu=device == "gpu")."""
	old = os.environ.get("WNN_CONTROLLER_GPU_EVAL")
	os.environ["WNN_CONTROLLER_GPU_EVAL"] = EVAL_MODE[device]
	try:
		yield SCORER[device]
	finally:
		if old is None:
			os.environ.pop("WNN_CONTROLLER_GPU_EVAL", None)
		else:
			os.environ["WNN_CONTROLLER_GPU_EVAL"] = old

def pool_episodes(a, cell):
	"""Episodes DRAWN per unit: the floor's pool on a floored cell, else the run's TEST count."""
	return C.FLOOR_POOL if C.floor_of(cell) is not None else int(a.test_episodes)


def unit_evaluator(pc: PublishedController, spec, ec, unit, cell, gpu=False):
	"""The production evaluator of ONE TEST unit (one train worker), drawing the cell's pool. gpu (CTRL-173): score on
	Metal (also needs WNN_CONTROLLER_GPU_EVAL != 0); the default is the CPU scorer the published caches used."""
	from wnn.control.phased_ga import _rg_config
	from wnn.control.evaluator import ControllerEvaluator
	a = pc.a
	return ControllerEvaluator(spec, num_eval_episodes=pool_episodes(a, cell), seed=unit, episode_config=ec,
	                           thresholds=pc.thr, rg_config=_rg_config(a, ec, unit), max_train_workers=1,
	                           num_eval_folds=a.num_eval_folds, max_eval_workers_gpu=gpu)
