"""CTRL-96 adversarial audit helpers (REPORT-ONLY, VAL units). Reuses the wnn.control_bench scorers; no src edits."""
import os
os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.registry import mlp_ids as M  # noqa: F401
from wnn.control_bench.rivals import mlp_trainer as B
from wnn.control_bench.scoring import stress_cells as C  # noqa: F401


def load(seed):
	"""(tag, a, ec0, spec, seeds, thr, genome) of the paired l2bnm sN run."""
	from wnn.control.phased_ga import _ctl_load
	tag, a, ec0, spec, seeds = B.load_pair(seed)
	thr = B.thresholds_for(a, ec0, spec, seeds)
	genome = _ctl_load(str(BenchPaths.from_env().winner(tag)))["best_genome"]
	return tag, a, ec0, spec, seeds, thr, genome
