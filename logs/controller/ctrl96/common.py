"""CTRL-96 adversarial audit helpers (REPORT-ONLY, VAL units). Reuses the ctrl83/ctrl84/ctrl93 scorers; no src edits."""
import dataclasses as dc, os, sys, math
os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.dirname(HERE)
sys.path.insert(0, "/Users/lacg/wnn/scripts")
for d in ("ctrl83", "ctrl84", "ctrl93", "ctrl80"):
	sys.path.insert(0, os.path.join(LOGS, d))
import numpy as np
import score_cell as S
import cells as C
import mlp_ids as M
import mlp_baseline as B


def load(seed):
	"""(tag, a, ec0, spec, seeds, thr, genome) of the paired l2bnm sN run."""
	from wnn.control.phased_ga import _ctl_load
	tag, a, ec0, spec, seeds = B.load_pair(seed)
	thr = B.thresholds_for(a, ec0, spec, seeds)
	genome = _ctl_load(f"/Users/lacg/wnn/logs/controller/ctrl48/{tag}_winner.yaml.gz")["best_genome"]
	return tag, a, ec0, spec, seeds, thr, genome
