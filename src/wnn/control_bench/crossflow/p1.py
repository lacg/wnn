"""CTRL-172 P1 (prereg §5.1) and its T/W subset (§5.2): the per-seed paired DiD against B88.

  DiD(s, t) = [succ_WNN,s(X1) − succ_WNN,s(H1)] − [succ_B88(X1) − succ_B88(H1)]        (pp, the common TEST units)
  per seed: the paired cluster bootstrap over units (cluster_bootstrap.contrast_ci); across seeds LB_t = mean −
  t(0.95, n−1)·SD/√n; PASS(t) iff LB_t > −δ; P1 = PASS on every task (intersection-union, no correction).
  The sign count (DiD ≥ −δ) is reported beside it (the pilot's n = 5 read: ≥ 4 of 5).
The subset keeps the episodes whose foreign T/W ≥ the floor, the SAME episodes in all four series; the mask is taken
from the X1 records and must be identical across every series (T/W is controller-independent, prereg §6.2).
"""
import numpy as np

from wnn.control_bench.crossflow.cluster_bootstrap import contrast_ci, lower_bound
from wnn.control_bench.crossflow.missing_episode_field import MissingEpisodeField
from wnn.control_bench.crossflow.roster import REF

DELTA = 1.0
WEIGHTS = (1.0, -1.0, -1.0, 1.0)


def task_masks(reads: list, floor: float) -> dict:
	"""unit -> the T/W >= floor mask, identical across every read (else ValueError)."""
	ref = reads[0].tw_by_unit()
	for r in reads[1:]:
		for u, tw in r.tw_by_unit().items():
			if u in ref and not np.array_equal(ref[u], tw):
				raise ValueError(f"foreign T/W differs between controllers on unit {u}: the subset would not be paired")
	return {u: tw >= floor for u, tw in ref.items()}


def seed_did(store, k: str, task: str, key: tuple, floor) -> dict:
	"""One seed's DiD with its bootstrap CI (None fields when a record is missing)."""
	reads = [store.load(c, x, task) for x, c in ((k, "X1"), (k, "H1"), (REF, "X1"), (REF, "H1"))]
	if any(r is None for r in reads):
		return {"controller": k, "did": None, "why": "records missing"}
	masks = None if floor is None else task_masks(reads, floor)
	try:
		series = [r.succ_series(masks) for r in reads]
	except MissingEpisodeField as e:
		return {"controller": k, "did": None, "why": str(e)}
	did, lo, hi, nu = contrast_ci(series, list(WEIGHTS), key)
	kept = None if masks is None else int(sum(int(m.sum()) for m in masks.values()))
	return {"controller": k, "did": did, "lo": lo, "hi": hi, "units": nu, "episodes_kept": kept}


def task_verdict(per_seed: list, delta: float) -> dict:
	lb = lower_bound([p["did"] for p in per_seed])
	dids = [p["did"] for p in per_seed if p["did"] is not None]
	verdict = "n/a" if lb["lb"] is None else ("PASS" if lb["lb"] > -delta else "FAIL")
	return {**lb, "verdict": verdict, "sign_ok": sum(1 for d in dids if d >= -delta), "sign_n": len(dids)}


def read(store, wnn: list, tasks: list, delta: float = DELTA, floor=None) -> dict:
	"""wnn = [(seed, id), ..]; floor None = the primary read, else the §5.2 subset."""
	out = {"delta": delta, "floor": floor, "tasks": {}}
	for ti, task in enumerate(tasks):
		per = [seed_did(store, k, task, (s, ti, 0 if floor is None else 1), floor) for s, k in wnn]
		out["tasks"][task] = {"seeds": per, **task_verdict(per, delta)}
	verdicts = [v["verdict"] for v in out["tasks"].values()]
	out["p1"] = "FAIL" if "FAIL" in verdicts else ("PASS" if verdicts and all(v == "PASS" for v in verdicts) else "incomplete")
	return out


def reading(primary: str, subset: str) -> str:
	"""§5.2's fixed interpretation rule."""
	if primary == "PASS":
		return "the claim holds"
	if primary == "FAIL" and subset == "PASS":
		return "the loss sits in the extrapolated T/W region (outside the training support); NOT a pass"
	if primary == "FAIL" and subset == "FAIL":
		return "a simulator-transfer finding"
	return "incomplete (a read is not complete)"
