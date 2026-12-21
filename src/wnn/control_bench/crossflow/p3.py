"""CTRL-172 P3 (prereg §5.4): no new failure mode, from the fixed crash taxonomy (crash_classes.py).

A class is NEW for a controller when in X1 it holds >= 1 % of the episodes AND >= 10 episodes (a seeded arm: the mean
count over its seeds) against 0 in H1. A new class that B88 or PID also shows in X1 (the same thresholds) is a plant
or bridge property: reported, not a P3 fail for the WNN. P3 FAILS iff the WNN arm has a new class neither B88 nor PID
shows. Read per task; the overall verdict FAILS if any task fails.
"""
from wnn.control_bench.crossflow import crash_classes as CC

SHARE = 0.01
MIN_EPISODES = 10
ANCHORS = ("mpcofB88", "pid")


def arm_counts(store, cell: str, ids: list, task: str):
	"""(mean count per class over the arm's ids, episodes per id) or None when no record exists."""
	reads = [r for r in (store.load(cell, k, task) for k in ids) if r is not None]
	if not reads:
		return None
	counts = [r.crash_counts() for r in reads]
	return {c: sum(x[c] for x in counts) / len(counts) for c in CC.CLASSES}, reads[0].episodes()


def shows(x) -> set:
	"""Classes held by >= SHARE of the episodes and >= MIN_EPISODES in X1."""
	if x is None:
		return set()
	counts, n = x
	return {c for c in CC.CLASSES if c != "none" and counts[c] >= MIN_EPISODES and counts[c] >= SHARE * n}


def arm_task(store, ids: list, task: str) -> dict:
	h, x = arm_counts(store, "H1", ids, task), arm_counts(store, "X1", ids, task)
	new = {c for c in shows(x) if h is not None and h[0][c] == 0}
	return {"H1": None if h is None else h[0], "X1": None if x is None else x[0], "new": sorted(new),
		"complete": h is not None and x is not None}


def read(store, roster: dict, tasks: list) -> dict:
	arms = {a: [k for _, k in seeds] for by in roster.values() for a, seeds in by.items()}
	out = {"tasks": {}}
	for task in tasks:
		per = {a: arm_task(store, ids, task) for a, ids in arms.items()}
		anchor = set().union(*(shows(arm_counts(store, "X1", [k], task)) for k in ANCHORS if k in arms))
		for a, v in per.items():
			v["attributed"] = sorted(set(v["new"]) & anchor)
			v["unexplained"] = sorted(set(v["new"]) - anchor)
		wnn = [per[a] for a in roster["wnn"]]
		fail = any(v["unexplained"] for v in wnn)
		done = wnn and all(v["complete"] for v in wnn)
		out["tasks"][task] = {"arms": per, "verdict": "FAIL" if fail else ("PASS" if done else "incomplete")}
	vs = [v["verdict"] for v in out["tasks"].values()]
	out["p3"] = "FAIL" if "FAIL" in vs else ("PASS" if vs and all(v == "PASS" for v in vs) else "incomplete")
	return out
