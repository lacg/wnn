"""CTRL-172 P2 (prereg §5.3): ranking preserved.

For a (rival, column) the gap per WNN seed is WNN_s − rival (a trained rival is seed-paired: s with s); the gap is
averaged over the seeds, and its interval is the paired cluster bootstrap over units with ONE resample shared by every
seed and both controllers. A pair is TESTED only when its home (H1) interval excludes 0; it FAILS only when the X1 gap
has the opposite sign AND its interval excludes 0; an opposite sign inside the interval is "not preserved, unresolved".
Descriptive below n = 10 seeds.
Columns: succ % on every task (primary), err ° and pos m on every task.
"""
from wnn.control_bench.crossflow.cluster_bootstrap import contrast_ci
from wnn.control_bench.crossflow.roster import REF

MIN_RANKED_N = 10


def columns(tasks: list) -> list:
	return [("succ", t) for t in tasks] + [("err", t) for t in tasks] + [("pos", t) for t in tasks]


def series_of(read, metric: str):
	return read.succ_series() if metric == "succ" else read.mean_series(metric)


def gap(store, cell: str, wnn: list, rival: tuple, col: tuple, key: tuple):
	"""(point, lo, hi, n_seeds) of mean_s (WNN_s − rival_s) on `cell`, or None when records are missing."""
	metric, task = col
	series, weights = [], []
	for s, k in wnn:
		rk = rival[1].get(s) if rival[1] else rival[0]
		w, r = store.load(cell, k, task), (store.load(cell, rk, task) if rk else None)
		if w is None or r is None:
			continue
		series += [series_of(w, metric), series_of(r, metric)]
		weights += [1.0, -1.0]
	n = len(series) // 2
	if n == 0:
		return None
	point, lo, hi, _ = contrast_ci(series, [x / n for x in weights], key)
	return point, lo, hi, n


def verdict(home, foreign) -> str:
	if home is None or foreign is None:
		return "incomplete"
	if home[1] <= 0.0 <= home[2]:
		return "reported (home gap unresolved; not tested)"
	if (foreign[0] > 0) == (home[0] > 0):
		return "preserved"
	excl = not (foreign[1] <= 0.0 <= foreign[2])
	return "FAIL (reversed, interval excludes 0)" if excl else "not preserved, unresolved"


def rivals(roster: dict) -> list:
	"""[(name, fixed id or None, {seed: id} or None)] in the prereg order: B88, PID, LQI, the MLP head, SF-PPO."""
	out = [(REF, REF, None)] if REF in roster["ref"] else []
	out += [(a, a, None) for a in ("pid", "lqi") if a in roster["rival"]]
	out += [(a, None, dict(p for p in seeds)) for a, seeds in roster["head"].items()]
	return out


def read(store, roster: dict, tasks: list) -> dict:
	wnn = [p for seeds in roster["wnn"].values() for p in seeds]
	rows = []
	for ri, (name, fixed, by_seed) in enumerate(rivals(roster)):
		for ci, col in enumerate(columns(tasks)):
			home = gap(store, "H1", wnn, (fixed, by_seed), col, (ri, ci, 0, 2))
			foreign = gap(store, "X1", wnn, (fixed, by_seed), col, (ri, ci, 1, 2))
			n = max(home[3] if home else 0, foreign[3] if foreign else 0)
			rows.append({"rival": name, "metric": col[0], "task": col[1], "home": home, "foreign": foreign, "n": n,
				"verdict": verdict(home, foreign), "descriptive": n < MIN_RANKED_N})
	return {"rows": rows}
