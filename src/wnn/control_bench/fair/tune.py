"""CTRL-204: tune one fair rival on the CTRL-88 tuning drones (docs/ctrl204_fair_pid_prereg.md). Tuning numbers, never reported.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.fair.tune --controller pid|geometric|mpcof|pidabp --out FILE.yaml [--workers 2] [--cell day]

160 candidates on the first SCREEN_UNITS drones (64 space-filling, then three rounds of 32 around the best three so far, narrower each
round; a stopped run continues after its last finished batch), then the best FINALISTS on all 20 drones x 100 flights; the lowest score there wins.
CTRL-220: the finalists then fly once more with no sideways integral (stage "without"), so the row with and without it is chosen the same way. pidabp has one
gain, that integral: a grid with 0 in it, straight on all 20 drones."""
import argparse, os, time
from multiprocessing import get_context

import numpy as np

from wnn.control_bench.fair import flights as F
from wnn.control_bench.fair import search_space as S
from wnn.io import research_yaml as ry

VAL_UNITS = tuple(range(1761778187, 1761778207))   # CTRL-88's tuning drones; TEST is 99990101..135
SCREEN_UNITS, FINALISTS = 5, 16
FILL, ROUNDS, PER_ROUND, PARENTS = 64, (0.15, 0.08, 0.04), 32, 3
SEED = 204
# Candidate 0 of each form: the shipped cascade gains / the hand-set guesses the build was checked with.
START = {
	"pid": dict(xy_omega=1.0, xy_zeta=1.0, xy_ki=0.0, lead_s=0.15, rate_ff=0.0, z_omega=2.0, att_kp=1.0, att_ki=1.0, yaw_kp=1.0, rate_gain=1.0),
	"moment": dict(xy_omega=2.0, xy_zeta=1.0, xy_ki=0.1, lead_s=0.15, rate_ff=0.0, z_omega=2.0, att_omega=25.0, att_zeta=0.8, att_ki=0.3, yaw_omega=10.0),
	"rate": dict(xy_omega=2.0, xy_zeta=1.0, xy_ki=0.1, lead_s=0.15, rate_ff=0.0, z_omega=2.0, att_omega=8.0, att_ki=0.1, yaw_omega=5.0, rate_gain=1.0),
	"mpcof": dict(model_lag_s=0.25, att_weight=100.0, rate_weight=0.125, observer_gain=0.02, xy_ki=0.0),   # CTRL-88's choice
}


def record(form: str, values: dict, result: tuple, stage: str) -> dict:
	return dict(stage=stage, form=form, values={k: round(float(v), 5) for k, v in values.items()}, score=float(result[0]),
		tasks={t: {k: float(v) for k, v in s.items()} for t, s in result[1].items()})


def best_of(log: list, with_sum: "bool | None" = None) -> dict:
	"""The choice of a finished tuning, on all tuning drones: the lowest score. with_sum True = the search's own choice (its integral gain may still be 0),
	False = the best without the integral, None = the lower of the two."""
	last = [r for r in log if r["stage"] in ("final", "without")]
	if with_sum is not None:
		last = [r for r in last if (r["stage"] == "final" if with_sum else r["values"][S.SUM] == 0.0)]
	return min(last, key=lambda r: r["score"])


class Tuning:
	"""One controller's search: the candidates so far, best first on demand."""
	def __init__(self, pool, controller: str, out: str, cell: str = "all"):
		self.cell = cell
		self.pool, self.forms, self.out, self.log, self.t0 = pool, S.CONTROLLERS[controller], out, [], time.time()
		self.controller, self.rng = controller, np.random.default_rng(SEED)
		self.saved = self.finished(out)

	def finished(self, out: str) -> list:
		"""A stopped run's finished batches."""
		if not ry.exists(out):
			return []
		d = ry.load(out)
		if d.get("cell", "all") != self.cell:
			raise SystemExit(f"tune: {out} was flown on {d.get('cell', 'all')}, not on {self.cell}")
		return d["candidates"]

	def fly(self, cands: list, units: list, stage: str) -> list:
		rows = self.flown_before(cands, stage) or self.flown_now(cands, units, stage)
		self.log += rows
		best = min(rows, key=lambda r: r["score"])
		print(f"[tune {self.controller}] {stage}: {len(rows)} candidates, best {best['score']:.4f} {best['form']} {best['values']} "
			f"{ {t: (round(s['succ'], 2), round(s['pos'], 4)) for t, s in best['tasks'].items()} } | {time.time() - self.t0:.0f} s", flush=True)
		if len(self.log) > len(self.saved):   # a replay must not shorten the file
			self.save()
		return rows

	def flown_now(self, cands: list, units: list, stage: str) -> list:
		return [record(f, v, r, stage) for (f, v), r in zip(cands, F.evaluate(self.pool, [S.recipe(f, v) for f, v in cands], units, self.cell))]

	def flown_before(self, cands: list, stage: str) -> list:
		"""The batch as saved, [] when it was not flown; the search is deterministic, so other candidates mean another search: refused."""
		rows = [r for r in self.saved if r["stage"] == stage]
		want = [(f, record(f, v, (0.0, {}), stage)["values"]) for f, v in cands]
		if rows and [(r["form"], r["values"]) for r in rows] != want:
			raise SystemExit(f"tune: {self.out} holds another {stage}: remove it to start over")
		return rows

	def save(self):
		ry.dump(dict(split="tuning drones (never reported)", controller=self.controller, units=list(VAL_UNITS), screen_units=SCREEN_UNITS, **({} if self.cell == "all" else {"cell": self.cell}), candidates=self.log), self.out)

	def first(self) -> list:
		each = FILL // len(self.forms)
		return [c for f in self.forms for c in [(f, START[f])] + [(f, v) for v in S.fill(f, each - 1)]]

	def around_best(self, spread: float) -> list:
		top = sorted(self.log, key=lambda r: r["score"])[:PARENTS]
		share = [PER_ROUND - (PARENTS - 1) * (PER_ROUND // PARENTS)] + [PER_ROUND // PARENTS] * (PARENTS - 1)
		return [(r["form"], v) for r, n in zip(top, share) for v in S.near(r["form"], r["values"], n, spread, self.rng)]

	def run(self) -> dict:
		if self.controller in S.GRID:
			self.fly([(self.controller, v) for v in S.grid(self.controller)], list(VAL_UNITS), "final")
			return best_of(self.log)
		screen = list(VAL_UNITS[:SCREEN_UNITS])
		self.fly(self.first(), screen, "fill")
		for i, spread in enumerate(ROUNDS):
			self.fly(self.around_best(spread), screen, f"round {i + 1}")
		top = sorted(self.log, key=lambda r: r["score"])[:FINALISTS]
		finalists = [(r["form"], r["values"]) for r in top]
		self.fly(finalists, list(VAL_UNITS), "final")
		self.fly(S.without_sum(finalists), list(VAL_UNITS), "without")
		return best_of(self.log)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--controller", choices=tuple(S.CONTROLLERS), required=True)
	ap.add_argument("--out", required=True)
	ap.add_argument("--workers", type=int, default=2)
	ap.add_argument("--cell", choices=("all", "day"), default="all", help="the flight conditions; day = CTRL-219's")
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("tune: set ALLIN_POS_SENSOR=mocap (the standard read)")
	with get_context("spawn").Pool(o.workers) as pool:
		run = Tuning(pool, o.controller, o.out, o.cell)
		best = run.run()
	for name, with_sum in (("with the sideways integral", True), ("without it", False)):
		b = best_of(run.log, with_sum)
		print(f"[tune {o.controller}] {name}: {b['score']:.4f} {b['form']} {b['values']}", flush=True)
	print(f"[tune {o.controller}] CHOSEN {best}", flush=True)


if __name__ == "__main__":
	main()
