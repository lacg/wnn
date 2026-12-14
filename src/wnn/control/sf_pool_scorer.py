"""WNN-15 a2: the SimpleFlight return of a controller population on an evaluator's CRN pool.

`SfPoolScorer(ev).score(controllers)` runs the evaluator's OWN during-search scoring (`_score_fitness`: every one
of its K CRN pools, Rust scorer = score_controllers_metal on the GPU or score_controllers_cpu, the paired run's
plant / weather / references / training spread) with the scorers' measurement-only SimpleFlight sink armed
(`sf_out=`, FC_SF_REWARD(15), ABI 91), and returns per controller the mean SimpleFlight return per episode over all
pools (THE RETURN RULE, sf_reward.rs). The sink is attached by wrapping the two scorer attributes of
`wnn.control._accel` for the duration of the call (the evaluator resolves them at call time) and keyed by controller
identity, so any batching / chunking / grouping inside the evaluator is fine.
"""

from __future__ import annotations

SCORERS = ("score_controllers_metal", "score_controllers_cpu")


class SfPoolScorer:
	def __init__(self, evaluator):
		self.ev = evaluator

	def score(self, controllers: list) -> list:
		import wnn.control._accel as A
		sums = {id(c): [0.0, 0.0] for c in controllers}
		real = {n: getattr(A, n) for n in SCORERS}

		def tap(name):
			def scorer(cs, *aa, **kk):
				sink = []
				out = real[name](cs, *aa, **{**kk, "sf_out": sink})
				if len(sink) != 3 * len(cs):
					raise RuntimeError(f"SfPoolScorer: {name} returned {len(sink)} sf floats for {len(cs)} controllers")
				for i, c in enumerate(cs):
					acc = sums[id(c)]
					acc[0] += float(sink[3 * i])
					acc[1] += float(sink[3 * i + 2])
				return out
			return scorer

		try:
			for n in SCORERS:
				setattr(A, n, tap(n))
			self.ev._ensure_ga_ready()
			self.ev._advance_fold()
			self.ev._score_fitness(list(controllers), [("memory_ga",)] * len(controllers))
		finally:
			for n, f in real.items():
				setattr(A, n, f)
		out = []
		for c in controllers:
			ret, eps = sums[id(c)]
			if eps <= 0:
				raise RuntimeError("SfPoolScorer: a controller was never scored (no sf episodes)")
			out.append(ret / eps)
		return out


__all__ = ["SfPoolScorer"]
