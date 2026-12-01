"""_GraftGridCore: the focused graft's (W, q) search pass on GenericGridSearch (IDS-86, design §3).

One pass ranks a candidate list (tie order) for one source genome. top_k = 1 and
population = 1, so the template makes no expansion variant and draws nothing. Every point's
"genome" is a GraftFoldGenomes (one genome per fold, each on its fold's TRAIN-only pool), its
metric the per-fold K-fold CV from Rust (mean + per-fold), its score the flow's calculator
behind the relative CV-FPR gate (ram_core). Evaluations are memoised by candidate, so a
coarse_fine fine pass never re-evaluates a coarse candidate.
"""

from __future__ import annotations

from typing import Callable

from wnn.ram.strategies.connectivity.generic_grid_search import GenericGridSearch
from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate
from wnn.ram.strategies.connectivity.graft_fold_genomes import GraftFoldGenomes

EVAL_CHUNK = 48  # candidates per Rust call (about one GA generation of E-size genomes)


class _GraftGridCore(GenericGridSearch):

	def __init__(self, candidates: list[GraftCandidate], make: Callable[[GraftCandidate], GraftFoldGenomes],
			evaluator, gate: Callable[[list], list], memo: dict, log: Callable[[str], None]):
		super().__init__(top_k=1, population_size=1, log=log)
		self._candidates = candidates
		self._make = make
		self._evaluator = evaluator
		self._gate = gate
		self._memo = memo
		self.ranked: list = []

	def _enumerate_points(self) -> list:
		return list(self._candidates)

	def _make_genome(self, point: GraftCandidate) -> GraftFoldGenomes:
		return self._memo[point][0] if point in self._memo else self._make(point)

	def _make_variant(self, point):
		raise AssertionError("the graft search makes no expansion variants (top_k = population = 1)")

	def _evaluate(self, genomes: list, is_expansion: bool) -> list:
		todo = [g for g in genomes if g.candidate not in self._memo]
		for i in range(0, len(todo), EVAL_CHUNK):
			chunk = todo[i:i + EVAL_CHUNK]
			for fold_set, cv in zip(chunk, self._evaluator.evaluate_per_fold_mean(chunk)):
				self._memo[fold_set.candidate] = (fold_set, cv)
			self._log(f"    [graft] evaluated {min(i + EVAL_CHUNK, len(todo))}/{len(todo)} new candidates")
		return [self._memo[g.candidate][1] for g in genomes]

	def _fitness(self, metrics: list) -> list:
		return self._gate(metrics)

	def _on_ranked(self, ranked: list) -> None:
		self.ranked = ranked
