"""WNN-15 a2 / CTRL-147 arm G: the GA-Memory v2 trainer — Python orchestrates, Rust holds the genomes and varies them.

Per generation: the pending genomes of ram_controller.MemoryGaPopulation (ram_core::learn::MemoryGa) come back as
controllers, `SfPoolScorer` scores them on the paired run's CRN search pool (the Metal rollout scorer with the
SimpleFlight sink), `tell` hands the returns back and `breed` makes the next generation (elites carried with their
fitness: the pool is fixed and growth is behaviour-neutral). Every `grow_every` generations `grow_round` flies the
elites on fresh TRAIN draws with the student-driven recorder and grows the universe.

LEARNING-SIGNAL DIAGNOSTICS (asked for after the CTRL-147 R failure diagnosis, so a gate FAIL is interpretable):
  * per generation (Rust, MemoryGaStats): success = offspring that beat their better parent, mutation survival =
    the share of the generation's mutated cells carried by offspring that became elites, k (the 1/5 rule);
  * at every growth round and at the end: the best genome RE-FLOWN on a fresh TRAIN pool (`refly`: an evaluator of
    the same construction on a disjoint train seed) next to its search-pool fitness, and the all-unwritten genome on
    both pools — the gap between search fitness and re-flight is the selection-on-noise share of the "progress".

The deployed memory = the best genome of the FINAL generation by its search-pool fitness (D4: declared budget, no
VAL, no checkpoint picking).
"""

from __future__ import annotations

import time

from .memory_ga_config import MemoryGAConfig


class MemoryGATrainer:
	def __init__(self, population, scorer, refly_scorer, config: MemoryGAConfig, log=print):
		self.pop, self.scorer, self.refly_scorer, self.config, self.log = population, scorer, refly_scorer, config, log
		self.history: list = []
		self.diagnostics: list = []
		self.empty_fitness = None

	def _cancelled(self) -> bool:
		from wnn.control import _accel as ra
		return bool(ra.is_cancelled())

	def score_pending(self) -> int:
		idx = list(self.pop.pending())
		if not idx:
			return 0
		fit = self.scorer.score(self.pop.controllers(idx))
		if self._cancelled():
			raise RuntimeError("GA-Memory v2: cancel flag set during a score — refusing a degenerate generation")
		self.pop.tell(idx, fit)
		return len(idx)

	def best_index(self) -> int:
		"""The best SCORED genome (right after breed the offspring are unscored; the carried elites are not)."""
		fit = self.pop.fitness()
		return max((i for i, f in enumerate(fit) if f is not None), key=lambda i: (fit[i], -i))

	def diagnose(self, gen: int) -> dict:
		"""The best genome (and the all-unwritten one) on the search pool vs re-flown on a fresh TRAIN pool."""
		b = self.best_index()
		fit = self.pop.fitness()
		re = self.refly_scorer.score(self.pop.controllers([b]))[0]
		row = dict(gen=gen, best=b, search=float(fit[b]), refly=float(re), universe=int(self.pop.universe_len),
		           empty_search=self.empty_fitness[0], empty_refly=self.empty_fitness[1])
		row["search_gain"] = row["search"] - row["empty_search"]
		row["refly_gain"] = row["refly"] - row["empty_refly"]
		self.diagnostics.append(row)
		self.log(f"[mga] diag gen {gen}: best genome {b} search {row['search']:.2f} (+{row['search_gain']:.2f} vs EMPTY) | "
		         f"re-flown fresh TRAIN {row['refly']:.2f} (+{row['refly_gain']:.2f} vs EMPTY) | U {row['universe']}")
		return row

	def _empty_baseline(self) -> None:
		"""Genome 0 of the seeded population is the all-unwritten one: its search fitness and re-flight."""
		fit = self.pop.fitness()[0]
		re = self.refly_scorer.score(self.pop.controllers([0]))[0]
		self.empty_fitness = (float(fit), float(re))
		self.log(f"[mga] EMPTY genome: search {fit:.2f} | re-flown fresh TRAIN {re:.2f}")

	def generation(self, gen: int) -> dict:
		t0 = time.time()
		n = self.score_pending()
		ts = time.time() - t0
		row = dict(gen=gen, scored=n, score_s=ts)
		if gen == 0:
			self._empty_baseline()
		if gen < int(self.config.generations) - 1:
			row.update(dict(self.pop.breed()))
		else:
			fit = self.pop.fitness()
			b = self.best_index()
			row.update(dict(best=float(fit[b]), best_index=b, mean=sum(fit) / len(fit), universe=int(self.pop.universe_len),
			                best_written=len(self.pop.export(b)[0])))
		row["secs"] = time.time() - t0
		self.history.append(row)
		return row

	def _log_gen(self, row: dict) -> None:
		sr, ms = row.get("success_rate"), row.get("mutation_survival")
		fmt = lambda v: "n/a" if v is None or v != v else f"{100 * v:.0f}%"
		self.log(f"[mga] gen {row['gen']}: best {row['best']:.2f} mean {row['mean']:.2f} | success {fmt(sr)} | "
		         f"mutation survival {fmt(ms)} | elite offspring {row.get('elite_offspring', '-')} | "
		         f"k {row.get('k_next', float('nan')):.1f} | best written {row.get('best_written', '-')} | U {row['universe']} | "
		         f"{row['scored']} scored in {row['score_s']:.1f} s ({row['secs']:.1f} s/gen)")

	def train(self) -> list:
		k = self.config
		G = int(k.generations)
		for gen in range(G):
			row = self.generation(gen)
			self._log_gen(row)
			last = gen == G - 1
			if not last and (gen + 1) % int(k.grow_every) == 0:
				self.diagnose(gen)
				a, d, u = self.pop.grow_round()
				self.log(f"[mga] growth round {self.pop.round}: +{a} cells, -{d} pruned -> U {u}")
		self.diagnose(G - 1)
		return self.history


__all__ = ["MemoryGATrainer"]
