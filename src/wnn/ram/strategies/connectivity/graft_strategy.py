"""GraftStrategy: the IDS focused-graft phase (IDS-86, docs/ids_focused_graft_phase_design.md).

Per distinct source genome (the GA's reported winners): search (W, q) per stratum on the
5-fold TRAIN CV — fold k's focused neurons drawn from a pool fitted on the other folds' rows
only — score every candidate with the flow's calculator behind the relative CV-FPR gate, pick
by the parsimony rule (ram_core), then refit the winner on pools fitted on all of TRAIN with the
same seeds. VAL and TEST are never touched here: the after-graft test checkpoint is the
experiment's ordinary test path over `typed_selection`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from wnn.ram.genome_hash import genome_hash
from wnn.ram.strategies.connectivity.framework import OptimizerResult, StopReason
from wnn.ram.strategies.connectivity.focused_graft import FocusedGraft
from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate
from wnn.ram.strategies.connectivity.graft_fold_genomes import GraftFoldGenomes
from wnn.ram.strategies.connectivity.graft_search import _GraftGridCore

MIN_FPR_BOUND = 1e-12  # the gate needs a positive bound; fpr <= 1e-12 is fpr == 0 on any real set


class GraftStrategy:

	def __init__(self, evaluator, calculator, settings, log: Callable[[str], None],
			select_sources: Callable[[list, list], list], shutdown_check: Optional[Callable[[], bool]] = None,
			checkpoint_dir: Optional[Path] = None):
		if not hasattr(calculator, "gated_fitness"):
			raise ValueError(f"the graft's CV-FPR gate needs a rank/desirability calculator, got {type(calculator).__name__}")
		self._ev = evaluator
		self._calc = calculator
		self._s = settings
		self._graft = evaluator.focused_graft
		self._log = log
		self._select_sources = select_sources
		self._shutdown = shutdown_check or (lambda: False)
		self._dir = Path(checkpoint_dir) if checkpoint_dir else None
		self._tracker = None
		self._experiment_id = None
		self._iter_num = 0
		self._folds = tuple(range(evaluator.k_folds))
		self._fold_pools: Optional[tuple] = None
		self._all_pools: Optional[tuple] = None

	def set_tracker(self, tracker, experiment_id: int, _unused: Optional[int] = None) -> None:
		self._tracker, self._experiment_id = tracker, experiment_id

	# ------------------------------------------------------------------ pools

	def pools(self) -> tuple[tuple, tuple]:
		"""(per-fold pools, full-TRAIN pools); fold k's pools see only the other folds' rows."""
		if self._fold_pools is None:
			t0 = time.time()
			sel = self._ev.graft_selector
			self._fold_pools = tuple(sel.pools(self._ev.fold_training_rows(k)) for k in self._folds)
			self._all_pools = sel.pools(np.arange(self._ev.num_train_rows))
			self._log(f"  [GRAFT] pools: {len(self._folds)} folds + full TRAIN in {time.time() - t0:.0f}s; full sizes "
				f"{[len(p) for p in self._all_pools]}")
			if self._graft.quota:
				self._log(f"  [GRAFT] quota bits available per group (folds..., full TRAIN): {self.quota_available()}")
		return self._fold_pools, self._all_pools

	def quota_available(self) -> dict:
		"""IDS-89 (b): {stratum: {feature: [per fold..., full TRAIN]}} — the group bits a quota draw
		can take (a group with fewer than its n bits is drawn whole)."""
		out = {}
		for s, (name, quota) in enumerate(zip(self._s.strata, self._s.feature_quota or ())):
			pools = [fp[s] for fp in self._fold_pools] + [self._all_pools[s]]
			per_pool = [self._graft.quota_available(s, p) for p in pools]
			out[name] = {f"{f}/{n}": [counts[i] for counts in per_pool] for i, (f, n) in enumerate(quota)}
		return {k: v for k, v in out.items() if v}

	# ------------------------------------------------------------------ optimize

	def optimize(self, evaluate_fn=None, initial_genome=None, initial_population=None, initial_fitness=None,
			initial_evals=None, batch_evaluate_fn=None, initial_neighbors=None, train_subset_idx=None) -> OptimizerResult:
		"""The phase over the previous phase's (or the source flow's) final population: its
		winners (select_sources -> [(genome, [GenomeType], metrics)]) are the graft sources. The
		other arguments are the strategies' shared surface and are not used."""
		return self.graft_sources(self.prepare(initial_population, initial_evals))

	def prepare(self, population, evals) -> list:
		"""Pick (once) and return the sources — before any test row is written, so a source-flow
		pairing mismatch refuses the phase cleanly."""
		if getattr(self, "_sources", None) is None:
			if not population:
				raise ValueError("the graft phase needs the GA's final population (or ids_graft_source_flow)")
			if not (evals and getattr(evals[0], "f1", None) is not None):
				evals = self._ev.evaluate_batch(population)
			self._sources = self._select_sources(population, evals)
		return self._sources

	def graft_sources(self, sources: list) -> OptimizerResult:
		"""`sources` = [(genome, [GenomeType ...], metrics)] (one entry per distinct genome)."""
		self.pools()
		self._announce_budget(len(sources))
		picks, tables, stopped = {}, {}, False
		for genome, types, _ in sources:
			if self._shutdown():
				stopped = True
				break
			h = genome_hash(genome)
			picks[h], tables[h] = self._search_or_resume(genome, h)
		return self._result(sources, picks, tables, stopped)

	def _search_or_resume(self, genome, h: str) -> tuple:
		done = self._load_partial(h)
		if done is not None:
			self._log(f"  [GRAFT] source {h}: resumed winner {done[0].label(self._s.strata)}")
			return done
		self._log(f"  [GRAFT] source {h}: searching ({self._s.search}, select={self._s.select})")
		t0 = time.time()
		memo: dict = {}
		winner = self._coarse_fine(genome, memo) if self._s.search == "coarse_fine" else self._grid(genome, memo)
		table = self._table(memo, winner)
		self._save_partial(h, winner, table)
		self._record_iteration(h, memo, winner, time.time() - t0)
		return winner, table

	# ------------------------------------------------------------------ schedules

	def _grid(self, genome, memo: dict) -> GraftCandidate:
		cands = GraftCandidate.grid(self._s.widths, self._s.qs)
		self._pass(genome, cands, memo)
		return self._select(memo)

	def _coarse_fine(self, genome, memo: dict) -> GraftCandidate:
		self._pass(genome, GraftCandidate.grid(self._s.coarse_widths, self._s.qs), memo)
		c0 = self._select(memo)
		if c0.is_baseline:
			return c0
		self._pass(genome, self._fine_candidates(c0), memo)
		return self._select(memo)

	def _fine_candidates(self, c0: GraftCandidate) -> list[GraftCandidate]:
		axes = [self._fine_axis(s, w, q) for s, (w, q) in enumerate(zip(c0.widths, c0.qs))]
		return GraftCandidate.grid(tuple(a[0] for a in axes), tuple(a[1] for a in axes))

	def _fine_axis(self, s: int, w: int, q: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
		"""(W choices, q choices) of stratum s around c0's point; unflagged / inactive strata stay put."""
		if not self._s.refine[s] or q == 0:
			return (w if q else min(self._s.coarse_widths[s]),), (q,)
		js = range(-self._s.fine_radius, self._s.fine_radius + 1)
		ws, qq = self._s.coarse_widths[s], [x for x in self._s.qs[s] if x > 0]
		clip = lambda v, lo, hi: min(max(v, lo), hi)
		return (tuple(sorted({clip(w + self._s.w_step * j, min(ws), max(ws)) for j in js})),
			tuple(sorted({clip(q + self._s.fine_step * j, min(qq), max(qq)) for j in js})))

	def _pass(self, genome, cands: list[GraftCandidate], memo: dict) -> None:
		folds, _ = self.pools()
		cands = self._feasible_q(genome, cands)
		make = lambda c: GraftFoldGenomes(c, self._folds, tuple(self._graft.graft(genome, c, folds[k]) for k in self._folds))
		_GraftGridCore(cands, make, self._ev, self._gate_scores(memo), memo, self._log).run()

	def _feasible_q(self, genome, cands: list[GraftCandidate]) -> list[GraftCandidate]:
		"""IDS-87 B2-a: a candidate whose Σq reaches the source's smallest cluster cannot be
		grafted (every cluster loses Σq neurons); it is infeasible for THIS source — skipped,
		logged, never scored, never picked — instead of refusing the whole flow. The baseline
		(Σq = 0) always stays. A no-op when every cluster is larger than the largest Σq (IDS-86)."""
		limit = FocusedGraft.min_cluster_neurons(genome)
		keep = [c for c in cands if c.total_q < limit]
		if len(keep) < len(cands):
			self._log(f"  [GRAFT] source {genome_hash(genome)}: {len(cands) - len(keep)} of {len(cands)} candidates "
				f"infeasible (Σq >= smallest cluster, {limit} neurons) — skipped, not scored")
		return keep

	# ------------------------------------------------------------------ fitness + selection

	def _bound(self, memo: dict) -> float:
		base = memo[GraftCandidate.baseline(len(self._s.strata))][1][0]
		return max(base.fpr + self._s.fpr_margin, MIN_FPR_BOUND)

	def _gate_scores(self, memo: dict) -> Callable[[list], list]:
		def gate(cvs: list) -> list:
			means = [cv[0] for cv in cvs]
			return self._calc.gated_fitness(means, [([m.fpr for m in means], self._bound(memo))])
		return gate

	def _select(self, memo: dict) -> GraftCandidate:
		"""The parsimony rule (ram_core) over EVERY candidate evaluated so far, in tie order."""
		cands = sorted(memo, key=GraftCandidate.tie_key)
		cvs = [memo[c][1] for c in cands]
		bound = self._bound(memo)
		feasible = [cv[0].fpr <= bound for cv in cvs]
		means = self._gate_scores(memo)(cvs)
		per_fold = self._per_fold_scores(cvs, feasible)
		from wnn.accel import fitness_parsimony_select
		pick = fitness_parsimony_select(means, per_fold, len(self._folds), feasible, list(range(len(cands))), self._s.select)
		return cands[pick]

	def _per_fold_scores(self, cvs: list, feasible: list[bool]) -> list[float]:
		"""Candidate-major per-fold fitness: the calculator per fold over the feasible subset."""
		idx = [i for i, f in enumerate(feasible) if f]
		out = [[0.0] * len(self._folds) for _ in cvs]
		for j in range(len(self._folds)):
			for i, score in zip(idx, self._calc.fitness([cvs[i][1][j] for i in idx])):
				out[i][j] = float(score)
		return [x for row in out for x in row]

	# ------------------------------------------------------------------ result

	def _result(self, sources: list, picks: dict, tables: dict, stopped: bool) -> OptimizerResult:
		_, full = self.pools()
		selection, refits = [], {}
		for genome, types, _ in sources:
			h = genome_hash(genome)
			if h not in picks:
				continue
			winner = picks[h]
			refits.setdefault(h, self._graft.graft(genome, winner, full))
			cv = next(r for r in tables[h] if r["candidate"] == winner.to_dict())
			selection.extend((refits[h], t, cv["metrics"]) for t in types)
		return self._optimizer_result(sources, picks, tables, selection, refits, stopped)

	def _optimizer_result(self, sources, picks, tables, selection, refits, stopped) -> OptimizerResult:
		from wnn.ram.metrics import IDSMetrics
		pop = list(refits.values())
		mets = [IDSMetrics.from_dict(next(m for g, _, m in selection if g is r)) for r in pop]
		best = next((g for g, t, _ in selection if getattr(t, "value", t) == "best_fitness"), pop[0] if pop else None)
		base_ce, best_ce = self._headline_ce(sources, picks, tables)
		return OptimizerResult(
			initial_genome=sources[0][0], best_genome=best, initial_fitness=base_ce, final_fitness=best_ce,
			improvement_percent=(base_ce - best_ce) / base_ce * 100 if base_ce > 0 else 0.0,
			iterations_run=len(picks), method_name="FocusedGraft",
			stop_reason=StopReason.SHUTDOWN if stopped else StopReason.MAX_ITERATIONS,
			final_population=pop, population_metrics=mets,
			typed_selection=[(g, t, IDSMetrics.from_dict(m)) for g, t, m in selection],
			provenance=self._provenance(sources, picks, tables, refits))

	@staticmethod
	def _headline_ce(sources, picks, tables) -> tuple[float, float]:
		"""(baseline CV CE, chosen CV CE) of the best_fitness source (else the first): the phase's
		log / dashboard headline — a TRAIN CV number, never a report number."""
		h = next((genome_hash(g) for g, types, _ in sources if any(getattr(t, "value", t) == "best_fitness" for t in types)
			and genome_hash(g) in picks), next(iter(picks), None))
		if h is None:
			return 0.0, 0.0
		rows = tables[h]
		return rows[0]["metrics"]["ce"], next(r["metrics"]["ce"] for r in rows if r["winner"])

	def _table(self, memo: dict, winner: GraftCandidate) -> list[dict]:
		rows = []
		for c in sorted(memo, key=GraftCandidate.tie_key):
			mean, per_fold = memo[c][1]
			rows.append({"candidate": c.to_dict(), "label": c.label(self._s.strata), "winner": c == winner,
				"metrics": mean.to_dict(), "per_fold": [m.to_dict() for m in per_fold]})
		return rows

	def _provenance(self, sources, picks, tables, refits) -> dict:
		folds, full = self.pools()
		sel = self._ev.graft_selector
		anchors = set(int(b) for b in self._graft.anchor_bits)
		out_sources = {}
		for genome, types, _ in sources:
			h = genome_hash(genome)
			if h not in picks:
				continue
			entry = {"genome_hash": h, "chosen": picks[h].to_dict(), "label": picks[h].label(self._s.strata),
				"refit_hash": genome_hash(refits[h]), "table": tables[h]}
			for t in types:
				out_sources[getattr(t, "value", str(t))] = entry
		return {"settings": self._s.to_dict(), "strata": list(self._s.strata), "rule": sel.rule.value,
			"sklearn": _sklearn_version(),
			"pools_all": {n: {"bits": sorted(int(b) for b in p), "size": len(p),
				"hash_with_anchors": sel.pool_hash(set(p) | anchors)} for n, p in zip(self._s.strata, full)},
			"fold_pool_sizes": [[len(p) for p in fp] for fp in folds], "graft": self._graft.provenance(),
			**({"quota_available": self.quota_available()} if self._graft.quota else {}),
			"sources": out_sources}

	# ------------------------------------------------------------------ tracker + resume

	def _announce_budget(self, n_sources: int) -> None:
		"""One dashboard iteration per source genome: the header reads done/n_sources."""
		if not (self._tracker and self._experiment_id):
			return
		try:
			self._tracker.set_experiment_max_iterations(self._experiment_id, max(int(n_sources), 1))
		except Exception as e:
			self._log(f"  Warning: graft tracker could not set the iteration budget: {e}")

	def _record_iteration(self, h: str, memo: dict, winner: GraftCandidate, elapsed_s: float) -> None:
		if not (self._tracker and self._experiment_id):
			return
		try:
			mean = memo[winner][1][0]
			self._iter_num += 1
			self._tracker.record_iteration(experiment_id=self._experiment_id, iteration_num=self._iter_num,
				best_ce=mean.ce, best_accuracy=mean.acc, candidates_total=len(memo), best_f1=mean.f1, best_fpr=mean.fpr,
				elapsed_secs=elapsed_s)
		except Exception as e:
			self._log(f"  Warning: graft tracker error for source {h}: {e}")

	def _partial_path(self, h: str) -> Optional[Path]:
		return self._dir / f"graft_src_{h}.json" if self._dir else None

	def _load_partial(self, h: str) -> Optional[tuple]:
		path = self._partial_path(h)
		if path is None or not path.is_file():
			return None
		data = json.loads(path.read_text())
		if data.get("settings") != json.loads(json.dumps(self._s.to_dict())):
			return None
		w = data["winner"]
		return GraftCandidate(tuple(w["widths"]), tuple(w["qs"])), data["table"]

	def _save_partial(self, h: str, winner: GraftCandidate, table: list) -> None:
		path = self._partial_path(h)
		if path is None:
			return
		path.parent.mkdir(parents=True, exist_ok=True)
		path.write_text(json.dumps({"settings": self._s.to_dict(), "winner": winner.to_dict(), "table": table}))


def _sklearn_version() -> str:
	import sklearn
	return sklearn.__version__
