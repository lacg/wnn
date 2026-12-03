"""EnsembleScorer: train the fixed members ONCE, then decode every member subset (IDS-90 lever 2).

Per member, in order: build its evaluators from its OWN params through the worker's one
construction path (IdsEvaluatorFactory.create), train it ONCE and export its K-vector scores on
TEST / TRAIN / VAL (IDSEvaluator.score_multiclass_sets, Rust), then the FIDELITY GATE: the
member decoded alone (IDSEvaluator.decode_multiclass_scores, Rust) must reproduce every stored
TEST decode mode of its row exactly. The scores are cached; every non-empty subset (sizes
m = 1..n) is then combined and decoded by the same Rust call, so each subset's margin_val_cal
tau is swept on THAT subset's VAL margins and applied to TEST, like any single model. VAL never
chooses a member or a subset.

Members are trained one at a time; only the last member's evaluator stays alive (for decoding).
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Iterator, Optional

import numpy as np

from wnn.ram.experiments.ensemble_member_loader import EnsembleMember

GATE_KEYS = ("macro_f1", "benign_fpr", "acc", "tau")
PARTS = ("test", "train", "val")


@dataclass(frozen=True)
class MemberScores:
	"""One member's exported scores + labels (tightly coupled to EnsembleScorer)."""
	scores: dict   # part -> [n, K] float64
	labels: dict   # part -> [n] int64


class EnsembleScorer:

	def __init__(self, log: Callable[[str], None], evaluator_for: Optional[Callable[[EnsembleMember], object]] = None):
		"""evaluator_for(member) -> its test IDSEvaluator; None = the worker's factory path."""
		self._log = log
		self._evaluator_for = evaluator_for or self._factory_evaluator

	def run(self, members: list[EnsembleMember], combine: str) -> Iterator[tuple[tuple[int, ...], dict]]:
		"""Yield (member indices, decode dict) for every non-empty subset, by size m then index order."""
		evaluator, exported = self.train_members(members)
		for subset in self.subsets(len(members)):
			yield subset, self._decode(evaluator, self.combine([exported[i] for i in subset], combine), exported[0].labels)
		del evaluator
		gc.collect()

	def train_members(self, members: list[EnsembleMember]) -> tuple[object, list[MemberScores]]:
		"""Each member trained ONCE + gated; -> (the last member's evaluator, cached scores)."""
		exported = []
		for i, member in enumerate(members):
			evaluator = self._evaluator_for(member)
			exported.append(self._score_and_gate(evaluator, member))
			if i < len(members) - 1:
				del evaluator
				gc.collect()
		self._check_labels(members, exported)
		return evaluator, exported

	@staticmethod
	def subsets(n: int) -> list[tuple[int, ...]]:
		"""Every non-empty subset of range(n): sizes m = 1..n, 2^n - 1 in all."""
		return [c for m in range(1, n + 1) for c in combinations(range(n), m)]

	def _factory_evaluator(self, member: EnsembleMember):
		from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
		self._log(f"[ENSEMBLE] building member flow {member.flow_id}'s evaluators (seed {member.seed})")
		_optimizer, test = IdsEvaluatorFactory(self._log).create(member.params)
		return test

	def _score_and_gate(self, evaluator, member: EnsembleMember) -> MemberScores:
		test, train, val, y_test, y_train, y_val = evaluator.score_multiclass_sets(member.genome)
		if val is None:
			raise ValueError(f"ensemble member flow {member.flow_id}: no VAL partition (needs a _3way split)")
		out = MemberScores(
			{p: np.asarray(a, dtype=np.float64) for p, a in zip(PARTS, (test, train, val))},
			{p: np.asarray(y, dtype=np.int64) for p, y in zip(PARTS, (y_test, y_train, y_val))})
		self._gate(member, self._decode(evaluator, out.scores, out.labels)["modes"])
		return out

	@staticmethod
	def _decode(evaluator, scores: dict, labels: dict) -> dict:
		return evaluator.decode_multiclass_scores(scores["test"], scores["train"], scores["val"],
			labels["test"], labels["train"], labels["val"])

	def _gate(self, member: EnsembleMember, fresh: dict) -> None:
		"""Every stored TEST decode mode reproduced exactly (bit-for-bit floats)."""
		stored = {k: v for k, v in member.stored_modes.items() if k != "val_partition" and isinstance(v, dict)}
		bad = [f"{mode}.{k}: {fresh.get(mode, {}).get(k)!r} vs stored {entry.get(k)!r}"
			for mode, entry in stored.items() for k in GATE_KEYS
			if k in entry and fresh.get(mode, {}).get(k) != entry[k]]
		if bad or set(stored) - set(fresh):
			raise ValueError(f"ensemble FIDELITY FAIL member flow {member.flow_id} genome {member.genome_hash}: "
				f"{bad[:4]} missing modes {sorted(set(stored) - set(fresh))}")
		cell = fresh["margin_val_cal"]
		self._log(f"[ENSEMBLE] gate PASS flow {member.flow_id}: {len(stored)} TEST modes reproduced exactly "
			f"(margin_val_cal F1 {cell['macro_f1']!r} FPR {cell['benign_fpr']!r})")

	@staticmethod
	def _check_labels(members: list[EnsembleMember], exported: list[MemberScores]) -> None:
		first = exported[0].labels
		for member, other in zip(members[1:], exported[1:]):
			for part in PARTS:
				if not np.array_equal(first[part], other.labels[part]):
					raise ValueError(f"ensemble member flow {member.flow_id}: {part} labels differ from flow "
						f"{members[0].flow_id}'s — not the same partition")

	@staticmethod
	def combine(exported: list[MemberScores], combine: str) -> dict:
		"""mean_score: the per-row, per-class mean of the members' scores (vectorised; the
		decode, calibration and metrics stay in Rust). One member = its own scores, exactly."""
		if combine != "mean_score":
			raise ValueError(f"ensemble_combine={combine!r} not implemented")
		return {p: np.mean(np.stack([e.scores[p] for e in exported]), axis=0) for p in PARTS}
