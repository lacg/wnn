"""FocusedGraft: replace q neurons per cluster of a genome with focused neurons (IDS-86).

Domain-blind: it knows encoded bit indices, pools and seeds, not features or strata rules
(docs/ids_focused_graft_phase_design.md §3.4). A focused neuron is an ordinary neuron of the
flow's memory mode and write rule; only its connections and width are chosen differently.

Victims (`random_lastcopy_v1`): one seeded permutation per cluster, the first Σq positions are
the victims (nested across q: the q=16 victims are a subset of the q=32 victims), then each
identity (cluster, connection tuple) that lost r of its m copies loses its LAST r occurrences,
so every survivor keeps its occurrence ordinal (and so its sampling mask and cells). Victims
never depend on the fold, the pool or W.

Focused neuron j of stratum s in cluster c: `default_rng([seed, hash(G), s, c, j, W_s])` draws
`anchor_count` distinct anchor bits, then W_s - anchor_count distinct bits from the stratum's
pool ∪ anchors (minus the drawn anchors). With a per-feature quota (IDS-89 b) on stratum s, the
same RNG then draws, per quota group in order, up to n_g bits of the group that are in the source
(minus the drawn anchors), and fills the rest of W_s uniformly from what is left; a stratum without
a quota draws exactly as before. Pool variants: "focused" (the stratum's TRAIN-chosen
pool), "anchored_random" (every encoded bit, anchors kept: isolates focus), "random" (every
encoded bit, no anchors: isolates width + count).
"""

from __future__ import annotations

from enum import Enum

import numpy as np

from wnn.ram.genome import ClusterGenome
from wnn.ram.genome_hash import genome_hash
from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate

VICTIM_TAG = 0x56
WIDE_MIXED_MIN_ABI = 32


class GraftPool(str, Enum):
	FOCUSED = "focused"
	ANCHORED_RANDOM = "anchored_random"
	RANDOM = "random"


class GraftReplaceRule(str, Enum):
	RANDOM_LASTCOPY_V1 = "random_lastcopy_v1"


class FocusedGraft:
	"""Seeded, deterministic graft of focused neurons into a source genome."""

	def __init__(self, strata: tuple[str, ...], anchor_bits: tuple[int, ...], total_input_bits: int,
			anchor_count: int, pool: GraftPool, replace_rule: GraftReplaceRule, seed: int, quota: tuple = ()):
		"""`quota`: () (none), or per stratum a tuple of (group bits, n) — the encoded bits of one
		feature and the most of them a focused neuron of that stratum draws (IDS-89 b)."""
		if replace_rule != GraftReplaceRule.RANDOM_LASTCOPY_V1:
			raise ValueError(f"unsupported graft replace rule {replace_rule!r}")
		self.strata = strata
		self.anchor_bits = np.asarray(sorted(anchor_bits), dtype=np.int64)
		self.total_input_bits = total_input_bits
		self.anchor_count = 0 if pool == GraftPool.RANDOM else anchor_count
		self.pool = pool
		self.replace_rule = replace_rule
		self.seed = seed
		self.quota = tuple(tuple((np.asarray(sorted(int(b) for b in bits), dtype=np.int64), int(n)) for bits, n in q)
			for q in quota)
		if self.quota and len(self.quota) != len(strata):
			raise ValueError(f"graft quota: {len(self.quota)} entries for {len(strata)} strata")

	# ------------------------------------------------------------------ graft

	def graft(self, genome: ClusterGenome, candidate: GraftCandidate, pools: tuple[frozenset, ...]) -> ClusterGenome:
		"""The grafted genome (the source itself, unchanged, for the baseline)."""
		if candidate.is_baseline:
			return genome
		h = int(genome_hash(genome), 16)
		victims = self.victims(genome, candidate.total_q)
		bits, npc, conns = [], [], []
		for c, (b_c, conns_c) in enumerate(self._clusters(genome)):
			kept = [i for i in range(len(b_c)) if i not in victims[c]]
			focused = self._focused(h, c, candidate, pools)
			bits.extend([b_c[i] for i in kept] + [len(f) for f in focused])
			conns.extend([x for i in kept for x in conns_c[i]] + [x for f in focused for x in f])
			npc.append(len(kept) + len(focused))
		out = ClusterGenome(bits_per_neuron=bits, neurons_per_cluster=npc, connections=conns)
		self.check_abi(out)
		return out

	@staticmethod
	def _clusters(genome: ClusterGenome) -> list[tuple[list[int], list[tuple[int, ...]]]]:
		"""Per cluster: (bits per neuron, connection tuple per neuron)."""
		off, coff, out = genome.cluster_neuron_offsets, genome.connection_offsets, []
		for c in range(genome.num_clusters):
			idx = range(off[c], off[c + 1])
			out.append(([genome.bits_per_neuron[i] for i in idx],
				[tuple(genome.connections[coff[i]:coff[i + 1]]) for i in idx]))
		return out

	@staticmethod
	def min_cluster_neurons(genome: ClusterGenome) -> int:
		"""Neurons in the genome's smallest cluster (Σq must stay below it)."""
		off = genome.cluster_neuron_offsets
		return min(off[c + 1] - off[c] for c in range(genome.num_clusters))

	# ------------------------------------------------------------------ victims

	def victims(self, genome: ClusterGenome, total_q: int) -> list[set[int]]:
		"""Per cluster, the in-cluster positions removed (random_lastcopy_v1)."""
		rng = np.random.default_rng([self.seed, int(genome_hash(genome), 16), VICTIM_TAG])
		out = []
		for c, (_, conns_c) in enumerate(self._clusters(genome)):
			if total_q >= len(conns_c):
				raise ValueError(f"graft: Σq={total_q} >= cluster {c}'s {len(conns_c)} neurons")
			drawn = rng.permutation(len(conns_c))[:total_q]
			out.append(self._last_copies(conns_c, drawn))
		return out

	@staticmethod
	def _last_copies(conns_c: list[tuple[int, ...]], drawn) -> set[int]:
		"""Move each identity's r drawn victims to its last r occurrences."""
		occurrences: dict[tuple, list[int]] = {}
		for i, ident in enumerate(conns_c):
			occurrences.setdefault(ident, []).append(i)
		lost: dict[tuple, int] = {}
		for i in drawn:
			lost[conns_c[int(i)]] = lost.get(conns_c[int(i)], 0) + 1
		return {i for ident, r in lost.items() for i in occurrences[ident][len(occurrences[ident]) - r:]}

	# ------------------------------------------------------------------ draws

	def _focused(self, h: int, c: int, candidate: GraftCandidate, pools: tuple[frozenset, ...]) -> list[list[int]]:
		out = []
		for s, (w, q) in enumerate(zip(candidate.widths, candidate.qs)):
			source = self._source_bits(pools[s])
			out.extend(self._draw(h, s, c, j, w, source) for j in range(q))
		return out

	def quota_of(self, s: int) -> tuple:
		"""Stratum s's ((group bits, n), ...), () without a quota."""
		return self.quota[s] if self.quota else ()

	def quota_available(self, s: int, pool: frozenset) -> list[int]:
		"""Per quota group of stratum s, the group bits a draw can take from this pool's source
		(anchors excluded): a fold whose pool holds fewer than n draws all of them."""
		rest = np.setdiff1d(self._source_bits(pool), self.anchor_bits)
		return [int(np.intersect1d(rest, bits).size) for bits, _ in self.quota_of(s)]

	def _source_bits(self, pool: frozenset) -> np.ndarray:
		if self.pool == GraftPool.FOCUSED:
			return np.union1d(np.fromiter(sorted(pool), dtype=np.int64), self.anchor_bits)
		return np.arange(self.total_input_bits, dtype=np.int64)

	def _draw(self, h: int, s: int, c: int, j: int, w: int, source: np.ndarray) -> list[int]:
		rng = np.random.default_rng([self.seed, h, s, c, j, w])
		a = self.anchor_count
		anchors = rng.choice(self.anchor_bits, a, replace=False) if a else np.empty(0, dtype=np.int64)
		rest = np.setdiff1d(source, anchors)
		if w - a > len(rest):
			raise ValueError(f"graft: W={w} needs {w - a} non-anchor bits, the {self.pool.value} pool has {len(rest)}")
		quota = self.quota_of(s)
		if not quota:
			return [int(x) for x in np.r_[anchors, rng.permutation(rest)[:w - a]]]
		return [int(x) for x in np.r_[anchors, self._quota_draw(rng, rest, quota, w - a)]]

	@staticmethod
	def _quota_draw(rng, rest: np.ndarray, quota: tuple, k: int) -> np.ndarray:
		"""k distinct bits of `rest`: up to n from each quota group first, then uniform fill."""
		picked = []
		for bits, n in quota:
			group = np.setdiff1d(np.intersect1d(rest, bits), np.asarray(picked, dtype=np.int64))
			picked.extend(int(x) for x in rng.permutation(group)[:min(n, k - len(picked))])
		fill = np.setdiff1d(rest, np.asarray(picked, dtype=np.int64))
		return np.r_[np.asarray(picked, dtype=np.int64), rng.permutation(fill)[:k - len(picked)]]

	# ------------------------------------------------------------------ ABI guard

	@staticmethod
	def mixes_wide(genome: ClusterGenome) -> bool:
		"""True when some cluster mixes widths and its widest neuron is > 64 bits (IDS-83)."""
		off = genome.cluster_neuron_offsets
		for c in range(genome.num_clusters):
			b = genome.bits_per_neuron[off[c]:off[c + 1]]
			if b and len(set(b)) > 1 and max(b) > 64:
				return True
		return False

	@staticmethod
	def check_abi(genome: ClusterGenome) -> None:
		"""Refuse a genome the installed worker would score wrongly (mixed widths > 64, ABI < 32)."""
		if not FocusedGraft.mixes_wide(genome):
			return
		from wnn import accel
		abi = accel.installed_abi()
		if abi is None or abi < WIDE_MIXED_MIN_ABI:
			raise ValueError(f"graft: a cluster mixes widths with a > 64-bit neuron; worker ABI {abi} scores that "
				f"wrongly (IDS-83 fix needs ABI >= {WIDE_MIXED_MIN_ABI})")

	def provenance(self) -> str:
		quota = "" if not self.quota else " quota=" + str([[(len(b), n) for b, n in q] for q in self.quota])
		return (f"pool={self.pool.value} anchors={self.anchor_count} of {len(self.anchor_bits)} bits "
			f"replace={self.replace_rule.value} seed={self.seed}{quota}")
