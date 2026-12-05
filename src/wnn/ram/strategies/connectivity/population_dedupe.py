"""Carried-population de-duplication by genome fingerprint (CTRL-120, 05/12/2026).

WHY. The GA dedups twice by fingerprint, but both checks sit BEFORE evaluation and
neither covers the population it carries forward:
  * the elite slate (`_run_optimization_loop`) keeps one copy per fingerprint, and
  * `_build_viable_population` drops an offspring whose PRE-evaluation fingerprint
    another offspring of the SAME batch already has.
An offspring is never compared with the elites it is pooled with, and a Lamarckian
evaluation (write_back=True) re-stamps the genome's cells, so its fingerprint after
evaluation is not the one the batch check saw. The mu+lambda pool (elites + offspring)
is then truncated to population_size with no identity check, and two copies of one
genome — adjacent ranks — both survive. Flown evidence
(`wnn.control_bench.probes.population_duplicates`, 05/12/2026, every l2bnmp* run
checkpoint, a73..a84): 25 of 70 NEURONS (Lamarckian) stage populations carry a twin
pair (27 pairs, always adjacent ranks, 5 inside the top-3); 0 of 70 GRID and 0 of 69
MEMORY (score-only, no write-back) populations do.

WHAT. With GAConfig.dedupe_population on, every population the loop carries (the
initial population, each generation's pool before ranking, adaptive-escalation
growth) keeps the FIRST copy of each fingerprint in pool order. Pool order is elites
first (rank order), then offspring, so the kept copy is the elite with its carried
metrics (the elite slate's own rule: elites are never re-scored). Where the evaluation
seeds are common to the generation a twin's metrics equal the elite's and the choice
moves no score; where they rotate, the later re-measurement is the one dropped.
Dropping BEFORE ranking also keeps the copy out of a pool-relative aggregation
(zscore median/MAD). A pool left shorter than population_size is refilled with fresh
evaluated offspring (up to DEDUPE_TOPUP_ATTEMPTS rounds; each round is one more
evaluation call, which on the controller also advances its per-eval fold counter).
Off (default) = nothing is computed and the loop is unchanged.

A genome without a fingerprint is never collapsed."""
from typing import Any, Iterable, Optional


def genome_identity(genome: Any) -> Optional[tuple]:
	"""The genome's fingerprint, or None when it has none (never collapsed)."""
	fp = getattr(genome, "fingerprint", None)
	return fp() if callable(fp) else None


def distinct_entries(entries: Iterable[tuple], seen: Optional[set] = None) -> tuple[list, int]:
	"""(kept, n_dropped) over `entries` = [(genome, metrics), ...]: the first entry of
	each fingerprint, in order. `seen` holds fingerprints already present elsewhere
	(entries matching one are dropped) and is extended in place with the kept ones."""
	seen = set() if seen is None else seen
	kept: list = []
	dropped = 0
	for entry in entries:
		fp = genome_identity(entry[0])
		if fp is not None and fp in seen:
			dropped += 1
			continue
		if fp is not None:
			seen.add(fp)
		kept.append(entry)
	return kept, dropped


def identities(entries: Iterable[tuple]) -> set:
	"""The fingerprints present in `entries` (genomes without one are skipped)."""
	return {fp for fp in (genome_identity(e[0]) for e in entries) if fp is not None}


__all__ = ["genome_identity", "distinct_entries", "identities"]
