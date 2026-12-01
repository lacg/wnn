"""genome_hash: THE content hash of a ClusterGenome (sha256 of bits | neurons | connections,
first 16 hex characters). Two genomes with the same hash produce identical results; the test
cache, the test summaries and the IDS focused graft's seeds all key on it."""

from __future__ import annotations

import hashlib


def genome_hash(genome) -> str:
	parts = [
		",".join(str(b) for b in genome.bits_per_neuron),
		",".join(str(n) for n in genome.neurons_per_cluster),
	]
	if genome.connections is not None:
		parts.append(",".join(str(c) for c in genome.connections))
	return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
