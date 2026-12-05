"""CTRL-120 probe (REPORT-ONLY): how often a flown stage's carried population holds
the SAME genome twice. Streams each stage checkpoint's `final_population` ONCE and
hashes every member's serialized text (the codec is deterministic, so equal text ==
equal genome == equal genome.fingerprint(), cells included). Nothing is materialized:
a 2 GB stage costs one gunzip pass.

  python -m wnn.control_bench.probes.population_duplicates <ckpt_dir> [<ckpt_dir> ...]

Prints, per stage file: population size, distinct members, and the rank groups that
share a genome (e.g. `[1, 2]` = members #1 and #2 are twins). Runs behind the shared
scoring slot."""
import gzip
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

from wnn.control_bench.experiment.host_guard import scoring_slot
from wnn.control_bench.paths import BenchPaths
from wnn.ram.strategies.phased.checkpoint import _POP_CHUNK, _bracket_depths, _population_stream

STAGE_FILES = ("stage0_grid.yaml.gz", "stage1_neurons.yaml.gz", "stage4_memory.yaml.gz")


class _MemberHasher:
	"""Incremental member splitter over the population flow sequence: member k opens
	at a depth 0->1 rise and closes at the next 1->0 fall (the same exact byte-level
	rule `_extract_population_member_text` uses)."""

	def __init__(self):
		self.depth = 0
		self.digests: list = []
		self._h = None
		self.done = False

	def feed(self, buf: bytes) -> None:
		d, cum = _bracket_depths(buf, self.depth)
		events = self._events(d, cum)
		pos = 0
		for idx, kind in events:
			if kind == "open":
				self._h, pos = hashlib.sha256(), idx
			elif kind == "close":
				self._h.update(buf[pos:idx + 1])
				self.digests.append(self._h.hexdigest()[:12])
				self._h = None
			else:
				self.done = True
				return
		if self._h is not None:
			self._h.update(buf[pos:])
		self.depth = int(cum[-1])

	@staticmethod
	def _events(d, cum) -> list:
		opens = np.flatnonzero((d == 1) & (cum == 1))
		closes = np.flatnonzero((d == -1) & (cum == 0))
		ends = np.flatnonzero(cum < 0)[:1]
		ev = [(int(i), "open") for i in opens] + [(int(i), "close") for i in closes]
		ev += [(int(i), "end") for i in ends]
		return sorted(ev)


def member_digests(path: Path) -> list:
	h = _MemberHasher()
	with gzip.open(path, "rb") as f:
		buf = _population_stream(f)
		while buf and not h.done:
			h.feed(buf)
			buf = f.read(_POP_CHUNK)
	return h.digests


def twin_groups(digests: list) -> list:
	"""Rank groups (lists of member indices) that share a digest, in rank order."""
	by: dict = {}
	for i, dg in enumerate(digests):
		by.setdefault(dg, []).append(i)
	return sorted((v for v in by.values() if len(v) > 1), key=lambda v: v[0])


def report(ckpt_dir: Path) -> None:
	for fname in STAGE_FILES:
		p = ckpt_dir / fname
		if not p.exists():
			continue
		dg = member_digests(p)
		groups = twin_groups(dg)
		print(f"DUP {ckpt_dir.name} {fname} pop={len(dg)} distinct={len(set(dg))} "
		      f"twins={groups}", flush=True)


def main(dirs: list) -> None:
	t0 = time.time()
	with scoring_slot(BenchPaths.from_env().scoring_lock):
		print(f"[slot] acquired after {time.time() - t0:.0f}s", flush=True)
		for d in dirs:
			report(Path(d))


if __name__ == "__main__":
	main(sys.argv[1:])
