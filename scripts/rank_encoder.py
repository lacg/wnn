"""RankEncoder: re-keys a BINARY on-set by rank (scripts/rank_tables.py explains it) and proves the result.

The encoder refuses anything it cannot represent exactly: a stored key that no thermometer reading can produce, a rank
of 2^19 or more, more than 256 neurons. decode() goes back from the shipped tables to the original 24-bit keys."""

import math

import numpy as np

from rank_cuckoo import RankCuckoo, rank_at
from rank_tables import RANK_BITS, RankTables


def _entropy(x) -> float:
	_, c = np.unique(x, return_counts=True)
	p = c / c.sum()
	return float(-(p * np.log2(p)).sum())


class RankEncoder:
	def __init__(self, small: bool, block: int = 32):
		self.small, self.block = small, block

	def encode(self, onset: dict, thresholds, twin_src: list) -> RankTables:
		"""`onset` = export_controller_c.true_onset_genome; twin_src = the source row of each trailing twin row."""
		if onset["neurons"] > 256 or onset["neurons"] % 4:
			raise SystemExit(f"rank keys: {onset['neurons']} neurons (a multiple of 4, at most 256)")
		self.o, self.t = onset, np.asarray(thresholds, dtype=np.float32)
		base = onset["features"] - len(twin_src)
		self.source_row = list(range(base)) + [int(s) for s in twin_src]
		plans = [self._neuron(n) for n in range(onset["neurons"])]
		out = RankTables(small=self.small, block=self.block, neurons=onset["neurons"])
		self._wiring(out, plans)
		ranks = [np.sort(self._ranks(p, self._keys(n))) for n, p in enumerate(plans)]
		(self._small_keys if self.small else self._fast_keys)(out, ranks)
		self._check(out, plans)
		return out

	# ------------------------------------------------------------- per neuron

	def _keys(self, n: int):
		return np.asarray(self.o["keys"][self.o["off"][n]:self.o["off"][n + 1]], dtype=np.int64)

	def _neuron(self, n: int) -> list:
		"""[(source row, [(cut, [address bit positions])], weight)] with the weights already set."""
		bits, bpf = self.o["bits"], self.o["bits_per_feature"]
		groups = {}
		for b, conn in enumerate(self.o["conn"][n * bits:(n + 1) * bits]):
			if conn < 0:
				continue
			cuts = groups.setdefault(self.source_row[conn // bpf], {})
			cuts.setdefault(float(self.t[conn]), []).append(bits - 1 - b)
		groups = [(row, sorted(cuts.items())) for row, cuts in groups.items()]
		keys = self._keys(n)
		# Most predictable digit first: neighbouring keys then differ in the last digits, so the gaps are small.
		groups.sort(key=lambda g: _entropy(self._digit(g[1], keys)) / math.log2(len(g[1]) + 1) if len(keys) else 0.0)
		weight, plan = 1, []
		for row, cuts in reversed(groups):
			plan.append((row, cuts, weight))
			weight *= len(cuts) + 1
		if weight > 1 << RANK_BITS:
			raise SystemExit(f"rank keys: neuron {n} spans {weight} ranks (max 2^{RANK_BITS})")
		return plan

	@staticmethod
	def _digit(cuts, keys):
		return sum((keys >> pos[0]) & 1 for _, pos in cuts)

	def _ranks(self, plan, keys):
		rank = np.zeros(len(keys), dtype=np.int64)
		for _, cuts, weight in plan:
			passed = np.ones(len(keys), dtype=np.int64)
			for _, positions in cuts:
				for p in positions:
					bit = (keys >> p) & 1
					if p != positions[0] and np.any(bit != ((keys >> positions[0]) & 1)):
						raise SystemExit("rank keys: a stored key reads one cut two ways (unreachable)")
				bit = (keys >> positions[0]) & 1
				if np.any(bit > passed):
					raise SystemExit("rank keys: a stored key passes a cut and not a lower one (unreachable)")
				passed = bit
			rank += weight * self._digit(cuts, keys)
		return rank

	# ----------------------------------------------------------------- tables

	def _wiring(self, out: RankTables, plans: list):
		wires = {}
		for n, plan in enumerate(plans):
			for row, cuts, weight in plan:
				for cut, _ in cuts:
					wires.setdefault((row, cut), []).append((n, weight))
		order = sorted(wires)
		rows = sorted({row for row, _ in order})
		flat = [w for key in order for w in wires[key]]
		out.add("wnn_rk_src", "uint8_t", rows)
		out.add("wnn_rk_cut_off", "uint16_t", [sum(r < row for r, _ in order) for row in rows] + [len(order)])
		out.add("wnn_rk_cuts", "float", [cut for _, cut in order])
		out.add("wnn_rk_wire_off", "uint16_t", np.cumsum([0] + [len(wires[k]) for k in order]).tolist())
		if not self.small:
			out.add("wnn_rk_wire", "uint32_t", [n | weight << 8 for n, weight in flat])
			return
		weights = sorted({w for _, w in flat})
		index = {w: i for i, w in enumerate(weights)}
		if len(weights) > 512:
			raise SystemExit(f"rank keys: {len(weights)} different weights (max 512)")
		# Per cut the wires with a weight index below 256 first: one byte then holds every index.
		flat = [w for key in order for w in sorted(wires[key], key=lambda w: index[w[1]] >= 256)]
		out.add("wnn_rk_wire_hi", "uint8_t", [sum(index[w] >= 256 for _, w in wires[key]) for key in order])
		out.add("wnn_rk_wire_n", "uint8_t", [n for n, _ in flat])
		out.add("wnn_rk_wire_w", "uint8_t", [index[w] & 0xff for _, w in flat])
		out.add("wnn_rk_weights", "uint32_t", weights)

	@staticmethod
	def _fast_keys(out: RankTables, ranks: list):
		tab, slots = [], []
		for r in ranks:
			c = RankCuckoo(r)
			if len(slots) >> 20 or c.segment >> 12:
				raise SystemExit("rank keys: the hash tables outgrow their 20-bit offset / 12-bit size")
			tab.append(len(slots) | c.segment << 20)
			slots += c.slots()
		out.add("wnn_rk_tab", "uint32_t", tab)
		out.add("wnn_rk_slot", "uint16_t", slots)

	def _small_keys(self, out: RankTables, ranks: list):
		stream, key_bit, blk_off, blk = [], [], [0], []
		for r in ranks:
			key_bit.append(len(stream))
			for i in range(0, len(r), self.block):
				b = r[i:i + self.block]
				rel = len(stream) - key_bit[-1]
				if rel >> (32 - RANK_BITS):
					raise SystemExit("rank keys: a neuron's stream is longer than the block offset holds")
				blk.append(int(b[0]) | rel << RANK_BITS)
				for gap in np.diff(b).tolist():
					z = int(gap).bit_length() - 1
					stream += [0] * z + [(gap >> s) & 1 for s in range(z, -1, -1)]
				# A gamma code never starts with more than RANK_BITS - 1 zeros, so 19 of them end a short block.
				if len(b) < self.block:
					stream += [0] * RANK_BITS
			blk_off.append(len(blk))
		bits = stream + [0] * (64 + -len(stream) % 32)
		words = np.packbits(np.asarray(bits, dtype=np.uint8)).reshape(-1, 4)
		out.add("wnn_rk_key_bit", "uint32_t", key_bit)
		out.add("wnn_rk_blk_off", "uint16_t", blk_off)
		out.add("wnn_rk_blk", "uint32_t", blk)
		out.add("wnn_rk_stream", "uint32_t", [int.from_bytes(bytes(w), "big") for w in words])

	# ------------------------------------------------------------------ proof

	def stored_ranks(self, out: RankTables) -> list:
		"""Every neuron's ranks, read back from the shipped arrays alone."""
		return self._read_small(out) if self.small else self._read_fast(out)

	@staticmethod
	def _read_fast(out: RankTables) -> list:
		words, got = out.get("wnn_rk_slot"), []
		for t in out.get("wnn_rk_tab"):
			off, seg = t & 0xFFFFF, t >> 20
			ranks = [rank_at(i, s, words[off + i * seg + s], seg) for i in range(3) for s in range(seg)]
			got.append([r for r in ranks if r is not None])
		return got

	@staticmethod
	def _read_small(out: RankTables) -> list:
		text = "".join(f"{w:032b}" for w in out.get("wnn_rk_stream"))
		key_bit, blk_off, blk = (out.get(f"wnn_rk_{k}") for k in ("key_bit", "blk_off", "blk"))
		got = []
		for n in range(out.neurons):
			ranks = []
			for b in blk[blk_off[n]:blk_off[n + 1]]:
				rank, at = b & ((1 << RANK_BITS) - 1), key_bit[n] + (b >> RANK_BITS)
				ranks.append(rank)
				for _ in range(out.block - 1):
					z = text.index("1", at) - at if "1" in text[at:at + RANK_BITS] else RANK_BITS
					if z == RANK_BITS:
						break
					rank += int(text[at + z:at + 2 * z + 1], 2)
					at += 2 * z + 1
					ranks.append(rank)
			got.append(ranks)
		return got

	def _check(self, out: RankTables, plans: list):
		"""Tables -> ranks -> 24-bit keys must give back the on-set, neuron by neuron."""
		for n, (ranks, plan) in enumerate(zip(self.stored_ranks(out), plans)):
			r, addr = np.asarray(ranks, dtype=np.int64), np.zeros(len(ranks), dtype=np.int64)
			for _, cuts, weight in plan:
				digit = r // weight % (len(cuts) + 1)
				for i, (_, positions) in enumerate(cuts):
					for p in positions:
						addr |= (digit > i).astype(np.int64) << p
			if sorted(addr.tolist()) != self._keys(n).tolist():
				raise SystemExit(f"rank keys: neuron {n} does not decode to its own keys")
