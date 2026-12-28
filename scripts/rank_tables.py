"""RankTables: a BINARY controller's memory re-keyed by RANK, as the MCU header ships it (mcu/wnn_rank.h reads it).

THE IDEA (CTRL-203). A thermometer input is one level per feature: if x passes a cut it passes every lower cut. A
neuron that reads 24 thermometer bits therefore cannot see 2^24 addresses, only one digit per feature it reads: how
many of ITS cuts of that feature x has passed. The digits form one mixed-radix number, the rank. It names the same
cells as the 24-bit address, one to one, in a much smaller space (about 2^16 instead of 2^24), so a key is shorter,
and it is a SUM over the passed cuts, so a decision only touches the neurons wired to a cut that was just crossed.

Tables (one copy for all neurons):
  src[S]          the feature row each source reads (an outer-range twin is merged into its source: same value)
  cut_off[S+1]    prefix of cuts per source; cuts[C] ascending within a source, only cuts some neuron reads
  wire_off[C+1]   prefix of wires per cut
  wires           per wire the neuron and its weight, the rank it adds when the cut is passed:
                    fast  wire[W]    uint32, neuron | weight << 8
                    small wire_n[W], wire_w[W]  uint8, index into weights[]; the last wire_hi[c] wires of
                          cut c count from weights[256] on
  keys            fast  tab[N] = first slot | segment size << 20, slot[] = three hash segments per neuron
                        (scripts/rank_cuckoo.py): at most three loads per lookup, nearly the bare 16-bit keys' size
                  small key_bit[N] = first stream bit per neuron, blk_off[N+1], blk[] = first rank | bits from
                        key_bit << 19 per block of BLOCK keys, stream[] = the other keys as Elias-gamma gaps
Built by RankEncoder (scripts/rank_encoder.py)."""

from dataclasses import dataclass, field

# blk packs a rank below 2^19 and the bit offset inside the neuron's own stream.
RANK_BITS = 19

CTYPE_BYTES = {"uint8_t": 1, "uint16_t": 2, "uint32_t": 4, "float": 4}


@dataclass
class RankTables:
	small: bool
	block: int
	neurons: int
	arrays: list = field(default_factory=list)   # (C name, C type, values)

	def add(self, name: str, ctype: str, values: list):
		top = {"uint8_t": 1 << 8, "uint16_t": 1 << 16, "uint32_t": 1 << 32}.get(ctype)
		if top is not None and values and not (0 <= min(values) and max(values) < top):
			raise ValueError(f"rank table {name}: a value does not fit {ctype}")
		self.arrays.append((name, ctype, values))

	def get(self, name: str) -> list:
		return next(v for n, _, v in self.arrays if n == name)

	def table_bytes(self) -> dict:
		return {n: CTYPE_BYTES[t] * len(v) for n, t, v in self.arrays}

	def nbytes(self) -> int:
		return sum(self.table_bytes().values())
