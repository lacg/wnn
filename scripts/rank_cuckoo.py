"""RankCuckoo: one neuron's ranks in a three-segment cuckoo table of 16-bit words, membership in at most three loads.

Segment i holds only words placed by hash i. Hash i multiplies the 19-bit rank by an odd constant modulo 2^19, which is
one to one, and the top of the product picks the slot. The ranks that share a slot are then fewer than 2^16 neighbours in
product space, so the slot and the low 16 bits of the product name exactly one rank: no false hit is possible. An empty
slot holds a word that no rank of that slot can have. RankEncoder decodes every table back."""

RANK_BITS = 19
MASK = (1 << RANK_BITS) - 1
MULTIPLIER = 0x1E3A5   # hash i multiplies by its (i + 1)-th power: one constant in the C loop
MULTIPLIERS = tuple(pow(MULTIPLIER, i + 1, 1 << RANK_BITS) for i in range(3))
INVERSES = tuple(pow(m, -1, 1 << RANK_BITS) for m in MULTIPLIERS)
MIN_SEGMENT = 9   # 2^19 / segment must stay below 2^16


def place(rank: int, i: int, segment: int) -> tuple:
	"""(slot inside segment i, the 16-bit word) of a rank."""
	product = rank * MULTIPLIERS[i] & MASK
	return product * segment >> RANK_BITS, product & 0xFFFF


def rank_at(i: int, slot: int, word: int, segment: int) -> "int | None":
	"""The rank a stored word stands for; None for an empty slot."""
	lo = -(-(slot << RANK_BITS) // segment)
	product = lo + ((word - lo) & 0xFFFF)
	return product * INVERSES[i] & MASK if product <= MASK and product * segment >> RANK_BITS == slot else None


def _empty_word(slot: int, segment: int) -> int:
	return (-(-(slot << RANK_BITS) // segment) - 1) & 0xFFFF


class RankCuckoo:
	def __init__(self, ranks):
		self.ranks = [int(r) for r in ranks]
		self.segment = max(MIN_SEGMENT, -(-len(self.ranks) * 36 // 100))
		while not self._try():
			self.segment += 1

	def _try(self) -> bool:
		"""Bipartite matching rank -> slot (breadth-first augmenting paths)."""
		choices = [[i * self.segment + place(r, i, self.segment)[0] for i in range(3)] for r in self.ranks]
		self.owner = {}
		return all(self._insert(k, choices) for k in range(len(choices)))

	def _insert(self, k: int, choices: list) -> bool:
		came, queue = {}, [k]
		for key in queue:
			for slot in choices[key]:
				if slot in came:
					continue
				came[slot] = key
				if slot in self.owner:
					queue.append(self.owner[slot])
					continue
				while True:   # move every key of the path to its new slot
					mover = came[slot]
					old = next((s for s in choices[mover] if self.owner.get(s) == mover), None)
					self.owner[slot] = mover
					if mover == k:
						return True
					slot = old
		return False

	def slots(self) -> list:
		out = [_empty_word(s, self.segment) for _ in range(3) for s in range(self.segment)]
		for slot, k in self.owner.items():
			out[slot] = place(self.ranks[k], slot // self.segment, self.segment)[1]
		return out
