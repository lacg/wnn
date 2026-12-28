"""The full on-board memory of a WNN row (CTRL-203, Luiz 28/12/2026): what the C export's plain layout ships, addresses included.
One 4-byte address per stored cell (plus its 2-bit value in QUAD), one start offset per neuron, the wiring at 2 bytes per wire
(more than 256 input bits) and the cuts at 4 bytes. The older KB (kb_of_cells) counts the 2-bit cells only. A smaller lossless
layout exists for R3-B (docs/ctrl202_203_chip_cost.md); it is not used here, so every WNN row is counted the same way."""
from pathlib import Path

import numpy as np

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables.formatting import mean_or_dash
from wnn.io import research_yaml as ry

ADDRESS_BYTES, WIRE_BYTES, CUT_BYTES, OFFSET_BYTES, VALUE_BITS = 4, 2, 4, 4, 2


def plain_bytes(cells: int, neurons: int, wires: int, cuts: int, quad: bool) -> int:
	values = (cells * VALUE_BITS + 7) // 8 if quad else 0
	return cells * ADDRESS_BYTES + values + (neurons + 1) * OFFSET_BYTES + wires * WIRE_BYTES + cuts * CUT_BYTES


def artifact_bytes(path: Path) -> int:
	"""A teacher-free memory (.npz); its cell rows are the TRUE cells of a BINARY memory or the written cells of a QUAD one."""
	with np.load(path, allow_pickle=False) as z:
		cells = z["output_cells"]   # rows of (neuron, address, value)
		return plain_bytes(len(cells), int(cells[:, 0].max()) + 1, z["output_conns"].size, z["thresholds"].size, len(np.unique(cells[:, 2])) > 1)


def winner_bytes(tag: str) -> "int | None":
	"""A teacher-trained winner, from its record in the stored-cells cache; its cuts (about 1.5 KB) are not in that record."""
	e = ry.load_or(BenchPaths.from_env().keys_cache, {}).get(tag)
	if e is None:
		return None
	return plain_bytes(e.get("stored_cells", e["true_keys"]), e["neurons"], e["neurons"] * e["bits"], 0, e.get("memory") == "QUAD")


def mean_full_kb(cells: list) -> str:
	"""The KB cell of a row: the mean over its finished seeds; '–' when none is known."""
	known = [c["full_bytes"] for c in cells if "raw" in c and c.get("full_bytes") is not None]
	return mean_or_dash([b / 1024 for b in known], "%.0f")
