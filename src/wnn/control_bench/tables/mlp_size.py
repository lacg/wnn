"""The size / cost block of the all-in SUMMARY (12/12, CTRL-145 ruling, Luiz: sizes side by side): WNN KB from the TRUE
cells, the MLP's parameter count / KB from its deployed payload and its wall training minutes from runs.log."""
from pathlib import Path

from wnn.control_bench.tables.constants import CELL_BITS, MLP_MIN_RE
from wnn.control_bench.tables.formatting import mean_min, mean_or_dash

FP32_BYTES = 4


def kb_of_cells(cells) -> float:
	return cells * CELL_BITS / 8 / 1024


def mlp_train_minutes(log_path) -> dict:
	"""{MLP controller id: wall training minutes} from the runs.log trainer lines (the last line of an id wins)."""
	try:
		text = Path(log_path).read_text(errors="replace")
	except OSError:
		return {}
	return {m.group(1) or m.group(2): float(m.group(3)) for m in MLP_MIN_RE.finditer(text)}


def trainer_minutes(k: str) -> "float | None":
	"""A learned rival's wall training minutes by its trainer's own clock, its search over settings included; None while its record is not written. For the
	heads whose launcher writes no line to runs.log (CTRL-219); only the seconds are read from that record."""
	from wnn.control_bench.registry import mlp_ids
	from wnn.io import research_yaml as ry
	d = ry.load_or(mlp_ids.payload_path(k).removesuffix(".npz") + "__val.yaml", None)
	if d is None:
		return None
	return (d.get("train_s", 0.0) + sum(r.get("train_s", 0.0) + r["val_s"] for r in d["rows"])) / 60


def circuit_bytes(k: str):
	"""The deployed bytes of a DWC head (its payload's own cost record: tables, wiring, thresholds, action table); None for
	an MLP or when the payload is not on disk. A DWC has no fp32 parameters, so its `params` stay blank."""
	from wnn.control_bench.registry import mlp_ids
	from wnn.io import research_yaml as ry
	import numpy as np
	try:
		with np.load(mlp_ids.payload_path(k), allow_pickle=False) as z:
			cost = ry.loads(str(z["meta"])).get("cost") if "wiring0" in z.files else None
	except (OSError, KeyError, ValueError, StopIteration):
		return None
	return None if cost is None else sum(v for name, v in cost.items() if name.endswith("_bytes"))


def mlp_params(k: str):
	"""The parameter count of an MLP's deployed payload (registry mlp_ids.payload_path), None when it is not on disk."""
	from wnn.control_bench.registry import mlp_ids
	import numpy as np
	try:
		with np.load(mlp_ids.payload_path(k), allow_pickle=False) as z:
			return int(z["params"].size)
	except (OSError, KeyError, ValueError, StopIteration):
		return None


def mlp_size_cells(ids, minutes: dict) -> list:
	"""The size / cost block of one MLP row (cells M, KB, params, min): cells n/a, the seeds' mean params / KB / minutes."""
	ps = [p for p in (mlp_params(k) for k in ids) if p is not None]
	kbs = [p * FP32_BYTES / 1024 for p in ps] + [b / 1024 for b in map(circuit_bytes, ids) if b is not None]
	return ["–", mean_or_dash(kbs, "%.0f"), mean_or_dash(ps, "%.0f"), mean_min([minutes.get(k) for k in ids])]
