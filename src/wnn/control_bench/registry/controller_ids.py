"""Controller ids over the run registry: the API ctrl83/cells.py used to export (is_wnn, wnn_tag, ALL_CONTROLLERS,
RIVALS), now backed by DATA (registry/run_registry.py) instead of a source file.

A controller id is "<arm>_s<N>" for a registry arm (wnn_sN = the l2b reference), or a rival id of RIVALS. The MLP
rivals have their own ids (registry/mlp_ids.py). Reads are cached per registry file state (path, mtime, size), so a
long scorer sees an appended arm on its next lookup without re-reading the file on every call.
"""
import os
from functools import lru_cache

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.registry.run_registry import RunRegistry

# Rivals (classical_baseline.teacher_metrics): (id, teacher_id, ctbr_outer_hold, est-fed, label).
# hold None = the run's --action-repeat (10). Row B (eq-info MPCOF, THE comparator) is not reachable from Python:
# scoring/rowb.py scores it through the cargo probe on a per-cell fixture.
RIVALS = (
	("mpcofA", 4, None, True, "MPCOF>rate est-fed, no bias comp (row A)"),
	("mpcofC", 4, None, False, "MPCOF>rate oracle-fed (row C, bound / label law)"),
	("pid", 0, 0, True, "PID firmware cascade, est-fed (row F)"),
	("lqi", 3, 0, True, "LQI motor-level, est-fed"),
)
RIVAL_IDS = tuple(r[0] for r in RIVALS)
# CTRL-204: rivals given what R3-B is given (docs/ctrl204_fair_pid_prereg.md). The PID row's call plus their own options (fair/hook.py); the last three are
# side reads, never table rows. Kept apart from RIVALS: a default scoring list must not pick them up.
FAIR_RIVALS = (
	("fpid", 0, 0, True, "PID, fair: path ahead, tilt correction, tuned"),
	("fgeo", 0, 0, True, "geometric controller (Lee / Mellinger), same information, tuned"),
	("fwpid", 0, 0, True, "stock firmware position PID, as shipped"),
	("pidabp", 0, 0, True, "old PID gains + the tilt correction only"),
	("fpid_nodrag", 0, 0, True, "PID, fair, without the drag constant"),
	("fgeo_nodrag", 0, 0, True, "geometric, without the drag constant"),
)
FAIR_IDS = tuple(r[0] for r in FAIR_RIVALS)
REFERENCE_ARM = "wnn"   # wnn_sN = the original l2b reference


@lru_cache(maxsize=8)
def _snapshot(path: str, mtime_ns: int, size: int) -> tuple:
	R = RunRegistry(path)
	arms = R.arms()
	return R.controller_ids(), arms


def _current() -> tuple:
	p = BenchPaths.from_env().registry
	try:
		st = os.stat(p)
	except FileNotFoundError:
		RunRegistry(p).records()   # raises the "initialise it" message
		raise
	return _snapshot(str(p), st.st_mtime_ns, st.st_size)


def wnn_ids() -> tuple:
	return _current()[0]


def all_controllers() -> tuple:
	"""Every scorable controller id in the old ALL_CONTROLLERS order: wnn_sN, the rivals, then the other arms."""
	ids = wnn_ids()
	ref = tuple(k for k in ids if k.startswith(REFERENCE_ARM + "_s"))
	return ref + RIVAL_IDS + tuple(k for k in ids if k not in ref)


def is_wnn(k: str) -> bool:
	return k in wnn_ids()


def wnn_tag(k: str) -> str:
	"""Run tag of a WNN controller id (wnn_sN = the l2b reference; <arm>_sN = a registry arm)."""
	arm, s = k.rsplit("_s", 1)
	arms = _current()[1]
	a = arms.get(arm)
	if a is None or a["tag"] is None:
		raise SystemExit(f"{k}: arm {arm!r} is not in the run registry {BenchPaths.from_env().registry}")
	return a["seed_tags"].get(int(s), a["tag"].format(s=int(s)))


def rival(k: str) -> tuple:
	return {r[0]: r for r in RIVALS + FAIR_RIVALS}[k]


def controller_id(x: str) -> str:
	"""A controller id from a controller id or a full run tag (allin.py tag / after-end)."""
	from wnn.control_bench.registry import mlp_ids as M
	if x in all_controllers() + FAIR_IDS or M.is_mlp(x):
		return x
	for k in wnn_ids():
		if wnn_tag(k) == x:
			return k
	raise SystemExit(f"{x} is neither a registry controller id nor the tag of one (the driver registers its arms; "
	                 f"by hand: RunRegistry.ensure_arm)")
