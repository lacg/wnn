"""CTRL-172 gate G-B88 (prereg FROZEN v3 §7 step 3; cross-sim doc §8.5): THE comparator's H1 / X1 rows are built in Python
(score_classical_baseline + the ABI-110 probe kwargs, stack_call.probe_kwargs), while its standard caches come from the
cargo probe (rival_probe_tests: row B88). Two checks on the same commit, both required before mpcofB88 may fly a foreign
cell (gh1.py writes its G-H1a marker only when both pass):

  cache   the cargo probe re-run reproduces the standard B88 cache: hold = the all-in `mpcofBt+ai-pi` summary (every
          probe field), figure-8 = the track `mpcofB` cache (track.reproduce_diff, rows B88)
  trace   the Python-built B88 call's per-step trace (track_trace_out) == the cargo probe's B88 trace of the same unit
          and episodes, bit for bit (rowb / track.score_rowb with trace_eps / trace_units), on UNITS / EPISODES below

The probe builds THIS checkout's Rust and self-checks it against the installed wheel, so it must run with
WNN_CTRL_PYTHON = the Crazyflow venv (the ABI-110 wheel), never the live venv.
"""
import os

import numpy as np

from wnn.control_bench.crossflow.stack_call import Task, unit_call

# Units and episodes the trace identity covers: the first, middle and last TEST unit, the first 8 episodes of each.
UNITS = (99990101, 99990118, 99990135)
EPISODES = tuple(range(8))
ALT_INTEGRAL = "pi"   # the standard B88 row flies the L3 altitude integral (spec alt_integral.mpcofB88)
# The probe's printed B88 fields that the all-in hold cache stores (allin.score_row_b).
HOLD_FIELDS = ("err", "steady", "pos", "fails", "track_fail", "n_succ", "tilt", "tilt_succ", "pos_succ")


def require_probe_python():
	"""The cargo probe's self-check compares its build to the wheel of WNN_CTRL_PYTHON: it must be this venv's."""
	import sys
	got = os.environ.get("WNN_CTRL_PYTHON")
	# compare the venv (sys.prefix), not the interpreter: venv pythons are symlinks to one base interpreter
	if got is None or os.path.abspath(os.path.dirname(os.path.dirname(got))) != os.path.abspath(sys.prefix):
		raise SystemExit(f"G-B88: set WNN_CTRL_PYTHON={sys.executable} (the probe self-checks against that venv's wheel)")


def python_traces(task: Task) -> dict:
	"""{unit: rows} of the Python-built B88 calls (the rows the flight stack's H1 / X1 records come from)."""
	out = {}
	for u in UNITS:
		rows = unit_call("mpcofB88", "all", task, u, ALT_INTEGRAL).trace(EPISODES)
		out[u] = np.asarray(rows, dtype=np.float64)
	return out


def trace_diff(probe: dict, py: dict) -> str:
	"""'' when every unit's probe B88 trace == the Python one bit for bit, else the first difference."""
	import ram_controller as RC
	w = int(RC.TRACK_TRACE_ROW)
	for u, rows in py.items():
		pr = probe.get(u)
		if pr is None:
			return f"the probe wrote no B88 trace for unit {u}"
		a, b = np.ascontiguousarray(pr, dtype=np.float64).ravel(), rows.ravel()
		if a.size != b.size or a.size == 0:
			return f"unit {u}: probe trace {a.size} floats vs Python {b.size}"
		d = np.flatnonzero(a.view(np.uint64) != b.view(np.uint64))
		if d.size:
			return f"unit {u}: first diff row {d[0] // w} col {d[0] % w} (probe {a[d[0]]!r} vs Python {b[d[0]]!r})"
	return ""


def hold_probe(seconds: float, out_dir: str):
	"""(row B88 fields, {unit: trace}) of the all-in probe at this horizon, traced on UNITS x EPISODES."""
	from wnn.control_bench.scoring import rowb
	from wnn.control_bench.scoring.rival_variant import RivalVariant
	from wnn.io import research_yaml as ry
	out = os.path.join(out_dir, f"gb88_probe_hold{seconds:g}.yaml")
	rowb.long("all", seconds, out, list(EPISODES), list(UNITS), RivalVariant(ai=ALT_INTEGRAL))
	tr = np.load(out + ".trace.npz")
	traces = {u: tr[f"trace_B88_u{u}"] for u in UNITS if f"trace_B88_u{u}" in tr.files}
	return ry.load(out)["rows"]["B88"], traces


def hold_cache_diff(b88: dict, seconds: float) -> str:
	"""'' when the probe's B88 fields == the standard all-in mpcofBt+ai-pi cache."""
	from wnn.control_bench.scoring import allin as AL
	from wnn.control_bench.scoring.rival_variant import RivalVariant
	from wnn.io import research_yaml as ry
	path = AL.base("mpcofBt", seconds, RivalVariant(ai=ALT_INTEGRAL)) + ".yaml"
	if not ry.exists(path):
		return f"no standard cache {path}"
	cache = ry.load(path)
	bad = [(f, cache.get(f), b88.get(f)) for f in HOLD_FIELDS if f in cache and cache.get(f) != b88.get(f)]
	return "" if not bad else f"probe B88 != {os.path.basename(path)}: {bad[:3]}"


def hold_gate(seconds: float, out_dir: str) -> str:
	b88, probe = hold_probe(seconds, out_dir)
	why = hold_cache_diff(b88, seconds)
	return why or trace_diff(probe, python_traces(Task("hold", seconds=seconds)))


def track_gate(T: float, laps: float) -> str:
	"""Figure-8: the track probe reproduces the `mpcofB` (rows B88) track cache, then the trace identity."""
	from wnn.control_bench.crossflow.gh1 import track_gate as cache_gate
	from wnn.control_bench.scoring import rowb
	from wnn.control_bench.scoring import track as TR
	why = cache_gate("mpcofB", T, laps, ALT_INTEGRAL)
	if why:
		return why
	TR.score_rowb("all", T, laps, ALT_INTEGRAL, list(EPISODES), list(UNITS))
	tr = rowb.read_traces(TR.rowb_fixture_dir("all", T, ALT_INTEGRAL))
	probe = {u: rows for (r, u), rows in tr.items() if r == "B88"}
	return trace_diff(probe, python_traces(Task("fig8", T=T, laps=laps)))


def gate(task: dict, out_dir: str) -> str:
	"""'' = G-B88 PASS on this spec task."""
	require_probe_python()
	if task["kind"] == "hold":
		return hold_gate(float(task["seconds"]), out_dir)
	return track_gate(float(task["T"]), float(task["laps"]))
