"""CTRL-154 P2: per-step HOLD traces of a WNN student and of its MPCOF teacher row on the SAME units / episodes, for the
imitation-gap decomposition (probes/hold_gap_decomp.py). REPORT-ONLY, measurement-only trace (ABI 81 kwargs).

  wnn <controller> --units u1,u2 [--eps 32]   long_score.score_wnn restricted to ONE unit at a time (the production
                                              per-unit evaluator: thresholds = the published ones, so a unit's row is
                                              independent of the others). Gate: the re-issued unit row (stable / err /
                                              steady) == the controller's all-in cache row for that unit, bit for bit.
  rows [--alt-integral pi] [--rival-teacher-omega 2] --units u1,u2 [--eps 32]
                                              the row-B cargo probe (rows A / B / B88 / C) on all 35 TEST units with a
                                              trace line on --units, written to a CTRL-154 fixture dir (never the shared
                                              ctrl93 fixtures). Gate: row C == the cached probe log of the same variant.

Episodes 0..eps-1 are traced (the trace cap is 32). The position sensor = ALLIN_POS_SENSOR (the driver's 'mocap').
  -> <logs>/ctrl154/data/traces/<controller>_u<unit>.npz | rows<variant>.npz (trace_<row>_u<unit>)
"""
import argparse
import os
import sys

import numpy as np

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.scoring import long_score as LS
from wnn.control_bench.scoring import rowb as RB
from wnn.control_bench.scoring import stress_cells as C
from wnn.control_bench.scoring.capture import OneCall
from wnn.control_bench.scoring.rival_variant import RivalVariant

TRACE_CAP = 32
GATE_COLS = (1, 2, 3)   # stable, err, steady (long_score.COLUMNS)


def out_dir():
	d = BenchPaths.from_env().story_dir("CTRL-154") / "data" / "traces"
	os.makedirs(d, exist_ok=True)
	return d


def traced_unit(controller, unit, eps, seconds):
	"""score_wnn on [unit] only, the trace kwargs on its one scorer call: (trace rows, the unit's score row)."""
	rows = []
	real_call = OneCall.__call__

	def call(self, *aa, **kk):
		return real_call(self, *aa, **{**kk, "track_trace_out": rows, "track_trace_eps": list(eps)})

	real_units = LS.UNITS
	OneCall.__call__ = call
	LS.UNITS = [int(unit)]
	try:
		_, _, _, U = LS.score_wnn(controller, "all", seconds)
	finally:
		OneCall.__call__ = real_call
		LS.UNITS = real_units
	import ram_controller as RC
	return np.array(rows, dtype=np.float64).reshape(-1, RC.TRACK_TRACE_ROW), U[0]


def cached_unit_row(controller, unit, seconds):
	f = os.path.join(str(BenchPaths.from_env().allin_data), f"{controller}__all{C.pos_sensor_tag()}__{seconds:g}s.npz")
	if not os.path.exists(f):
		sys.exit(f"C154 GATE FAIL: no all-in cache {f}")
	U = np.load(f)["units"]
	return U[U[:, 0] == unit][0]


def gate_wnn(controller, unit, row, seconds):
	want = cached_unit_row(controller, unit, seconds)
	d = max(abs(float(row[c]) - float(want[c])) for c in GATE_COLS)
	if d > 1e-9:
		sys.exit(f"C154 GATE FAIL: {controller} u{unit} re-issued row {row[:4]} != cache {want[:4]} (max|d| {d:g})")
	print(f"[C154] gate ok: {controller} u{unit} row == all-in cache (max|d| {d:g}); "
	      f"stable {row[1]:.2f} err {row[2]:.3f} steady {row[3]:.3f}", flush=True)


def run_wnn(controller, units, eps, seconds, suffix):
	for unit in units:
		tr, row = traced_unit(controller, unit, eps, seconds)
		gate_wnn(controller, unit, row, seconds)
		path = out_dir() / f"{controller}_u{unit}{suffix}.npz"
		np.savez_compressed(path, trace=tr.astype(np.float32))
		print(f"[C154] {len(np.unique(tr[:, 1]))} eps traced -> {path}", flush=True)


def cached_probe_rows(variant, seconds):
	"""Rows of the cached all-in probe log of this variant (the gate's reference)."""
	k = "mpcofBt" + variant.tag()
	f = os.path.join(str(BenchPaths.from_env().allin_data), f"{k}__all{C.pos_sensor_tag()}__{seconds:g}s.probe.yaml.log")
	if not os.path.exists(f):
		sys.exit(f"C154 GATE FAIL: no cached probe log {f}")
	return {m.group(1): (float(m.group(2)), float(m.group(3)), float(m.group(4))) for m in RB.RX.finditer(open(f).read())}


def gate_rows(rows, variant, seconds):
	want = cached_probe_rows(variant, seconds)
	got = {r: (v["stable"], v["err"], v["steady"]) for r, v in rows.items()}
	for r in ("C", "B88"):
		if got.get(r) != want.get(r):
			sys.exit(f"C154 GATE FAIL: probe row {r} {got.get(r)} != cached {want.get(r)}")
	print(f"[C154] gate ok: rows C {got['C']} B88 {got['B88']} == cached probe log ({variant.tag() or 'published'})", flush=True)


def run_rows(variant, units, eps, seconds):
	name = "rows" + variant.tag()
	fix = str(BenchPaths.from_env().story_dir("CTRL-154") / "data" / "fixtures" / f"all{C.pos_sensor_tag()}{variant.tag()}_{seconds:g}s")
	RB.write_fixture("all", fix, RB.LONG_REF, seconds=seconds, trace_eps=list(eps), trace_units=units, variant=variant)
	rows, _ = RB.run_probe(fix, str(out_dir() / name), "3", "C154")
	gate_rows(rows, variant, seconds)
	tr = RB.read_traces(fix)
	path = out_dir() / f"{name}.npz"
	np.savez_compressed(path, **{f"trace_{r}_u{u}": v.astype(np.float32) for (r, u), v in tr.items()})
	print(f"[C154] rows {sorted({r for r, _ in tr})} x units {sorted({u for _, u in tr})} -> {path}", flush=True)


def parse():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("what", help="wnn | rows")
	ap.add_argument("controller", nargs="?", default=None)
	ap.add_argument("--units", required=True)
	ap.add_argument("--eps", type=int, default=TRACE_CAP)
	ap.add_argument("--seconds", type=float, default=10.0)
	ap.add_argument("--suffix", default="", help="appended to the trace file name (a gate run never overwrites a probe trace)")
	RivalVariant.add_options(ap)
	return ap.parse_args()


def main():
	o = parse()
	if not os.environ.get("ALLIN_POS_SENSOR", "").strip():
		sys.exit("C154: set ALLIN_POS_SENSOR (the production read is 'mocap')")
	units = [int(u) for u in o.units.split(",")]
	eps = range(min(o.eps, TRACE_CAP))
	if o.what == "wnn":
		run_wnn(o.controller, units, eps, o.seconds, o.suffix)
	elif o.what == "rows":
		run_rows(RivalVariant.from_options(o), units, eps, o.seconds)
	else:
		sys.exit(__doc__)


if __name__ == "__main__":
	main()
