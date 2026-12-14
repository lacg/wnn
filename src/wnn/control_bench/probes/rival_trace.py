"""CTRL-119 rival trace probe (REPORT-ONLY): the per-step trace of a RIVAL row on the figure-8 TEST reference, the
MPCOF reference beside the WNN trace (probes/trace_probe.py) for the CTRL-116 gain/phase read.

  mpcofA | pid | lqi   track.py's own score_rival on ONE unit (the production scorer call, unchanged) with the
                       ABI-85 opt-in trace kwargs (score_classical_baseline track_trace_out / track_trace_eps).
                       Gate: the traced episodes' crashed flags (col 34, last row) == the call's own tracking sink.
  mpcofB               the row-B cargo probe (track.score_rowb, rows A / B / B88) with the fixture's
                       `track_trace_eps` line on ONE unit; the probe writes one file per row beside the fixture.

Row layout = ram_controller.TRACK_TRACE_ROW (controller/track_trace.rs), the WNN trace's: trace_probe.summarize and
every column reader apply unchanged. Rival meanings: col 0 = 0; cols 16..19 = the cascade rival's held CTBR label
(NaN for a motor-level rival: lqi); col 30 = its nominal hover anchor; col 31 = its altitude-law input.

CTRL-127: scored on the production read's position sensor (probes/scoring_sensor.resolve), the WNN trace's.

  python -m wnn.control_bench.probes.rival_trace <mpcofA|pid|lqi|mpcofB> --unit 99990101 --eps 0,1 [--T 3.5] [--cell all]
          [--pos-sensor mocap|truth]
  -> data/traceprobe/<k>[-<row>]__<cell><pos>_T<T>_u<unit>.npz (+ the per-episode summary on stdout)
"""
import argparse
import os
import sys

import numpy as np

from wnn.control.tracking import SINK
from wnn.control_bench.probes import scoring_sensor as SS
from wnn.control_bench.probes.trace_probe import C_CRASH, C_EP, C_T, summarize
from wnn.control_bench.scoring import track as TK
from wnn.control_bench.scoring.capture import SinkCall
from wnn.io import research_yaml as ry


def traced_row_a(k, cell, t, laps, unit, eps, att="led"):
	"""track.py's score_rival on one unit, the trace kwargs added to its single scorer call: (trace, sink)."""
	rows = []
	real_call = SinkCall.__call__

	def call(self, *aa, **kk):
		return real_call(self, *aa, **{**kk, "track_trace_out": rows, "track_trace_eps": list(eps)})

	SinkCall.__call__ = call
	real_units = TK.scored_units
	TK.scored_units = lambda: [unit]
	try:
		_, units, _, _ = TK.score_rival(k, cell, t, laps, att=att)
	finally:
		SinkCall.__call__ = real_call
		TK.scored_units = real_units
	import ram_controller as RC
	return np.array(rows, dtype=np.float64).reshape(-1, RC.TRACK_TRACE_ROW), units[0]


def gate_crashed(tr, sink, eps, who):
	"""The trace's D7 crash flag (col 34 on its last row) == the tracking sink's crashed flag, per traced episode."""
	got = {ep: bool(tr[tr[:, C_EP] == ep][-1, C_CRASH]) for ep in eps}
	want = {ep: bool(sink[ep * SINK + 4]) for ep in eps}
	if got != want:
		sys.exit(f"CTRL119 GATE FAIL ({who}): trace crashed flags {got} != sink {want}")


def traced_row_b(cell, t, laps, unit, eps):
	"""The row-B cargo probe with a trace line on one unit: {row: trace} (rows A / B / B88)."""
	from wnn.control_bench.scoring.rowb import read_traces
	TK.score_rowb(cell, t, laps, trace_eps=eps, trace_units=[unit])
	tr = {r: v for (r, u), v in read_traces(TK.rowb_fixture_dir(cell, t)).items() if u == unit}
	if sorted(tr) != ["A", "B", "B88"]:
		sys.exit(f"CTRL119 GATE FAIL: the probe wrote traces for rows {sorted(tr)}, expected A / B / B88")
	return tr


def save(k, cell, t, unit, tr, eps):
	out = os.path.join(TK.data_dir(), "traceprobe")
	os.makedirs(out, exist_ok=True)
	path = os.path.join(out, f"{k}__{cell}{TK.C.pos_sensor_tag()}_T{t:g}_u{unit}.npz")
	np.savez_compressed(path, trace=tr.astype(np.float32), eps=np.array(eps))
	dt = float(tr[1, C_T] - tr[0, C_T]) if len(tr) > 1 else 0.001
	for ep in eps:
		print(f"[trace] {k}", ry.dumps_line({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in summarize(tr, ep, dt).items()}))
	print(f"[trace] -> {path}")


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("k", choices=("mpcofA", "pid", "lqi", "mpcofB"))
	ap.add_argument("--unit", type=int, required=True)
	ap.add_argument("--eps", required=True, help="comma list of episode indices (<= 32)")
	ap.add_argument("--T", type=float, default=3.5)
	ap.add_argument("--cell", choices=("nom", "all"), default="all")
	ap.add_argument("--laps", type=float, default=4.0)
	ap.add_argument("--track-att-ref", choices=("led", "now"), default="led", help="CTRL-117: the rival rows' G5 reference")
	SS.add_arg(ap)
	o = ap.parse_args()
	print(SS.resolve(TK.data_dir(), o.k, o.cell, o.T, o.pos_sensor), flush=True)
	eps = [int(x) for x in o.eps.split(",")]
	if o.k == "mpcofB":
		for row, tr in traced_row_b(o.cell, o.T, o.laps, o.unit, eps).items():
			save(f"mpcofB-{row}", o.cell, o.T, o.unit, tr, eps)
		return
	tr, sink = traced_row_a(o.k, o.cell, o.T, o.laps, o.unit, eps, o.track_att_ref)
	gate_crashed(tr, sink, eps, o.k)
	print(f"[trace] gate ok: crashed flags == the tracking sink on {len(eps)} episodes")
	save(o.k + ("" if o.track_att_ref == "led" else "+att-now"), o.cell, o.T, o.unit, tr, eps)


if __name__ == "__main__":
	main()
