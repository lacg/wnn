"""CTRL-101 trace probe (REPORT-ONLY, Luiz 02/12): climb vs sink + the thrust command around tracking crashes.

Re-scores ONE unit through track.py's own score_wnn (the production scorer call, unchanged) with the ABI-79
opt-in per-step trace (score_controllers_cpu track_trace_out / track_trace_eps; row layout =
ram_controller.TRACK_TRACE_ROW, see controller/track_trace.rs; 36 since ABI 81 — col 35 = att err appended). Gate: the traced episodes' crashed flags must
equal the fail-probe dump of the same (controller, cell, T, sensor, unit).

CTRL-127: the trace is scored on the production read's position sensor (probes/scoring_sensor.resolve: --pos-sensor,
else ALLIN_POS_SENSOR, else the sensor of the controller's own track cache) and gated against the fail-probe dump of
THAT sensor (fail_probe.existing); before, a by-hand run scored the truth against a mocap dump and "failed".

  python -m wnn.control_bench.probes.trace_probe <controller> --unit 99990127 --eps 0,5,6,1,2 [--T 15] [--cell nom] [--clamp]
          [--pos-sensor mocap|truth]
  -> data/traceprobe/<k>__<cell><pos>_T<T>_u<unit>.npz + a per-episode summary on stdout
"""
import argparse
import os
import sys

import numpy as np

from wnn.control.tracking import SINK
from wnn.control_bench.probes import fail_probe as FP
from wnn.control_bench.probes import scoring_sensor as SS
from wnn.control_bench.scoring import track as TK
from wnn.control_bench.scoring.capture import SinkCall
from wnn.io import research_yaml as ry

# row layout (controller/track_trace.rs; 35 floats on ABI 79-80, 36 since ABI 81: col 35 = att err rad)
C_EP, C_K, C_T = 1, 2, 3
C_X, C_Y, C_Z, C_VX, C_VY, C_VZ = 4, 5, 6, 7, 8, 9
C_ZREF = 12
C_EX, C_EY, C_EZ = 13, 14, 15
C_SPT = 16
C_PWM = slice(20, 24)
C_ROLL, C_PITCH = 28, 29
C_ANCHOR, C_ALTERR, C_ZMEAS, C_INWIN, C_CRASH = 30, 31, 32, 33, 34


def traced(k, cell, t, laps, clamp, unit, eps):
	"""track.py's score_wnn on one unit, with the trace kwargs added to its single scorer call."""
	rows = []
	real_call = SinkCall.__call__

	def call(self, *aa, **kk):
		kk = {**kk, "track_trace_out": rows, "track_trace_eps": list(eps)}
		return real_call(self, *aa, **kk)

	real_units = TK.scored_units
	SinkCall.__call__ = call
	TK.scored_units = lambda: [unit]
	try:
		_, units, _, _ = TK.score_wnn(k, cell, t, laps, clamp)
	finally:   # both patches restored (the unit patch used to leak: a 2nd call in-process scored one unit)
		SinkCall.__call__ = real_call
		TK.scored_units = real_units
	import ram_controller as RC
	return np.array(rows, dtype=np.float64).reshape(-1, RC.TRACK_TRACE_ROW), units[0]


def summarize(tr, ep, dt):
	r = tr[tr[:, C_EP] == ep]
	cr = np.nonzero(r[:, C_CRASH] > 0)[0]
	i = cr[0] if len(cr) else len(r) - 1
	w = r[max(0, i - int(2.0 / dt)):i + 1]   # the 2 s before the crash (or the episode end)
	tilt = np.degrees(np.hypot(r[:, C_ROLL], r[:, C_PITCH]))
	ez = r[i, C_EZ]
	return dict(ep=int(ep), crashed=bool(len(cr)), t_end=float(r[i, C_T]),
	            ez_end=float(ez), direction=("SINK (below ref)" if ez > 0 else "CLIMB (above ref)") if len(cr) else "-",
	            exy_end=float(np.hypot(r[i, C_EX], r[i, C_EY])), vz_end=float(r[i, C_VZ]),
	            T_sp_mean_2s=float(np.nanmean(w[:, C_SPT])), T_sp_end=float(r[i, C_SPT]),
	            T_sp_min_2s=float(np.nanmin(w[:, C_SPT])), T_sp_max_2s=float(np.nanmax(w[:, C_SPT])),
	            pwm_mean_2s=float(w[:, C_PWM].mean()), anchor=float(r[i, C_ANCHOR]),
	            tilt_max_2s=float(tilt[max(0, i - int(2.0 / dt)):i + 1].max()), tilt_end=float(tilt[i]),
	            alt_err_fed_end=float(r[i, C_ALTERR]))


def gate(k, cell, t, unit, eps, sink):
	"""The traced episodes' crashed flags (the scorer's own sink) == the same-sensor fail-probe dump."""
	fp = FP.existing(k, cell, t)
	if fp is None:
		return f"[trace] gate n/a: no {k} {cell} T={t:g} fail-probe dump on this sensor ('{TK.C.pos_sensor_tag()}')"
	bad = mismatches(ry.load(fp)["episodes"], unit, eps, sink)
	if bad:
		sys.exit(f"TRACE GATE FAIL: crashed flags differ from the fail-probe dump {os.path.basename(fp)} on eps {bad}")
	return f"[trace] gate ok: crashed flags == fail-probe dump {os.path.basename(fp)} on {len(eps)} episodes"


def mismatches(dump_eps, unit, eps, sink):
	want = {e["ep"]: e["crashed"] for e in dump_eps if e["unit"] == unit}
	return [ep for ep in eps if want.get(ep) != bool(sink[ep * SINK + 4])]


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("k")
	ap.add_argument("--unit", type=int, required=True)
	ap.add_argument("--eps", required=True, help="comma list of episode indices (<= 32)")
	ap.add_argument("--T", type=float, default=15.0)
	ap.add_argument("--cell", choices=("nom", "all"), default="nom")
	ap.add_argument("--laps", type=float, default=4.0)
	ap.add_argument("--clamp", type=float, default=None)
	SS.add_arg(ap)
	o = ap.parse_args()
	print(SS.resolve(TK.data_dir(), o.k, o.cell, o.T, o.pos_sensor), flush=True)
	eps = [int(x) for x in o.eps.split(",")]
	tr, sink = traced(o.k, o.cell, o.T, o.laps, o.clamp, o.unit, eps)
	print(gate(o.k, o.cell, o.T, o.unit, eps, sink))
	out = os.path.join(TK.data_dir(), "traceprobe")
	os.makedirs(out, exist_ok=True)
	path = os.path.join(out, f"{o.k}__{o.cell}{TK.C.pos_sensor_tag()}_T{o.T:g}_u{o.unit}.npz")
	np.savez_compressed(path, trace=tr.astype(np.float32), eps=np.array(eps))
	dt = float(tr[1, C_T] - tr[0, C_T]) if len(tr) > 1 else 0.001
	for ep in eps:
		print("[trace]", ry.dumps_line({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in summarize(tr, ep, dt).items()}))
	print(f"[trace] -> {path}")


if __name__ == "__main__":
	main()
