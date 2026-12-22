"""CTRL-173 (controller ABI 114 / 115): a cache row is byte-identical whichever device scored it.

  python -m wnn.control_bench.scoring.device_identity <controller> <cell> <seconds> [--units N]
  python -m wnn.control_bench.scoring.device_identity <controller> <cell> --track T [--laps L] [--units N]

Scores the first N TEST units (default 1) of a registry WNN on the CPU scorer (score_controllers_cpu, the published
caches') and on the Metal scorer (score_controllers_metal), and compares the per-unit cache inputs as raw float64
bytes (NaN canonical). All-in (seconds): long_score.score_wnn's per-unit row (long_score.COLUMNS). Figure-8 (--track
T): track.score_wnn's per-unit tracking sink (every episode's floats) and its (err, steady, trk_fail) metrics — what
the track cache summarizes. Exit 0 = identical, 2 = they differ. REPORT-ONLY; writes nothing.
"""
import argparse
import sys

import numpy as np

from wnn.control_bench.scoring import long_score as L
from wnn.control_bench.scoring.published import UNITS


def canonical(a):
	"""The values' bytes with every NaN mapped to one pattern (a NaN's payload is not a measurement)."""
	b = np.array(a, dtype=np.float64)
	b[np.isnan(b)] = np.nan
	return b.tobytes()


def allin_identity(controller, cell, seconds, units):
	"""The all-in long-score row on both devices."""
	rows = {d: L.score_wnn(controller, cell, seconds, device=d, units=units)[3] for d in ("cpu", "gpu")}
	same = canonical(rows["cpu"]) == canonical(rows["gpu"])
	for d, r in rows.items():
		print(f"[device-identity] {d}: " + " ".join(f"{c}={v:.17g}" for c, v in zip(L.COLUMNS, r[0])))
	print(f"[device-identity] {controller} {cell} {seconds:g}s units {list(units)}: {'BYTE-IDENTICAL' if same else 'DIFFER'}")
	return 0 if same else 2


def metric_floats(metrics):
	"""(err, steady, trk_fail) per unit as floats (trk_fail None without a frozen bar -> NaN)."""
	return [np.nan if v is None else float(v) for m in metrics for v in m]


def track_identity(controller, cell, t, laps, units):
	"""The figure-8 read on both devices: every unit's tracking sink and its (err, steady, trk_fail) metrics."""
	from wnn.control_bench.scoring import track as T
	out = {d: T.score_wnn(controller, cell, t, laps, device=d, unit_seeds=units) for d in ("cpu", "gpu")}
	for d, (_, sinks, metrics, _) in out.items():
		flat = [v for s in sinks for v in s]
		print(f"[device-identity] {d}: sink floats {len(flat)} sum {sum(flat):.17g} metrics {metrics}")
	(_, cs, cm, _), (_, gs, gm, _) = out["cpu"], out["gpu"]
	same = len(cs) == len(gs) and all(canonical(a) == canonical(b) for a, b in zip(cs, gs))
	same = same and canonical(metric_floats(cm)) == canonical(metric_floats(gm))
	print(f"[device-identity] {controller} {cell} fig8 T={t:g} laps {laps} units {list(units)}: {'BYTE-IDENTICAL' if same else 'DIFFER'}")
	return 0 if same else 2


def main(argv=None):
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("controller")
	ap.add_argument("cell")
	ap.add_argument("seconds", type=float, nargs="?")
	ap.add_argument("--track", type=float, default=None, help="figure-8 period T (s): the tracking read")
	ap.add_argument("--laps", type=int, default=4)
	ap.add_argument("--units", type=int, default=1)
	a = ap.parse_args(argv)
	units = UNITS[:a.units]
	if a.track is not None:
		return track_identity(a.controller, a.cell, a.track, a.laps, units)
	if a.seconds is None:
		ap.error("seconds (all-in) or --track T (figure-8)")
	return allin_identity(a.controller, a.cell, a.seconds, units)


if __name__ == "__main__":
	sys.exit(main())
