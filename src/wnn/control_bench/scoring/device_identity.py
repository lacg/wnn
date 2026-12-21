"""CTRL-173 (ABI 114): the all-in cache row is byte-identical whichever device scored it.

  python -m wnn.control_bench.scoring.device_identity <controller> <cell> <seconds> [--units N]

Scores the first N TEST units (default 1) of a registry WNN through long_score.score_wnn on the CPU scorer
(score_controllers_cpu, the published caches') and on the Metal scorer (score_controllers_metal), and compares the
per-unit cache rows (long_score.COLUMNS) as raw float64 bytes (NaN canonical). Exit 0 = identical, 2 = they differ.
REPORT-ONLY; writes nothing. Light: one unit = one scorer call per device.
"""
import argparse
import sys

import numpy as np

from wnn.control_bench.scoring import long_score as L
from wnn.control_bench.scoring.published import UNITS


def canonical(a):
	"""The row's bytes with every NaN mapped to one pattern (a NaN's payload is not a measurement)."""
	b = np.array(a, dtype=np.float64)
	b[np.isnan(b)] = np.nan
	return b.tobytes()


def main(argv=None):
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("controller")
	ap.add_argument("cell")
	ap.add_argument("seconds", type=float)
	ap.add_argument("--units", type=int, default=1)
	a = ap.parse_args(argv)
	units = UNITS[:a.units]
	rows = {d: L.score_wnn(a.controller, a.cell, a.seconds, device=d, units=units)[3] for d in ("cpu", "gpu")}
	same = canonical(rows["cpu"]) == canonical(rows["gpu"])
	for d, r in rows.items():
		print(f"[device-identity] {d}: " + " ".join(f"{c}={v:.17g}" for c, v in zip(L.COLUMNS, r[0])))
	print(f"[device-identity] {a.controller} {a.cell} {a.seconds:g}s units {list(units)}: "
		  f"{'BYTE-IDENTICAL' if same else 'DIFFER'}")
	return 0 if same else 2


if __name__ == "__main__":
	sys.exit(main())
