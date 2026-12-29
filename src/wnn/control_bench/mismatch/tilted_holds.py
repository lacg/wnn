"""CTRL-216 (docs/ctrl216_finer_cuts_holds.md): from how large a starting tilt does a R3-B memory still recover the hold? REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.mismatch.tilted_holds --memory ctrl198:cuts:1 --out DIR

The first DRONES drones of `lost_holds.FRESH`, every random draw as in `lost_holds fly`; only the start changes: at the target, not rotating, tilted by a fixed angle about a horizontal axis that turns evenly over the flights.
Lost = more than 1 m from the target at any step; away = more than 1 m from it at the last step.
"""
import argparse
import os

import numpy as np

from wnn.control_bench.mismatch.lost_holds import FRESH, Holds

DRONES, TILTS = 20, (0, 10, 20, 30, 40, 50, 60)


def tilted(degrees: float, n: int) -> dict:
	"""The scorer's start arguments: n flights at the target, at rest, tilted by `degrees` about n evenly spread horizontal axes."""
	half, axis = np.radians(degrees) / 2, 2 * np.pi * np.arange(n) / n
	q = np.stack([np.full(n, np.cos(half)), np.sin(half) * np.cos(axis), np.sin(half) * np.sin(axis), np.zeros(n)], 1)
	return dict(q0=[float(v) for v in q.ravel()], omega0=[0.0] * (3 * n), **{k: [0.0] * n for k in ("init_x", "init_y", "init_z", "init_vz")})


def main():
	from wnn.io import research_yaml as ry
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--memory", required=True)
	ap.add_argument("--out", required=True)
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("tilted_holds: set ALLIN_POS_SENSOR=mocap (the standard read)")
	h, lost = Holds(o.memory), {d: [] for d in TILTS}
	far = {d: [] for d in TILTS}
	for u in FRESH[:DRONES]:
		c, b = h.call(u)
		for d in TILTS:
			s = h.sink(c, tilted(d, int(b["num_episodes"])))
			lost[d].append(int((s[:, 4] > 0).sum()))
			far[d].append(float(np.median(s[:, 3])))
	total = {d: sum(v) for d, v in lost.items()}
	ry.dump(dict(memory=h.name, drones=list(FRESH[:DRONES]), flights_per_drone=int(b["num_episodes"]), lost=lost, median_largest_distance_m=far), os.path.join(o.out, f"tilted_{h.name}.yaml"))
	print(f"[ctrl216] {h.name}: lost of {DRONES * int(b['num_episodes'])} by starting tilt {total}", flush=True)


if __name__ == "__main__":
	main()
