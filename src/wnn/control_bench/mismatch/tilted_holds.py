"""CTRL-216 (docs/ctrl216_finer_cuts_holds.md): how many holds does a R3-B memory lose against ONE property set to a level? REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.mismatch.tilted_holds --memory ctrl198:cuts:1 --out DIR [--sweep tilt|delay]

Drones of `lost_holds.FRESH`, every random draw as in `lost_holds fly`.
tilt  = the first DRONES drones start at the target, not rotating, tilted by a fixed angle about a horizontal axis that turns evenly over the flights.
delay = the standard starts, every flight with the same command delay, on the UNEVEN drones whose wear turns them the most about roll and pitch (chosen by wear alone).
Lost = more than 1 m from the target at any step.
"""
import argparse
import os

import numpy as np

from wnn.control_bench.mismatch.lost_holds import FRESH, Holds

DRONES, TILTS, UNEVEN, DELAYS = 20, (0, 10, 20, 30, 40, 50, 60), 40, (0, 4, 8, 12, 16)


def tilted(degrees: float, n: int) -> dict:
	"""The scorer's start arguments: n flights at the target, at rest, tilted by `degrees` about n evenly spread horizontal axes."""
	half, axis = np.radians(degrees) / 2, 2 * np.pi * np.arange(n) / n
	q = np.stack([np.full(n, np.cos(half)), np.sin(half) * np.cos(axis), np.sin(half) * np.sin(axis), np.zeros(n)], 1)
	return dict(q0=[float(v) for v in q.ravel()], omega0=[0.0] * (3 * n), **{k: [0.0] * n for k in ("init_x", "init_y", "init_z", "init_vz")})


def uneven(asym) -> np.ndarray:
	"""Size of the roll and pitch push of each drone's motor wear, as a share of its thrust (drones x 4 motors, X frame)."""
	a = np.asarray(asym, float)
	return np.hypot(a @ [1, -1, -1, 1], a @ [-1, -1, 1, 1]) / a.sum(1)


def most_uneven(h: Holds) -> list:
	size = uneven([h.call(u)[1]["dist_motor_asym"] for u in FRESH])
	return [FRESH[i] for i in np.argsort(-size)[:UNEVEN]]


def main():
	from wnn.io import research_yaml as ry
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--memory", required=True)
	ap.add_argument("--out", required=True)
	ap.add_argument("--sweep", choices=("tilt", "delay"), default="tilt")
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("tilted_holds: set ALLIN_POS_SENSOR=mocap (the standard read)")
	h = Holds(o.memory)
	drones, levels = (FRESH[:DRONES], TILTS) if o.sweep == "tilt" else (most_uneven(h), DELAYS)
	lost, far = {d: [] for d in levels}, {d: [] for d in levels}
	for u in drones:
		c, b = h.call(u)
		for d in levels:
			s = h.sink(c, tilted(d, int(b["num_episodes"])) if o.sweep == "tilt" else {"control_latency_ms": (float(d), float(d))})
			lost[d].append(int((s[:, 4] > 0).sum()))
			far[d].append(float(np.median(s[:, 3])))
	total = {d: sum(v) for d, v in lost.items()}
	ry.dump(dict(memory=h.name, sweep=o.sweep, drones=list(drones), flights_per_drone=int(b["num_episodes"]), lost=lost, median_largest_distance_m=far), os.path.join(o.out, f"{o.sweep}_{h.name}.yaml"))
	print(f"[ctrl216] {h.name}: lost of {len(drones) * int(b['num_episodes'])} by {o.sweep} {total}", flush=True)


if __name__ == "__main__":
	main()
