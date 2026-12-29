"""CTRL-216 (docs/ctrl216_finer_cuts_holds.md): the holds a R3-B memory loses when the constant roll and pitch push is the CTRL-219 ordinary day's instead of the standard read's. REPORT-ONLY, no training.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.mismatch.day_push_holds --memory ctrl198:cuts:1 --out DIR

The drones and flights of `lost_holds fly`, with three changes: each drone's four motor factors carry the ordinary day's wear (0 to 15 % per motor), motor spread (+-3 %) and centre of gravity (+-2 mm forward and sideways);
the hover command has no error; the mass is within +-10 %. Lag, inertia and the 8 to 12 ms delay are already the same. NOT carried: battery, attitude and velocity error, drag, the motors' own lag and torque spread.
A centre of gravity c away turns the drone with c x thrust, as motors that differ by c / (motor distance) do, so it is written into the same four factors.
"""
import argparse
import os

import numpy as np

from wnn.control_bench.mismatch.lost_holds import FRESH, Holds

WEAR, SPREAD, OFFSET_M, MOTOR_M, MASS = 0.15, 0.03, 0.002, 0.0325, 0.10   # ordinary_day/condition.py; MOTOR_M = a CF2.1 motor's distance from the centre along x and y
ROLL, PITCH = np.array([1, -1, -1, 1]), np.array([-1, -1, 1, 1])


def day_factors(drone_seeds) -> np.ndarray:
	"""(drones, 4): thrust factor of each motor on the ordinary day, the centre of gravity included."""
	out = []
	for s in drone_seeds:
		r = np.random.default_rng([216, int(s)])
		a = (1 - WEAR * r.random(4)) * (1 + SPREAD * r.uniform(-1, 1, 4))
		c = OFFSET_M * r.uniform(-1, 1, 2) / MOTOR_M
		out.append(a * (1 + c[0] * ROLL + c[1] * PITCH))
	return np.array(out)


def main():
	from wnn.io import research_yaml as ry
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--memory", required=True)
	ap.add_argument("--out", required=True)
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("day_push_holds: set ALLIN_POS_SENSOR=mocap (the standard read)")
	h, factors, lost, far = Holds(o.memory), day_factors(FRESH), [], []
	for u, a in zip(FRESH, factors, strict=True):
		c, b = h.call(u)
		mass = np.array(b["ep_mass"]) / b["anchor_mass"]
		mild = 1 + (mass - 1) * MASS / np.abs(mass - 1).max()
		s = h.sink(c, {"dist_motor_asym": [float(v) for v in a], "ep_collective_frac": [0.0] * len(mass), "ep_mass": [float(v) for v in mild * b["anchor_mass"]]})
		lost.append(int((s[:, 4] > 0).sum()))
		far.append(float(np.median(s[:, 3])))
	ry.dump(dict(memory=h.name, drones=list(FRESH), factors=factors.round(4).tolist(), lost=lost, median_largest_distance_m=far), os.path.join(o.out, f"day_push_{h.name}.yaml"))
	print(f"[ctrl216] {h.name}: ordinary-day push, lost {sum(lost)} of {len(FRESH) * len(mass)}, on {sum(n > 0 for n in lost)} drones", flush=True)


if __name__ == "__main__":
	main()
