"""CTRL-222: does a R3-B memory have a deadband in position? Two interventions on PRIVATE drones (docs/ctrl222_error_split.md). REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.probes.position_response order --who ctrl216_s1 --out DIR
  ... rest --who ctrl216_s1 --out DIR

order: inputs the memory itself read on ordinary-day holds (5 to 10 s), ONE thing replaced: its sideways position error, in the position rows and in the lean hint that is
       built from it (or in one of the two alone). The answer is the controller's own (WnnController.decide_from_features): how much it changes the ordered turn rate.
rest:  20 s holds from the target. A constant tilt-sensor error of known size is a constant sideways push g x angle; where the drone comes to rest is where the
       memory's own pull equals it. And, without any such error, holds begun off the target: where does it stop?
"""
import argparse
import os

import numpy as np

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")

from wnn.control_bench.probes.error_split_flights import FIRST, WHO, Flights, start_names, without  # noqa: E402

G = 9.81
AXES = {"x": ("e_x", "pitch_err", 1.0, 2), "y": ("e_y", "roll_err", -1.0, 1)}   # position row, lean row, sign of the lean per metre (ideal_tilt.rs), ordered rate (T, p, q, r)
TWINS = ("", "_o", "_m")
PLACES = np.round(np.concatenate([-np.array([0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.075, 0.05, 0.025, 0.01]), [0.0], np.array([0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5])]), 3)
PUSHES_DEG = (-2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
STARTS_M = (-0.5, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.5)
CONTEXT_FLIGHTS, CONTEXTS, REST_DRONES, REST_FLIGHTS, REST_S = 20, 200, 3, 16, 20


def moved(f, names: list, axis: str, place: float, what: str):
	"""Feature vector f with the position error of `axis` at `place` (m): in its own rows, in the lean hint, or both."""
	row, lean, sign, _ = AXES[axis]
	out, shift = np.array(f, np.float32), sign * (place - f[names.index(row)]) / G
	for t in TWINS:
		if what != "hint" and row + t in names:
			out[names.index(row + t)] = place
		if what != "rows" and lean + t in names:
			out[names.index(lean + t)] += shift
	return out


def contexts(who: str) -> tuple:
	"""(names, controller, feature vectors read on ordinary-day holds)."""
	from wnn.control import _accel as A
	from wnn.control.feature_layout import feature_names
	from wnn.control_bench.teacher_free import run_setup as S
	from wnn.control_bench.teacher_free.sum_range import controller_of, on_the_day
	from wnn.control_bench.teacher_free.val_gate import trained_genome
	import dataclasses as dc
	f = WHO[who]
	run = S.setup("r3b", f.seed, log=lambda *_: None, **{**S.inputs_of(f.artifact), "hold": False})
	run = dc.replace(run, genome=trained_genome(run, f.artifact)[0])
	c, packed, rows = controller_of(run), on_the_day(run, "hold", 10), []
	for i in range(CONTEXT_FLIGHTS):
		x = np.array(A.sample_student_features(c, packed, 1, FIRST + i)).T
		if len(x) == 10000:
			rows.append(x[5000::5000 * CONTEXT_FLIGHTS // CONTEXTS])
	return feature_names(run.spec), controller_of(run), np.concatenate(rows)


def order(who: str, out: str) -> None:
	names, c, seen = contexts(who)
	gyro = seen[:, [names.index(f"gyro_{a}") for a in "xyz"]].astype(float)
	found = {"places": PLACES, "seen_e_x": seen[:, names.index("e_x")], "seen_e_y": seen[:, names.index("e_y")]}
	for axis, (_, _, _, rate) in AXES.items():
		for what in ("both", "rows", "hint"):
			found[f"{axis}_{what}"] = np.array([[c.decide_from_features(moved(f, names, axis, p, what).tolist(), g.tolist(), None)[2][rate] for p in PLACES] for f, g in zip(seen, gyro)])
	np.savez_compressed(os.path.join(out, f"order_{who}.npz"), **found)
	for axis in AXES:
		m = found[f"{axis}_both"].mean(0)
		print(f"[ctrl222] {who} ordered rate step on {axis}, rad/s: " + " ".join(f"{p:g}:{v:+.3f}" for p, v in zip(PLACES, m)), flush=True)


def longer(track: tuple) -> tuple:
	"""The hold's reference table (all zeros: stay at the target) made long enough for REST_S."""
	if any(track[0]):
		raise ValueError("ctrl222: this hold's reference is not zero, so it cannot be made longer with zeros")
	return ([0.0] * (len(track[0]) + 6 * 1000 * (REST_S - 10)), *track[1:])


def at_rest(fl: Flights, change: dict) -> np.ndarray:
	"""(flights, 3): the mean position error over the last 5 s; NaN = lost."""
	change = {**change, "track": longer(fl.named["track"])}
	rows = [(r, len(r) == REST_S * 1000 and np.linalg.norm(r[:, 13:16], axis=1).max() < 3.0) for _, r in fl.rows({**change, "steps": REST_S * 1000}, REST_FLIGHTS)]
	return np.array([r[-5000:, 13:16].mean(0) if ok else np.full(3, np.nan) for r, ok in rows])


def rest(who: str, out: str) -> None:
	from wnn.control import _accel as A
	fields, found = list(A.ordinary_day_fields()), {"pushes_deg": PUSHES_DEG, "starts_m": STARTS_M}
	pushed, begun = {a: [] for a in AXES}, {a: [] for a in AXES}
	for d in range(FIRST, FIRST + REST_DRONES):
		fl = Flights(who, "hold", d)
		at = start_names(fl.named)
		n = len(fl.named[at["x"]])
		calm = without(list(fl.named["ordinary_day"]), "att_mean", "att_std", "vel_")
		centred = {**{at[k]: [0.0] * n for k in ("x", "y", "z", "vz")}, at["q"]: [1.0, 0.0, 0.0, 0.0] * n, at["omega"]: [0.0] * (3 * n)}
		for axis, name in (("x", "att_mean_pitch"), ("y", "att_mean_roll")):
			i = fields.index(name)
			pushed[axis].append([at_rest(fl, {**centred, "ordinary_day": [*calm[:i], p, *calm[i + 1:]]}) for p in PUSHES_DEG])
			begun[axis].append([at_rest(fl, {**centred, "ordinary_day": calm, at[axis]: [s] * n}) for s in STARTS_M])
	for a in AXES:
		found[f"pushed_{a}"], found[f"begun_{a}"] = np.concatenate(pushed[a], 1), np.concatenate(begun[a], 1)   # (setting, flights, 3)
		k = "xy".index(a)
		print(f"[ctrl222] {who} rest on {a}, m, by push in deg: " + " ".join(f"{p:g}:{v:+.3f}" for p, v in zip(PUSHES_DEG, np.nanmean(found[f'pushed_{a}'][:, :, k], 1)))
			+ " | by start in m: " + " ".join(f"{p:g}:{v:+.3f}" for p, v in zip(STARTS_M, np.nanmean(found[f'begun_{a}'][:, :, k], 1))), flush=True)
	np.savez_compressed(os.path.join(out, f"rest_{who}.npz"), **found)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("what", choices=("order", "rest"))
	ap.add_argument("--who", required=True)
	ap.add_argument("--out", required=True)
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("ctrl222: set ALLIN_POS_SENSOR=mocap (the standard read)")
	os.makedirs(o.out, exist_ok=True)
	for who in o.who.split(","):
		{"order": order, "rest": rest}[o.what](who, o.out)


if __name__ == "__main__":
	main()
