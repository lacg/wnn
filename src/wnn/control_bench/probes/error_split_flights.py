"""CTRL-222: the ordinary-day flights of one controller on PRIVATE drones, split (probes/error_split.py). REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.probes.error_split_flights --who ctrl216_s1 --drones 20 --flights 100 --out DIR          as flown, checked against the scorer
  ... --drones 10 --flights 32 --off tilt_error,noise,..                                              the same flights with one thing taken away at a time

Writes DIR/<who>__<task>__<off>.npz: per flight the parts' mean squares (m2; rad2), means, path ratios and the flight's own draws.
"""
import argparse
import inspect
import os
import time

import numpy as np

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")

from wnn.control_bench.ordinary_day.flyer import TASKS, Flyer  # noqa: E402
from wnn.control_bench.probes import error_split as ES  # noqa: E402

FIRST, ROW, CHUNK, EVERY = 222_500_001, 37, 8, 10
HOLD_FROM_S = 5.0   # the hold is split over its last 5 s; the way in from the start is counted apart
START = ({"x": "init_x", "y": "init_y", "z": "init_z", "vz": "init_vz", "q": "q0", "omega": "omega0"},
	{"x": "s2_init_x", "y": "s2_init_y", "z": "s1_init_z", "vz": "s1_init_vz", "q": "init_qs", "omega": "init_omegas"})   # the two scorers' names for the starts: learned, classical
LOGS = "/Users/lacg/wnn/logs/controller/"
WHO = {**{f"ctrl216_s{s}": Flyer(f"ctrl216_s{s}", seed=s, artifact=f"{LOGS}ctrl216/data/ctrl216r3bfd/ctrl170r3b_s{s}__it15000.npz") for s in (1, 2, 3)},
	**{f"ctrl219_s{s}": Flyer(f"ctrl219_s{s}", seed=s, artifact=f"{LOGS}ctrl219/data/day/ctrl170r3b_s{s}__it15000.npz") for s in (1, 2, 3)},
	**{f"{story}_s{s}": Flyer(f"{story}_s{s}", seed=s, artifact=f"{LOGS}{story}/data/{arm}/ctrl170r3b_s{s}__it15000.npz") for story, arm in (("ctrl208", "ctrl208r3bqd"), ("ctrl223", "ctrl223r3bfqd"), ("ctrl224", "ctrl224r3bfqgd"), ("ctrl225", "ctrl225r3bfqcd"), ("ctrl226", "ctrl226r3bfqwd"), ("ctrl227", "ctrl227r3bfqld"), ("ctrl231", "ctrl231r3bfqmd"), ("ctrl232", "ctrl232r3bfqlhd"), ("ctrl233", "ctrl233r3bfqltd")) for s in (1, 2, 3)},
	"mpcof": Flyer("mpcof", tuned=f"{LOGS}ctrl220/tune_mpcof.yaml", with_sum=True), "pid": Flyer("pid", tuned=f"{LOGS}ctrl220/tune_pid.yaml", with_sum=True),
	"pid_nosum": Flyer("pid_nosum", tuned=f"{LOGS}ctrl220/tune_pid.yaml", with_sum=False)}


def start_names(b: dict) -> dict:
	return START["s2_init_x" in b]


def without(day: list, *prefixes) -> list:
	"""The ordinary day's settings with the fields of these prefixes at zero."""
	from wnn.control import _accel as A
	return [0.0 if n.startswith(prefixes) else v for n, v in zip(A.ordinary_day_fields(), day, strict=True)]


def quiet(sensor) -> list:
	return [0.0] * 4 + list(sensor[4:])


def prompt(sensor) -> list:
	"""The position sensor without its delay and its waiting between samples."""
	return [*sensor[:4], 0.0, 0.0, 0.0, *sensor[7:]]


def changes(b: dict) -> dict:
	"""name -> the scorer arguments that take ONE thing away; b = the call's own. The draws of everything else stay."""
	day, n, still = list(b["ordinary_day"]), len(b[start_names(b)["x"]]), {k: 0.0 for k in ("dist_gyro_sigma", "dist_gyro_bias_walk", "dist_accel_sigma")}
	at = start_names(b)
	tilt, heading, speed, centre, motors = ("att_mean_roll", "att_mean_pitch", "att_std_roll", "att_std_pitch"), ("att_mean_yaw", "att_std_yaw"), ("vel_",), ("cog_",), ("thrust_motor", "gain_motor", "torque_motor", "lag_motor")
	even = [float(np.mean(b["dist_motor_asym"]))] * len(b["dist_motor_asym"])
	out = {"as_flown": {}, "tilt_error": {"ordinary_day": without(day, *tilt)}, "heading_error": {"ordinary_day": without(day, *heading)}, "speed_error": {"ordinary_day": without(day, *speed)},
		"centre_of_gravity": {"ordinary_day": without(day, *centre)}, "uneven_motors": {"ordinary_day": without(day, *motors), "dist_motor_asym": even},
		"noise": {**still, "pos_sensor": quiet(b["pos_sensor"])}, "delay": {"control_latency_ms": None, "pos_sensor": prompt(b["pos_sensor"])},
		"start": {**{at[k]: [0.0] * n for k in ("x", "y", "z", "vz")}, at["q"]: [1.0, 0.0, 0.0, 0.0] * n, at["omega"]: [0.0] * (3 * n)}}
	out["everything"] = {**still, "dist_motor_asym": even, "ordinary_day": without(day, *tilt, *heading, *speed, *centre, *motors), "control_latency_ms": None, "pos_sensor": None}
	return out


def draws(b: dict, flights: int) -> dict:
	"""What the day drew for each flight (ordinary_day.rs OrdinaryDay::draw), by the wheel's own random numbers. Degrees, m/s, mm."""
	from wnn.control import _accel as A
	f = dict(zip(A.ordinary_day_fields(), b["ordinary_day"], strict=True))
	seeds = [A.disturbance_episode_seed(int(b["dist_seed"]), e) for e in range(flights)]
	u = lambda k, i: np.array([A.counter_rng_uniform(s, 0, 0, 16, k, i) for s in seeds])  # noqa: E731
	normal = lambda k: np.sqrt(-2 * np.log(1 - u(k, 1))) * np.cos(2 * np.pi * u(k, 2))  # noqa: E731
	out = {}
	for i, a in enumerate(("roll", "pitch", "yaw")):
		out[f"att_{a}"] = np.clip(f[f"att_mean_{a}"] + f[f"att_std_{a}"] * normal(30 + 2 * i), -f[f"att_clip_{a}"], f[f"att_clip_{a}"])
	for i, a in enumerate("xyz"):
		out[f"vel_{a}"] = f[f"vel_mean_{a}"] + f[f"vel_std_{a}"] * normal(40 + i)
	for i, a in enumerate("xy"):
		out[f"cog_{a}"] = 1000 * f[f"cog_{a}_m"] * (2 * u(24 + i, 0) - 1)
	push = np.array([(1 + f["thrust_motor"] * (2 * u(1 + m, 0) - 1)) * b["dist_motor_asym"][m] for m in range(4)])
	out["uneven_roll"], out["uneven_pitch"] = (np.array(s) @ push / push.sum(0) for s in ([1, -1, -1, 1], [-1, -1, 1, 1]))
	return out


class Flights:
	def __init__(self, who: str, task: str, drone: int):
		self.who, self.task, self.drone = who, task, drone
		self.call = WHO[who].call("day", task, drone)
		signature = inspect.signature(self.call.real)
		self.named = dict(signature.bind(*self.call.args, **self.call.kwargs).arguments)
		self.period = None if task == "hold" else float(task)

	def rows(self, change: dict, flights: int):
		"""(flight, its trace rows) one after another; a few flights in memory at a time."""
		for i in range(0, flights, CHUNK):
			part, out = list(range(i, min(i + CHUNK, flights))), []
			self.call.real(**{**self.named, **change, "track_trace_out": out, "track_trace_eps": part, "track_trace_only": True})
			t = np.array(out).reshape(-1, ROW)
			del out
			yield from ((f, t[t[:, 1] == f]) for f in part)

	def path(self, k) -> tuple:
		"""(thrust axis the task needs at steps k)."""
		if self.period is None:
			return np.tile([0.0, 0.0, 1.0], (len(k), 1))
		table = np.array(self.named["track"][0]).reshape(-1, 6)[k]
		return ES.path_axis(table[:, 4:6], table[:, 2:4], float(self.named["rotor_drag"]))

	def one(self, r) -> dict:
		"""One flight's numbers: the scorer's own (from every step) and the split (every 10 ms)."""
		steps, k, e = int(self.named["steps"]), r[:, 2].astype(int), r[:, 13:16]
		true, need = ES.thrust_axis(r[:, 24:28]), self.path(k)
		wrong = ES.lean(true, need)   # needed minus flown, as e
		angle, far = np.degrees(np.linalg.norm(wrong, axis=1)), np.linalg.norm(e, axis=1)
		hold = self.period is None
		start = int(np.ceil(0.8 * steps)) if hold else 0
		scored = far.mean() if hold else np.sqrt((far[k > self.named["track"][3]] ** 2).mean())
		lost = bool(len(r) < steps or far.max() > 1.0)
		at = np.flatnonzero(k > (HOLD_FROM_S * 1000 if hold else self.named["track"][3]))[EVERY - 1::EVERY]
		if lost:
			return dict(lost=True)
		t, up = r[at, 3], np.tile([0.0, 0.0, 1.0], (len(at), 1))
		wanted_lean = ES.lean(up, need[at])[:, [1, 0, 2]]   # world y rotation = lean along x, so column 0 is the lean along x
		p, a = ES.split(t, e[at], r[at, 10:13], self.period), ES.split(t, wrong[at][:, [1, 0, 2]], wanted_lean, self.period)
		cuts = {f"{n}_fast_{c}": ES.split(t, x, w, self.period, c)["ms"][5].sum() for c in (0.5, 2.0) for n, x, w in (("pos", e[at], r[at, 10:13]), ("tilt", wrong[at][:, [1, 0, 2]], wanted_lean))}
		laps = [float((far[(k > 1000) & (k <= 1000 + 1000 * self.period)] ** 2).mean())] if not hold else [float((far[k <= 1000 * HOLD_FROM_S] ** 2).mean())]
		return dict(lost=False, scored=scored, angle=angle[start:].mean(), pos_ms=p["ms"], pos_mean=p["mean"], pos_ratio=p["ratio"], tilt_ms=a["ms"], tilt_mean=a["mean"], tilt_ratio=a["ratio"],
			first_ms=laps[0], whole_ms=float((far ** 2).mean()), far_med=float(np.median(far[at])), **cuts)

	def measure(self, name: str, flights: int) -> list:
		b = inspect.signature(self.call.real).bind(*self.call.args, **self.call.kwargs)
		b.apply_defaults()
		change, drawn = changes(b.arguments)[name], draws(b.arguments, flights)
		return [dict(self.one(r), drone=self.drone, flight=f, **{k: v[f] for k, v in drawn.items()}) for f, r in self.rows(change, flights)]


def checked(who: str, task: str, drone: int, found: list) -> tuple:
	"""The largest relative difference from the normal scorer's position number and tilt on this drone (100 flights)."""
	want, _ = WHO[who].fly("day", task, drone)
	kept = [f for f in found if not f["lost"]]
	pos = want["pos"] if task == "hold" else want["rmse3"]
	got = np.mean([f["scored"] for f in kept]), np.mean([f["angle"] for f in kept])
	if want["lost"] or len(kept) != len(found):
		return want["lost"], len(found) - len(kept), float("nan"), float("nan")
	return want["lost"], len(found) - len(kept), abs(got[0] / pos - 1), abs(got[1] / want["tilt"] - 1)


def run(o, who: str, task: str, name: str) -> None:
	path = os.path.join(o.out, f"{who}__{task}__{name}.npz")
	if os.path.exists(path):
		return
	t0, found, checks = time.time(), [], []
	for d in range(FIRST, FIRST + o.drones):
		mine = Flights(who, task, d).measure(name, o.flights)
		found += mine
		if name == "as_flown" and o.flights == 100:
			checks.append(checked(who, task, d, mine))
	kept = [f for f in found if not f["lost"]]
	np.savez_compressed(path, lost=len(found) - len(kept), checks=np.array(checks, float), **{k: np.array([f[k] for f in kept]) for k in kept[0] if k != "lost"})
	worst = np.nanmax(np.array(checks, float)[:, 2:], 0) if checks else "-"
	print(f"[ctrl222] {who} {task} {name}: {len(kept)} of {len(found)} kept | scored {np.mean([f['scored'] for f in kept]):.4f} m {np.mean([f['angle'] for f in kept]):.3f} deg | check {worst} | {time.time() - t0:.0f} s", flush=True)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--who", required=True)
	ap.add_argument("--tasks", default=",".join(TASKS))
	ap.add_argument("--drones", type=int, default=20)
	ap.add_argument("--flights", type=int, default=100)
	ap.add_argument("--off", default="as_flown")
	ap.add_argument("--out", required=True)
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("ctrl222: set ALLIN_POS_SENSOR=mocap (the standard read)")
	os.makedirs(o.out, exist_ok=True)
	for who in o.who.split(","):
		for task in o.tasks.split(","):
			for name in o.off.split(","):
				run(o, who, task, name)


if __name__ == "__main__":
	main()
