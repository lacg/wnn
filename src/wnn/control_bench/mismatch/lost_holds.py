"""CTRL-216 (docs/ctrl216_finer_cuts_holds.md): which holds a R3-B memory loses, on which drones, and which property of the drone the loss needs. REPORT-ONLY.

  ALLIN_POS_SENSOR=mocap python -m wnn.control_bench.mismatch.lost_holds fly   --memory ctrl198:cuts:1 --out DIR          all flights of the fresh drones: lost or kept
  ... repair --memory ctrl198:cuts:1 --out DIR --flights FILE   the listed flights again, one property at a time made nominal
  ... trace  --memory ctrl198:cuts:1 --out DIR --flights FILE   their per-step traces, 5 ms apart

A memory is STORY:FOLDER:SEED below logs/controller. `fly` uses drones outside TEST, VAL and training. Lost = more than 1 m from the target at any step.
"""
import argparse
import inspect
import os

import numpy as np

os.environ.setdefault("WNN_CONTROLLER_GPU_EVAL", "0")

FRESH = tuple(range(99770101, 99770301))
CELL, SECONDS, EPISODES, CHUNK, EVERY, ROW, SINK = "all", 10.0, 100, 16, 5, 37, 8
NOISE_FREE = dict(dist_gyro_sigma=0.0, dist_gyro_bias_walk=0.0, dist_accel_sigma=0.0)


def even_wear(asym) -> list:
	return [float(np.mean(asym))] * len(asym)


def repairs(b: dict) -> dict:
	"""name -> the call's arguments with ONE property nominal; b = the bound call."""
	n, asym = int(b["num_episodes"]), b["dist_motor_asym"]
	return {"as flown": {}, "wear even": {"dist_motor_asym": even_wear(asym)}, "wear none": {"dist_motor_asym": [1.0] * len(asym)}, "mass nominal": {"ep_mass": [b["anchor_mass"]] * n},
		"lag nominal": {"train_motor_lag_range": (0.2, 0.2)}, "no delay": {"control_latency_ms": None}, "inertia nominal": {"inertia_jitter": 0.0}, "torque scale nominal": {"dist_torque_scale_jitter": 0.0},
		"no sensor noise": dict(NOISE_FREE, pos_sensor=None), "no thrust error": {"ep_collective_frac": [0.0] * n},
		"start on the target": {k: [0.0] * n for k in ("init_x", "init_y", "init_z", "init_vz")},
		"start level and still": {"q0": [1.0, 0.0, 0.0, 0.0] * n, "omega0": [0.0] * (3 * n)}}


def hidden_draws(b: dict) -> dict:
	"""The per-flight plant draws the scorer makes itself from the disturbance seed (controller.rs DIST_CH_*)."""
	from wnn.control._accel import counter_rng_uniform, disturbance_episode_seed
	seeds = [disturbance_episode_seed(int(b["dist_seed"]), e) for e in range(int(b["num_episodes"]))]
	u = lambda ch, i=0: np.array([counter_rng_uniform(s, 0, 0, ch, i, 0) for s in seeds])  # noqa: E731
	(lo, hi), j, (la, lb) = b["train_motor_lag_range"], b["inertia_jitter"], b["control_latency_ms"]
	return dict(lag=lo + (hi - lo) * u(8), inertia=1 - j + 2 * j * u(9), delay=np.floor(u(10) * (round(lb) - round(la) + 1)) + round(la))


class Holds:
	def __init__(self, memory: str):
		from wnn.control_bench.paths import BenchPaths
		from wnn.control_bench.teacher_free.test_read import teacher_free
		story, folder, seed = memory.split(":")
		self.name = f"{story}_s{seed}"
		npz = os.path.join(str(BenchPaths.from_env().logs), story, "data", folder, f"ctrl170r3b_s{seed}__it15000.npz")
		self.pc = teacher_free(argparse.Namespace(arm="r3b", seed=int(seed), artifact=npz))

	def call(self, unit: int):
		from wnn.control_bench.crossflow import stack_call as SC
		from wnn.control_bench.scoring.gates import bound
		c = SC.wnn_call("probe", CELL, SC.Task("hold", SECONDS), unit, published=lambda _: self.pc)
		return c, bound(c.real, c.args, c.kwargs)

	@staticmethod
	def sink(c, change=None) -> np.ndarray:
		"""(flights, 8): the per-flight tracking sink; [4] lost, [5] the step it was lost at, [3] the largest distance."""
		out, change = [], dict(change or {})
		names = list(inspect.signature(c.real).parameters)
		args = [change.pop(names[i], a) for i, a in enumerate(c.args)]   # some of the changed ones are passed by position
		c.real(*args, **{**c.kwargs, **change, "track_out": out})
		return np.array(out).reshape(-1, SINK)

	@staticmethod
	def trace(c, flights) -> dict:
		"""flight -> its trace rows, every 5 ms."""
		out = {}
		for i in range(0, len(flights), CHUNK):
			part, rows = [int(f) for f in flights[i:i + CHUNK]], []
			c.real(*c.args, **{**c.kwargs, "track_trace_out": rows, "track_trace_eps": part, "track_trace_only": True})
			t = np.array(rows).reshape(-1, ROW)
			del rows
			out |= {f: t[t[:, 1] == f][EVERY - 1::EVERY].astype(np.float32) for f in part}
		return out


def fly(h: Holds, o) -> None:
	from wnn.control_bench.mismatch.thrust_error_probe import check_units
	check_units(h.pc.tag, h.pc.a, FRESH)
	found = {}
	for u in FRESH:
		c, b = h.call(u)
		row = dict(hidden_draws(b), sink=h.sink(c), mass=np.array(b["ep_mass"]) / b["anchor_mass"], error=np.array(b["ep_collective_frac"]), asym=np.array(b["dist_motor_asym"]),
			start=np.stack([b["init_x"], b["init_y"], b["init_z"]], 1), q0=np.array(b["q0"]).reshape(-1, 4), omega0=np.array(b["omega0"]).reshape(-1, 3))
		for k, v in row.items():
			found.setdefault(k, []).append(v)
	np.savez(os.path.join(o.out, f"fly_{h.name}.npz"), units=FRESH, **{k: np.stack(v) for k, v in found.items()})
	lost = np.stack(found["sink"])[:, :, 4] > 0
	print(f"[ctrl216] {h.name}: lost {int(lost.sum())} of {lost.size}, on {int(lost.any(1).sum())} of {len(FRESH)} drones", flush=True)


def listed(path: str) -> dict:
	"""unit -> flights, from a YAML list of [unit, flight]."""
	from wnn.io import research_yaml as ry
	out = {}
	for u, f in ry.load(path):
		out.setdefault(int(u), []).append(int(f))
	return out


def repair(h: Holds, o) -> None:
	from wnn.io import research_yaml as ry
	total, rows = {}, []
	for u, flights in listed(o.flights).items():
		c, b = h.call(u)
		lost = {name: h.sink(c, change)[flights, 4] > 0 for name, change in repairs(b).items()}
		for i, f in enumerate(flights):
			rows.append([u, f, {k: bool(v[i]) for k, v in lost.items()}])
		for k, v in lost.items():
			total[k] = total.get(k, 0) + int(v.sum())
	ry.dump(dict(memory=h.name, flights=len(rows), lost=total, rows=rows), os.path.join(o.out, f"repair_{h.name}{o.tag}.yaml"))
	print(f"[ctrl216] {h.name}: of {len(rows)} flights lost {total}", flush=True)


def trace(h: Holds, o) -> None:
	out = {}
	for u, flights in listed(o.flights).items():
		out |= {f"u{u}_{f}": r for f, r in h.trace(h.call(u)[0], flights).items()}
	np.savez_compressed(os.path.join(o.out, f"trace_{h.name}{o.tag}.npz"), **out)
	print(f"[ctrl216] {h.name}: {len(out)} traces", flush=True)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("what", choices=("fly", "repair", "trace"))
	ap.add_argument("--memory", required=True)
	ap.add_argument("--out", required=True)
	ap.add_argument("--flights")
	ap.add_argument("--tag", default="")
	o = ap.parse_args()
	if os.environ.get("ALLIN_POS_SENSOR") != "mocap":
		raise SystemExit("lost_holds: set ALLIN_POS_SENSOR=mocap (the standard read)")
	os.makedirs(o.out, exist_ok=True)
	{"fly": fly, "repair": repair, "trace": trace}[o.what](Holds(o.memory), o)


if __name__ == "__main__":
	main()
