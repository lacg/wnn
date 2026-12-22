"""CTRL-175 port gate: the Rust / Metal Crazyflow plant against the REAL simulator, on seeds that are not TEST units.

  PYTHONPATH=src <venv-crazyflow>/bin/python -m wnn.control_bench.crossflow.port_gap CONTROLLER PLANT TASK SEED OUT.yaml [EPISODES]

  step     the real plant flies the episodes; before every step the port takes its exact state, both step on the same command
           and disturbance, and the results are compared: max |port - real| and max ulp per state block
  episode  the same episodes flown closed-loop by each: how far the per-episode scores drift, and how many verdicts flip
Only differences are written, never a success rate.
"""
import sys

import numpy as np

from wnn.control_bench.crossflow import score as S
from wnn.control_bench.crossflow.fast_flight import FastFlight
from wnn.control_bench.crossflow.smoke import plant_constants
from wnn.control_bench.crossflow.stack_call import Task, set_pos_sensor, unit_call
from wnn.io import research_yaml as ry

TASKS = {"hold10": Task("hold", seconds=10.0), "fig8_T15": Task("fig8", T=15.0, laps=4), "fig8_T5.5": Task("fig8", T=5.5, laps=4),
         "fig8_T3.5": Task("fig8", T=3.5, laps=4)}
# port state blocks (crazyflow_port.rs STATE), then the specific force of truth()
BLOCKS = {"quat": slice(0, 4), "omega_rad_s": slice(4, 7), "pos_m": slice(7, 10), "vel_m_s": slice(10, 13), "rotor_rpm": slice(13, 17),
          "specific_force_m_s2": slice(17, 20)}


def real_state(plant) -> np.ndarray:
	"""The real simulator's state per world in the port's layout, f32."""
	st = plant.sim.data.states
	parts = (st.quat, st.ang_vel, st.pos, st.vel, st.rotor_vel)
	return np.concatenate([np.asarray(p)[:, 0, :] for p in parts], axis=1).astype(np.float32)


def with_force(state: np.ndarray, truth) -> np.ndarray:
	return np.concatenate([state, np.asarray(truth, dtype=np.float32).reshape(len(state), -1)[:, 13:16]], axis=1)


class StepGap:
	"""Running worst case per state block."""

	def __init__(self):
		self.abs, self.ulp, self.steps = dict.fromkeys(BLOCKS, 0.0), dict.fromkeys(BLOCKS, 0.0), 0

	def add(self, port: np.ndarray, real: np.ndarray, live: np.ndarray):
		self.steps += int(live.sum())
		for k, s in BLOCKS.items():
			a, b = port[live, s].astype(np.float64), real[live, s]
			d = np.abs(a - b)
			self.abs[k] = max(self.abs[k], float(d.max(initial=0.0)))
			self.ulp[k] = max(self.ulp[k], float((d / np.spacing(np.abs(b).max(axis=1, keepdims=True))).max(initial=0.0)))


def step_gap(call, plant_kind: str, episodes: int) -> dict:
	import ram_controller as rc
	(stack,) = call.stacks()
	stack.reset(list(range(episodes)), keep_rows=False)
	c = plant_constants(call)
	real, port, gap = S.plant_of(plant_kind, stack, call), rc.CrazyflowPort(stack, plant_kind, (c[3], c[4])), StepGap()
	for t in range(int(stack.steps) + 1):
		u = np.asarray(stack.act(np.asarray(real.truth(), dtype=np.float32)), dtype=np.float32)
		live = ~np.asarray(stack.done(), dtype=bool)
		if not live.any():
			break
		dist, sp = np.asarray(stack.disturbance_torque_body(), dtype=np.float32), np.asarray(stack.setpoint(), dtype=np.float32)
		if t > 0:   # step 0: both seed their rotors from the first command
			port.set_state(real_state(real).ravel().tolist())
		real.step(u, dist)
		port.step(u.tolist(), dist.tolist(), np.nan_to_num(sp).tolist())
		n = len(live)
		gap.add(with_force(np.asarray(port.state(), dtype=np.float32).reshape(n, -1), port.truth()), with_force(real_state(real), real.truth()), live)
	return {"world_steps": gap.steps, "max_abs": gap.abs, "max_ulp_of_block_max": gap.ulp}


def episode_gap(call, plant_kind: str, episodes: int) -> dict:
	loop = S.fly_unit(call, plant_kind, episodes, episodes)
	fast = FastFlight("cpu").fly([call], plant_kind, S.call_rotor_drag)[0]
	(stack,) = call.stacks()
	a, b = np.asarray(fast["episode_scores"])[:episodes, 1:], np.asarray(loop["episode_scores"])[:, 1:]
	d = np.abs(a - b)
	lost = np.asarray(fast["fail_episodes"])[:episodes, 0] != np.asarray(loop["fail_episodes"])[:, 0]
	return {"episodes": episodes, "score_fields": list(stack.EPISODE_SCORE_FIELDS) if hasattr(stack, "EPISODE_SCORE_FIELDS") else None,
	        "score_gap_median": np.nanmedian(d, axis=0).tolist(), "score_gap_max": np.nanmax(d, axis=0).tolist(),
	        "lost_verdict_flips": int(lost.sum()), "crash_class_flips": int(sum(x != y for x, y in zip(fast["crash"], loop["crash"]))),
	        "lost_net_change": float(np.sum(np.asarray(fast["fail_episodes"])[:episodes, 0]) - np.sum(np.asarray(loop["fail_episodes"])[:, 0]))}


def main(controller: str, plant_kind: str, task: str, seed: str, out: str, episodes: str = "100"):
	set_pos_sensor("mocap")
	if int(seed) in S.UNITS:
		raise SystemExit("port_gap: a TEST unit; pick another seed")
	call = unit_call(controller, "all", TASKS[task], int(seed), "off", "ours", arm_b=plant_kind in S.ARM_B_PLANTS)
	rec = {"controller": controller, "plant": plant_kind, "task": task, "seed": int(seed), "step": step_gap(call, plant_kind, int(episodes)),
	       "episode": episode_gap(call, plant_kind, int(episodes))}
	ry.append_record(out, rec, lock=True)
	print(ry.dumps(rec), flush=True)


if __name__ == "__main__":
	main(*sys.argv[1:])
