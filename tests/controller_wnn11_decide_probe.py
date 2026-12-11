"""WNN-11 (FSM12 response sweep): WnnController.decide_from_features on a PUBLISHED winner.

The winner is loaded exactly as score_wnn / trace_probe load it (load_published -> controller_genome_from_arch ->
build_controller). Two identical controllers fly the same synthetic IMU stream in lockstep: A steps first, which yields
the step's features; B is then probed with them (obs = the step's observation) and must give A's action, cells and held
setpoint bit for bit — and stepping B afterwards must still fly A's action (the probe left B untouched). The Rust side
carries the same identities over trained students on a real plant (wnn11_decide_probe_tests).

Run: PYTHONPATH=<wnn7>/site88_decide:src nice -n 15 python tests/controller_wnn11_decide_probe.py [controller id]
"""

from __future__ import annotations

import math
import sys

import numpy as np

DEFAULT_ID = "l2bnmp_mocap_trpl2h5otb10fsm12_s1"
STEPS = 200


def build_pair(k):
	from wnn.control.evaluator import build_controller, controller_genome_from_arch
	from wnn.control_bench.scoring.published import load_published
	pc = load_published(k)
	g = controller_genome_from_arch(pc.genome, pc.spec, list(pc.thr))
	pair = (build_controller(g), build_controller(g))
	for c in pair:
		c.reset(0.0)
		if c.obs_att_estimator:   # the hosts' contract: seed the estimator after reset (level start)
			c.seed_att_estimator([1.0, 0.0, 0.0, 0.0])
	return pair, int(getattr(pc.spec, "action_repeat", 1) or 1)


def observation(t):
	"""A swept, hover-like IMU stream (rad/s, m/s^2, rad): enough motion that the features move."""
	ph = 0.013 * t
	gyro = [0.6 * math.sin(ph), -0.5 * math.cos(1.3 * ph), 0.2 * math.sin(0.7 * ph)]
	accel = [0.8 * math.sin(0.9 * ph), -0.7 * math.cos(ph), -9.81 + 0.5 * math.sin(2.1 * ph)]
	target = [0.05 * math.sin(ph), -0.04 * math.cos(ph), 0.0]
	return gyro, accel, target


def bits(v):
	return np.asarray(v, dtype=np.float32).view(np.uint32).tolist()


def check_step(a, b, t, ar):
	"""One lockstep step; returns True at a decision step (checked)."""
	gyro, accel, target = observation(t)
	pwm = a.step(gyro, accel, target)
	if ar > 1 and t % ar != 0:
		assert bits(b.step(gyro, accel, target)) == bits(pwm), f"t={t}: hold step diverged"
		return False
	feats = a.get_last_feature_vector()
	raw, action, sp, cells = b.decide_from_features(feats, gyro, (gyro, accel, target))
	assert bits(action) == bits(pwm), f"t={t}: probe action {action} != step {pwm}"
	assert list(cells) == list(a.get_last_output_cells()), f"t={t}: probe cells != the step's"
	assert sp == a.ctbr_held_setpoint, f"t={t}: probe setpoint {sp} != held {a.ctbr_held_setpoint}"
	assert len(raw) == 4 and all(0.0 <= x <= 1.0 for x in raw), f"t={t}: raw decode {raw}"
	b.decide_from_features(feats, gyro)   # the current-context form: must not touch B either
	assert bits(b.step(gyro, accel, target)) == bits(pwm), f"t={t}: the probe mutated the controller"
	return True


def check_refusal(c):
	try:
		c.decide_from_features([0.0] * (c.num_features() + 1), [0.0, 0.0, 0.0])
	except ValueError:
		return
	raise AssertionError("a wrong-length feature vector was not refused")


def main():
	import ram_controller
	k = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ID
	assert hasattr(ram_controller.WnnController, "decide_from_features"), "wheel without decide_from_features"
	(a, b), ar = build_pair(k)
	check_refusal(a)
	n = sum(check_step(a, b, t, ar) for t in range(STEPS))
	print(f"[decide-probe] {k}: ABI {ram_controller.ABI_VERSION}, action_repeat {ar}, nf {a.num_features()}: "
	      f"{n} decisions bit-identical, controller untouched — PASS")


if __name__ == "__main__":
	main()
