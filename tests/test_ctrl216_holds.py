"""CTRL-216: the start and repair arguments of the lost-hold probes."""
import numpy as np

from wnn.control_bench.mismatch import lost_holds, tilted_holds


def test_tilted_start_has_the_asked_tilt_and_nothing_else():
	a = tilted_holds.tilted(30, 8)
	q = np.array(a["q0"]).reshape(-1, 4)
	assert np.allclose(np.linalg.norm(q, axis=1), 1)
	assert np.allclose(np.degrees(np.arccos(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))), 30)
	assert np.allclose(q[:, 3], 0) and np.allclose(q[:, 1:3].mean(0), 0)
	assert all(not any(a[k]) for k in ("omega0", "init_x", "init_y", "init_z", "init_vz"))


def test_each_repair_changes_one_property():
	r = lost_holds.repairs(dict(num_episodes=2, dist_motor_asym=[0.6, 1.0, 0.8, 0.8], anchor_mass=0.04))
	assert r["as flown"] == {} and np.allclose(r["wear even"]["dist_motor_asym"], [0.8] * 4)
	assert r["mass nominal"] == {"ep_mass": [0.04, 0.04]} and len(r["start level and still"]["q0"]) == 8


def test_a_repair_replaces_an_argument_passed_by_position():
	seen = {}

	def scorer(q0, mass, track_out=None):
		seen.update(q0=q0, mass=mass)
		track_out.extend([0.0] * 8)

	class Call:
		real, args, kwargs = staticmethod(scorer), ([1.0],), {"mass": 2.0}
	assert lost_holds.Holds.sink(Call, {"q0": [5.0]}).shape == (1, 8)
	assert seen == {"q0": [5.0], "mass": 2.0}


def test_fresh_drones_are_outside_the_test_drones():
	assert not set(lost_holds.FRESH) & set(range(99990101, 99990401))


def test_uneven_wear_is_about_roll_and_pitch_only():
	assert np.allclose(tilted_holds.uneven([[1, 1, 1, 1], [0.7, 1, 0.7, 1]]), 0)   # the second turns the drone about yaw, not roll or pitch
	assert tilted_holds.uneven([[1, 1, 1, 0.6]])[0] > 0.1


def test_day_factors_stay_in_the_ordinary_days_range():
	from wnn.control_bench.mismatch.day_push_holds import day_factors
	a = day_factors(range(2000))
	assert a.shape == (2000, 4) and 0.7 < a.min() and a.max() < 1.17
	assert np.array_equal(a[:5], day_factors(range(5)))
	assert np.median(tilted_holds.uneven(a)) < 0.083   # milder than the standard read's drones (their median)
