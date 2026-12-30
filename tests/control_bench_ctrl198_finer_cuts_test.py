"""CTRL-198: ten more cuts on the roll, pitch and heading error inputs; every old cut stays, few wires move, the default keeps every earlier run."""
import collections

import numpy as np
import pytest

from wnn.control_bench.teacher_free import finer_cuts as F
from wnn.control_bench.teacher_free import run_setup as S
from wnn.control_bench.teacher_free import rw_train as R
from wnn.io import research_yaml as ry

BASE = ["--arm", "r3b", "--seed", "1", "--iterations", "5000"]


def silent(*_):
	pass


@pytest.fixture(scope="module")
def pair():
	run = S.setup("r3b", 1, log=silent, hold=False)
	return run, S.setup("r3b", 1, log=silent, hold=False, finer_cuts="tilt_heading")


def rows(run):
	from wnn.control.feature_layout import feature_names
	b = run.spec.bits_per_feature
	return {n: run.thresholds[i * b:(i + 1) * b] for i, n in enumerate(feature_names(run.spec))}


def named_wires(run):
	names, b = list(rows(run)), run.spec.bits_per_feature
	return [[(names[w // b], w % b) for w in wires] for wires in run.genome.output_sampled]


def test_the_option_needs_the_heading_arm_and_reaches_the_config():
	with pytest.raises(SystemExit):
		R.config_of(R.parse(BASE + ["--finer-cuts", "tilt_heading"]))
	cfg = R.config_of(R.parse(BASE + ["--heading-weight", "3", "--finer-cuts", "tilt_heading"]))
	assert cfg.finer_cuts == "tilt_heading" and "ten more cuts" in R.rule_tag(cfg)
	plain = R.config_of(R.parse(BASE + ["--heading-weight", "3"]))
	assert plain.finer_cuts == "none" and "more cuts" not in R.rule_tag(plain)


def test_the_scorers_read_the_setting_from_the_artifact(tmp_path):
	for i, (config, want) in enumerate((({}, "none"), ({"finer_cuts": "tilt_heading"}, "tilt_heading"))):
		p = tmp_path / f"{i}.npz"
		np.savez(p, meta=ry.dumps(dict(config=config)))
		assert S.inputs_of(str(p))["finer_cuts"] == want


def test_old_cuts_stay_and_the_new_ones_lie_inside_the_gaps(pair):
	old, new = map(rows, pair)
	assert all(new[n] == old[n] for n in old) and set(new) - set(old) == {"roll_err_m", "pitch_err_m", "yaw_err_pa", F.UNREAD}
	for copy, source in (("roll_err_m", "roll_err"), ("pitch_err_m", "pitch_err"), ("yaw_err_pa", "yaw_err")):
		cuts, inner = np.abs(new[copy]), np.abs(new[source])
		lo, hi = (F.HEADING_GAP if source == "yaw_err" else F.TILT_GAP)
		assert cuts.min() > lo and cuts.max() < hi and not ((inner > lo * 1.01) & (inner < hi * 0.99)).any()


def test_neurons_and_address_bits_stay_and_few_wires_move(pair):
	old, new = map(named_wires, pair)
	assert (len(old), len(old[0])) == (len(new), len(new[0])) == (256, 24)
	assert all(len(set(w)) == 24 for w in new)
	assert not any(n == F.UNREAD for w in new for n, _ in w)
	moved = [sum(a != b for a, b in zip(x, y)) for x, y in zip(old, new)]
	assert all(b[0] in ("roll_err_m", "pitch_err_m", "yaw_err_pa") for x, y in zip(old, new) for a, b in zip(x, y) if a != b)
	assert np.mean(moved[:64]) < 1 and np.mean(moved[64:192]) < 3 and np.mean(moved[192:]) < 7


def test_nothing_else_of_the_run_moves(pair):
	import dataclasses
	run, fine = pair
	assert fine.ec0 == run.ec0 and fine.seeds == run.seeds and fine.tag == run.tag
	moved = {f.name for f in dataclasses.fields(run.spec) if getattr(run.spec, f.name) != getattr(fine.spec, f.name)}
	assert moved == {"obs_peraxis_yaw", "obs_mid_twins", "drop_features"}


def test_the_copies_carry_their_source_value(pair):
	"""Flown: each new row equals its source at every sampled step."""
	from wnn.control.evaluator import _feature_controller, reference_packed_config
	import ram_controller as rc
	fine = pair[1]
	v = dict(zip(rows(fine), rc.sample_self_flown_features(_feature_controller(fine.spec), reference_packed_config(fine.ec0), 2, 7), strict=True))
	for copy, source in (("roll_err_m", "roll_err"), ("pitch_err_m", "pitch_err"), ("yaw_err_pa", "yaw_err"), (F.UNREAD, "yaw_err_i")):
		assert len(set(v[source])) > 10 and list(v[copy]) == list(v[source])


def test_letting_bits_in_is_a_uniform_draw():
	rng, seen = np.random.default_rng(0), collections.Counter()
	for _ in range(6000):
		seen.update(F.admit(list(rng.choice(6, 4, replace=False)), 6, [6, 7, 8, 9], rng))
	share = np.array([seen[b] for b in range(10)]) / 6000
	assert abs(share - 0.4).max() < 0.03


# CTRL-208 (section 43): ten more cuts on each sideways position-error input.

@pytest.fixture(scope="module")
def position(pair):
	return pair[0], S.setup("r3b", 1, log=silent, hold=False, finer_cuts="position")


def test_position_adds_two_rows_and_nothing_else(position):
	import dataclasses
	(run, fine), (old, new) = position, map(rows, position)
	assert all(new[n] == old[n] for n in old) and set(new) - set(old) == {"e_x_m", "e_y_m"} and new["e_x_m"] == new["e_y_m"]
	assert fine.ec0 == run.ec0 and fine.seeds == run.seeds and fine.tag == run.tag
	assert {f.name for f in dataclasses.fields(run.spec) if getattr(run.spec, f.name) != getattr(fine.spec, f.name)} == {"obs_mid_twins"}


def test_the_position_cuts_lie_above_the_noise_and_inside_the_mean_gap():
	cuts = F.new_rows(10, "position")["e_x_m"]
	assert len(set(cuts)) == 10 and np.allclose(cuts, -np.array(cuts)[::-1])
	assert F.POSITION_GAP[0] < min(map(abs, cuts)) and max(cuts) < 0.16


def test_position_wires_move_only_into_the_new_rows(position):
	old, new = map(named_wires, position)
	assert (len(new), len(new[0])) == (256, 24) and all(len(set(w)) == 24 for w in new)
	assert all(b[0] in ("e_x_m", "e_y_m") for x, y in zip(old, new) for a, b in zip(x, y) if a != b)
	moved = [sum(a != b for a, b in zip(x, y)) for x, y in zip(old, new)]
	assert 0 < np.mean(moved) < 2


def test_the_position_copies_carry_their_source_value(position):
	from wnn.control.evaluator import _feature_controller, reference_packed_config
	import ram_controller as rc
	fine = position[1]
	v = dict(zip(rows(fine), rc.sample_self_flown_features(_feature_controller(fine.spec), reference_packed_config(fine.ec0), 2, 7), strict=True))
	for copy, source in (("e_x_m", "e_x"), ("e_y_m", "e_y")):
		assert len(set(v[source])) > 10 and list(v[copy]) == list(v[source])


def test_position_reaches_the_config():
	cfg = R.config_of(R.parse(BASE + ["--heading-weight", "3", "--finer-cuts", "position"]))
	assert cfg.finer_cuts == "position" and "sideways position-error" in R.rule_tag(cfg)


# CTRL-212 (section 46): the height row's own ten cuts, no second row and no moved wire; alone, and together with `position`.

@pytest.fixture(scope="module")
def height(pair):
	return S.setup("r3b", 1, log=silent, hold=False, finer_cuts="height")


@pytest.fixture(scope="module")
def both(pair):
	return S.setup("r3b", 1, log=silent, hold=False, finer_cuts="position_height")


def moved_fields(a, b):
	import dataclasses
	return {f.name for f in dataclasses.fields(a) if f.name not in ("genome", "a") and getattr(a, f.name) != getattr(b, f.name)}


def test_height_replaces_one_rows_cuts_and_nothing_else(pair, height):
	old, new = rows(pair[0]), rows(height)
	assert list(new) == list(old) and {n for n in old if new[n] != old[n]} == {F.HEIGHT_ROW}
	assert moved_fields(pair[0], height) == {"thresholds"} and vars(height.a) == vars(pair[0].a)
	assert height.genome.to_connections() == pair[0].genome.to_connections()


def test_both_is_exactly_position_plus_height(position, height, both):
	b, h, two = rows(position[1]), rows(height), rows(both)
	assert list(two) == list(b) and two[F.HEIGHT_ROW] == h[F.HEIGHT_ROW] and all(two[n] == b[n] for n in b if n != F.HEIGHT_ROW)
	assert moved_fields(position[1], both) == {"thresholds"} and vars(both.a) == vars(position[1].a)
	assert both.genome.to_connections() == position[1].genome.to_connections()


def test_the_height_cuts_are_the_declared_ones_and_stay_below_a_lost_flight():
	cuts = F.height_cuts(10)
	assert cuts == sorted(cuts) and np.allclose(cuts, -np.array(cuts)[::-1]) and len(set(cuts)) == 10
	assert np.round(cuts[5:], 4).tolist() == [0.01, 0.0278, 0.0775, 0.2156, 0.6] and cuts[-1] < 1.0
	with pytest.raises(SystemExit):
		F.height_cuts(9)


def test_the_height_modes_reach_the_config():
	for mode, sideways in (("height", False), ("position_height", True)):
		cfg = R.config_of(R.parse(BASE + ["--heading-weight", "3", "--finer-cuts", mode]))
		assert cfg.finer_cuts == mode and "height-error" in R.rule_tag(cfg) and ("sideways" in R.rule_tag(cfg)) == sideways
	with pytest.raises(SystemExit):
		R.parse(BASE + ["--finer-cuts", "speed"])


# CTRL-223: CTRL-216's run as it is, then CTRL-208's cuts on it.

@pytest.fixture(scope="module")
def together(pair):
	return S.setup("r3b", 1, log=silent, hold=False, finer_cuts="tilt_heading_position")


def test_together_has_the_cuts_of_each_alone(pair, position, together):
	tilt, sideways, two = rows(pair[1]), rows(position[1]), rows(together)
	assert set(two) - set(tilt) == {"e_x_m", "e_y_m"} and not set(tilt) - set(two)
	assert all(two[n] == tilt[n] for n in tilt) and all(two[n] == sideways[n] for n in ("e_x_m", "e_y_m"))
	assert together.ec0 == pair[1].ec0 and together.seeds == pair[1].seeds and together.tag == pair[1].tag


def test_together_moves_wires_only_into_the_position_rows(pair, together):
	old, new = named_wires(pair[1]), named_wires(together)
	assert (len(new), len(new[0])) == (256, 24) and all(len(set(w)) == 24 for w in new)
	assert all(b[0] in ("e_x_m", "e_y_m") for x, y in zip(old, new) for a, b in zip(x, y) if a != b)
	assert 0 < np.mean([sum(a != b for a, b in zip(x, y)) for x, y in zip(old, new)]) < 2
	assert not any(n == F.UNREAD for w in new for n, _ in w)


def test_the_copies_of_together_carry_their_source_value(together):
	from wnn.control.evaluator import _feature_controller, reference_packed_config
	import ram_controller as rc
	v = dict(zip(rows(together), rc.sample_self_flown_features(_feature_controller(together.spec), reference_packed_config(together.ec0), 2, 7), strict=True))
	for copy, source in (("roll_err_m", "roll_err"), ("pitch_err_m", "pitch_err"), ("yaw_err_pa", "yaw_err"), ("e_x_m", "e_x"), ("e_y_m", "e_y")):
		assert len(set(v[source])) > 10 and list(v[copy]) == list(v[source])


def test_together_reaches_the_config_and_nothing_goes_on_top_of_position(position):
	cfg = R.config_of(R.parse(BASE + ["--heading-weight", "3", "--finer-cuts", "tilt_heading_position"]))
	assert cfg.finer_cuts == "tilt_heading_position" and "heading error inputs and on each sideways" in R.rule_tag(cfg)
	with pytest.raises(SystemExit):
		F.refine(position[1], "tilt_heading")


# CTRL-224: CTRL-223's run as it is, then the turn-rate cuts on it.

@pytest.fixture(scope="module")
def with_rate():
	return S.setup("r3b", 1, log=silent, hold=False, finer_cuts="tilt_heading_position_rate")


def test_the_rate_cuts_fill_the_gap_and_every_other_cut_stays(together, with_rate):
	old, new = rows(together), rows(with_rate)
	assert set(new) - set(old) == {"gyro_x_m", "gyro_y_m"} and all(new[n] == old[n] for n in old)
	assert with_rate.ec0 == together.ec0 and with_rate.seeds == together.seeds and with_rate.tag == together.tag
	for n in ("gyro_x", "gyro_y"):
		inside = [c for c in new[n + "_m"] if c > 0]
		assert len(inside) == 5 and new[n + "_m"] == pytest.approx([-c for c in reversed(new[n + "_m"])])
		assert min(inside) > 0.026 and max(inside) < 0.8 and not any(0.0261 < abs(c) < 0.799 for c in old[n])


def test_the_rate_cuts_move_wires_only_into_their_rows(together, with_rate):
	old, new = named_wires(together), named_wires(with_rate)
	assert (len(new), len(new[0])) == (256, 24) and all(len(set(w)) == 24 for w in new)
	assert all(b[0] in ("gyro_x_m", "gyro_y_m") for x, y in zip(old, new) for a, b in zip(x, y) if a != b)
	assert 0 < np.mean([sum(a != b for a, b in zip(x, y)) for x, y in zip(old, new)]) < 3
	assert not any(n == F.UNREAD for w in new for n, _ in w)


def test_the_rate_copies_carry_the_turn_rate(with_rate):
	from wnn.control.evaluator import _feature_controller, reference_packed_config
	import ram_controller as rc
	v = dict(zip(rows(with_rate), rc.sample_self_flown_features(_feature_controller(with_rate.spec), reference_packed_config(with_rate.ec0), 2, 7), strict=True))
	for n in ("gyro_x", "gyro_y"):
		assert len(set(v[n])) > 10 and list(v[n + "_m"]) == list(v[n])


def test_the_rate_mode_reaches_the_config_and_goes_on_ctrl223_only(pair, with_rate):
	cfg = R.config_of(R.parse(BASE + ["--heading-weight", "3", "--finer-cuts", "tilt_heading_position_rate"]))
	assert cfg.finer_cuts == "tilt_heading_position_rate" and "turn rates" in R.rule_tag(cfg)
	for run in (*pair, with_rate):
		with pytest.raises(SystemExit):
			F.refine(run, "rate")
