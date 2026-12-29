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
