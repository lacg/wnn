"""CTRL-205: the mismatch levels name themselves, x1 of `all` is the all-in cell, a one-factor level moves one thing, and no existing cell moved."""
import dataclasses as dc

import pytest

from wnn.control.airframe import Airframe
from wnn.control.training import DisturbanceConfig, EpisodeConfig
from wnn.control_bench.mismatch import curves, plan
from wnn.control_bench.mismatch.level import MismatchLevel, exact_nominal
from wnn.control_bench.scoring import stress_cells as C


def nominal_test_config():
	return EpisodeConfig(translation=True, airframe=Airframe.preset("cf21_brushless"), disturbance=DisturbanceConfig.preset("L4C", seed=911), motor_lag_s=0.20,
		mass_jitter=0.15, collective_cmd_jitter=0.1)


@pytest.mark.parametrize("level", plan.grid() + plan.steady_command_grid() + [plan.PARITY], ids=lambda x: x.cell())
def test_a_level_names_itself(level):
	assert MismatchLevel.from_cell(level.cell()) == level


def test_all_x1_is_the_all_in_cell():
	assert MismatchLevel("all", 1.0).levels() == C.ALL_LEVELS
	assert C.apply("mm_all_1", nominal_test_config()) == C.apply("all", nominal_test_config())
	assert C.floor_of("mm_all_1") == C.floor_of("all") and C.jitter_levels("mm_all_1") == C.jitter_levels("all")


def test_one_factor_moves_one_thing():
	ec = nominal_test_config()
	base = exact_nominal(ec)
	changed = {axis: {f.name for f in dc.fields(ec) if getattr(MismatchLevel(axis, value).transform(ec), f.name) != getattr(base, f.name)}
		for axis, value in (("nominal", 0.0), ("mass", 0.5), ("wear", 0.5), ("lag", 0.4), ("delay", 16.0), ("noise", 4.0), ("push", 5.0))}
	assert changed == {"nominal": set(), "mass": {"payload_step_s", "payload_mass_scale"}, "wear": {"disturbance"}, "lag": {"motor_lag_s", "model_motor_lag_s"},
		"delay": {"control_latency_ms"}, "noise": {"disturbance"}, "push": {"disturbance"}}


def test_existing_cells_are_not_mismatch_levels():
	assert all(C.mismatch_level(c) is None and C.episodes_of(c) == C.N_EPISODES for c in C.CELL)
	assert set(C.CELL_LEVELS) == {"all", "all_a70", "all_a69", "all_v1", "allz90"}


def test_where_a_controller_falls():
	levels = [MismatchLevel("mass", v) for v in (1.0, 1.2, 1.38)]
	assert curves.fall([100.0, 95.0, 94.9], levels) == (1.2, 1.38)
	assert curves.fall([100.0, 99.0, 96.0], levels) == (1.38, None)
	assert curves.fall([90.0, 99.0, 96.0], levels) == (None, 1.0)


def test_the_steady_command_moves_no_other_draw():
	"""The mass is drawn right after the thrust error, from the same stream: a skipped draw would fly another mass (CTRL-210)."""
	from wnn.control.training import sample_vertical_ics_flat
	ec = nominal_test_config()
	z, vz, error, mass = sample_vertical_ics_flat(911, 40, MismatchLevel("all", 1.0).transform(ec))
	z0, vz0, error0, mass0 = sample_vertical_ics_flat(911, 40, MismatchLevel("all", 1.0, True).transform(ec))
	assert (z0, vz0, mass0) == (z, vz, mass) and max(map(abs, error)) > 0.05
	assert all(1.0 + e == 1.0 for e in error0)
