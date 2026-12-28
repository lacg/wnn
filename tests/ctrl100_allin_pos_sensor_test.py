#!/usr/bin/env python3
"""CTRL-100: the all-in scorers take the position sensor ONLY from ALLIN_POS_SENSOR.

A run trained WITH a sensor carries it in its argv; load_run rebuilds it into ec0. Scoring must
never inherit it (the WNN row would fly its training sensor while the rivals fly the truth, cached
under the standard key). Asserted on the three entry points: stress_cells.apply, scoring/long_score.long_ec
and the row-B fixture fields (scripts/ctrl_indi_val_fixture._fields, what rowb_long.write_fixture
writes), plus the cache tag (preset name + hash of the RESOLVED values).

Needs a controller wheel with ABI >= 75 on PYTHONPATH (e.g. an unpacked wheel) and this checkout's
src/. Run: python tests/ctrl100_allin_pos_sensor_test.py   (or pytest)
"""
import dataclasses as dc
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
# The run registry is data (WNN-7); the tracked seed is a valid read-only registry for the ids used here.
SEED_REGISTRY = os.path.join(ROOT, "experiments", "controller", "registry_seed.yaml")


def _sensor_trained_run():
	"""l2bnm_s1's argv + the flow-deck sensor flags: what a sensor-trained arm's load_run returns."""
	import shlex
	from wnn.control_bench.scoring.published import load_run
	from wnn.control import phased_ga as P
	tag, txt, a, _ = load_run("l2bnm_s1")
	argv = shlex.split([l for l in txt.splitlines() if l.startswith("[argv]")][0][len("[argv]"):])
	a2 = P.build_arg_parser().parse_args(argv + ["--pos-sensor-noise", "0.004", "0.03", "--pos-sensor-delay", "20"])
	ec0 = P.episode_config_from_args(a2)
	P._resolve_ctbr(a2, ec0)
	assert ec0.pos_sensor is not None and "pos_sensor" in ec0.stress_kwargs(), "fixture: the run must carry a training sensor"
	return a2, ec0


def _scored_sensor(ec):
	return ec.stress_kwargs().get("pos_sensor")


def _with_env(value, fn):
	old = os.environ.pop("ALLIN_POS_SENSOR", None)
	if value is not None:
		os.environ["ALLIN_POS_SENSOR"] = value
	try:
		return fn()
	finally:
		os.environ.pop("ALLIN_POS_SENSOR", None)
		if old is not None:
			os.environ["ALLIN_POS_SENSOR"] = old


def test_scoring_sensor_comes_only_from_allin_setting():
	os.environ.setdefault("WNN_CTRL_REGISTRY", SEED_REGISTRY)   # inside the test: at import it would reach every other test
	from wnn.control_bench.scoring import indi_fixture as F
	from wnn.control_bench.scoring import long_score as L
	from wnn.control_bench.scoring import stress_cells as C
	from wnn.control.pos_sensor_config import PRESETS
	a, ec0 = _sensor_trained_run()
	unit = int(a.test_seeds[0])
	for cell in ("nom", "all"):
		# Unset: the truth everywhere, standard cache key.
		ec = _with_env(None, lambda: C.apply(cell, ec0))
		assert ec.pos_sensor is None and _scored_sensor(ec) is None, f"{cell}: training sensor leaked into cells.apply"
		ec_l, _ = _with_env(None, lambda: L.long_ec(ec0, cell, 2.0))
		assert _scored_sensor(ec_l) is None, f"{cell}: training sensor leaked into long_ec"
		assert "pos_sensor" not in F.fields(a, ec_l, unit), f"{cell}: training sensor leaked into the row-B fixture"
		assert _with_env(None, C.pos_sensor_tag) == ""
		# Set: exactly the requested preset everywhere.
		for name in ("mocap", "flow"):
			want = PRESETS[name].kwarg()
			ec_l, _ = _with_env(name, lambda: L.long_ec(ec0, cell, 2.0))
			assert _scored_sensor(ec_l) == want, f"{cell} {name}: long_ec flies {_scored_sensor(ec_l)}"
			assert F.fields(a, ec_l, unit)["pos_sensor"] == want, f"{cell} {name}: row-B fixture"


def test_cache_tag_hashes_the_resolved_values():
	from wnn.control_bench.scoring import stress_cells as C
	from wnn.control import pos_sensor_config as PC
	tag = _with_env("mocap", C.pos_sensor_tag)
	assert tag.startswith("+pos-mocap-") and len(tag) == len("+pos-mocap-") + 8, tag
	assert _with_env("flow", C.pos_sensor_tag) != tag
	saved = PC.PRESETS["mocap"]
	try:
		PC.PRESETS["mocap"] = dc.replace(saved, drop_prob=0.05)
		assert _with_env("mocap", C.pos_sensor_tag) != tag, "an edited preset must change the cache tag"
	finally:
		PC.PRESETS["mocap"] = saved
	custom = _with_env("0.001,0.01,0,0,10,100,100,0,0,0,0.07", C.pos_sensor_tag)
	assert custom.startswith("+pos-custom-"), custom


if __name__ == "__main__":
	test_scoring_sensor_comes_only_from_allin_setting()
	test_cache_tag_hashes_the_resolved_values()
	print("ctrl100 all-in pos-sensor tests: 2 passed")
