#!/usr/bin/env python3
"""CTRL-103 (controller ABI 80): `--alt-integral` composes with the position sensor.

On ABI <= 79 EpisodeConfig.pos_sensor_kwargs() refused the combination, so TRI's argv (TR's
flown argv + --alt-integral pole3) could not even resolve. Asserted here on TR s1's real argv:
  * the argv resolves, the sensor and the integrator both reach their kwargs;
  * the row-B probe fixture fields (scripts/ctrl_indi_val_fixture._fields) carry alt_integral
    when on and nothing when off (an absent key = off, the ABI-79 fixture);
  * the facade expects ABI >= 80 and the installed wheel matches it.

Needs a controller wheel with this tree's ABI (>= 80) on PYTHONPATH (e.g. an unpacked wheel) and this checkout's
src/. TR s1's argv is read from tests/fixtures/ctrl103/tr_full_s1.argv (its run log's [argv] line),
or from a run log at $CTRL103_TR_OUT.
Run: python tests/ctrl103_alt_integral_sensor_test.py   (or pytest)
"""
import os
import shlex
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
TR_S1 = "C-S2-d_wposx2_a78_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_tr_full_s1.out"


# The [argv] line of TR s1's run log (logs/controller/ctrl48/<TR_S1>, gitignored) — the only
# line these tests read. Committed so a clean checkout runs them instead of skipping (WNN-8).
TR_S1_ARGV = os.path.join(ROOT, "tests", "fixtures", "ctrl103", "tr_full_s1.argv")


def _tr_out():
	return os.environ.get("CTRL103_TR_OUT") or TR_S1_ARGV


def _resolve(extra):
	from wnn.control import phased_ga as P
	txt = open(_tr_out(), errors="replace").read()
	argv = shlex.split([l for l in txt.splitlines() if l.startswith("[argv]")][0][len("[argv]"):])
	a = P.build_arg_parser().parse_args(argv + extra)
	ec = P.episode_config_from_args(a)
	P._resolve_ctbr(a, ec)
	return a, ec


def test_tri_argv_resolves_with_sensor_and_integrator():
	a, ec = _resolve(["--alt-integral", "pole3"])
	assert ec.pos_sensor is not None and not ec.pos_sensor.is_off(), "TR flies the mocap sensor"
	assert "pos_sensor" in ec.pos_sensor_kwargs()
	assert "pos_sensor" in ec.stress_kwargs()
	assert ec.alt_integral_kwargs() == {"alt_integral": 2}


def test_row_b_fixture_fields_carry_alt_integral():
	import ctrl_indi_val_fixture as F
	for extra, want in ((["--alt-integral", "pole3"], 2), ([], None)):
		a, ec = _resolve(extra)
		f = F._fields(a, ec, int(a.test_seeds[0]))
		assert f.get("alt_integral") == want, (extra, f.get("alt_integral"))


def test_facade_expects_abi80():
	"""The composition landed in ABI 80; later bumps (81 = 9903bc2b, ...) keep it. Pinning
	`== 80` went stale at the first bump — the contract is the repo convention of
	controller_ctrl89/92_flag_off: this tree's wheel is the ABI its facade expects, and
	that ABI is at least the one that introduced the feature."""
	from wnn.control import _accel
	assert int(_accel.require_accel().ABI_VERSION) == int(_accel.EXPECTED_ABI) >= 80, (_accel.EXPECTED_ABI,)


if __name__ == "__main__":
	test_tri_argv_resolves_with_sensor_and_integrator()
	test_row_b_fixture_fields_carry_alt_integral()
	test_facade_expects_abi80()
	print("ctrl103 python: OK")
