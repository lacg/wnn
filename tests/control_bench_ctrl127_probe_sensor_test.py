"""CTRL-127: a by-hand probe scores (and gates against) the production read's position sensor (no wheel, no scorer).

Bug 1 (trace_probe gate): run without ALLIN_POS_SENSOR the probe scored the TRUTH and gated against the MOCAP fail-probe
dump (TRPL2H5 s1, T=3.5, u99990101: eps 1/4/6/14 "disagreed"); the dump name carried no sensor, so nothing caught it.
Bug 2 (gain_phase gate): the same unset sensor made TK.base() name a truth cache that never existed -> "gate n/a".

  1. scoring_sensor.cache_tags reads only k's plain track caches (not +ai- / +att- / __clamp, not a longer id);
  2. resolve(): unset env + one mocap cache -> mocap (and the cache's tag); two sensors refused; no cache = truth;
     an explicit --pos-sensor / a set env wins;
  3. fail_probe.existing: a legacy (untagged) dump is used only when it reproduces the same-sensor production cache, a
     tagged dump by its recorded pos_sensor — a truth probe never reads a mocap dump (bug 1);
  4. trace_probe.mismatches: the gate's per-episode comparison;
  5. gain_phase.gate finds the mocap track cache once the sensor is resolved (bug 2).
Run: python tests/control_bench_ctrl127_probe_sensor_test.py   (or pytest)
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wnn.io import research_yaml as ry  # noqa: E402
from wnn.control.tracking import SINK  # noqa: E402
from wnn.control_bench.probes import fail_probe as FP  # noqa: E402
from wnn.control_bench.probes import gain_phase as GP  # noqa: E402
from wnn.control_bench.probes import scoring_sensor as SS  # noqa: E402
from wnn.control_bench.probes import trace_probe as TP  # noqa: E402
from wnn.control_bench.scoring import stress_cells as C  # noqa: E402

K = "l2bnmp_mocap_trpl2h5_s1"


class Env:
	"""Scratch TRACK_DATA + a given ALLIN_POS_SENSOR for one test, both restored after."""

	def __init__(self, sensor):
		self.sensor, self.tmp = sensor, tempfile.TemporaryDirectory()

	def __enter__(self):
		self.old = {v: os.environ.get(v) for v in ("TRACK_DATA", SS.ENV)}
		os.environ["TRACK_DATA"] = self.tmp.name
		_set(SS.ENV, self.sensor)
		os.makedirs(os.path.join(self.tmp.name, "failprobe"))
		return self.tmp.name

	def __exit__(self, *exc):
		for v, x in self.old.items():
			_set(v, x)
		self.tmp.cleanup()


def _set(var, value):
	if value is None:
		os.environ.pop(var, None)
	else:
		os.environ[var] = value


def mocap_tag():
	old = os.environ.get(SS.ENV)
	os.environ[SS.ENV] = "mocap"
	try:
		return C.pos_sensor_tag()
	finally:
		_set(SS.ENV, old)


def write(d, name, body):
	ry.dump(body, os.path.join(d, name))


def cache(d, tag, fails, k=K, extra=""):
	write(d, f"{k}__track_all{tag}{extra}_fig8_T3.5.yaml", dict(fails=fails, rmse_xy=0.25, success_pct=46.2, episodes=3500))


def dump_body(crashed, tag=None):
	d = dict(episodes=[dict(unit=99990101, ep=i, crashed=c) for i, c in enumerate(crashed)])
	if tag is not None:
		d["pos_sensor"] = tag
	return d


def test_cache_tags_plain_reads_only():
	with Env(None) as d:
		m = mocap_tag()
		cache(d, m, 1)
		cache(d, m, 1, extra="+ai-pi")
		cache(d, m, 1, extra="+att-now")
		cache(d, m, 1, k=K + "x")
		write(d, f"{K}__track_all{m}_fig8_T3.5__clamp40.yaml", {})
		assert SS.cache_tags(d, K, "all", 3.5) == [m]
		assert SS.cache_tags(d, K, "all", 5.5) == [] and SS.cache_tags(d, K, "nom", 3.5) == []


def test_resolve_infers_the_production_sensor():
	with Env(None) as d:
		cache(d, mocap_tag(), 1882)
		line = SS.resolve(d, K, "all", 3.5, None)
		assert os.environ[SS.ENV] == "mocap" and C.pos_sensor_tag() == mocap_tag(), line


def test_resolve_refuses_two_sensors_and_defaults_to_truth():
	with Env(None) as d:
		cache(d, mocap_tag(), 1882)
		cache(d, "", 1700)
		try:
			SS.resolve(d, K, "all", 3.5, None)
			raise AssertionError("two sensor variants must be refused")
		except SystemExit:
			pass
		SS.resolve(d, "nocache", "all", 3.5, None)
		assert C.pos_sensor_tag() == ""


def test_resolve_explicit_and_env_win():
	with Env("mocap") as d:
		cache(d, "", 1700)
		SS.resolve(d, K, "all", 3.5, None)
		assert os.environ[SS.ENV] == "mocap"
		SS.resolve(d, K, "all", 3.5, SS.TRUTH)
		assert C.pos_sensor_tag() == ""


def test_failprobe_existing_never_crosses_sensors():
	with Env("mocap") as d:
		cache(d, mocap_tag(), 2)
		write(os.path.join(d, "failprobe"), f"{K}__all_T3.5.yaml", dump_body([True, True, False]))
		assert FP.existing(K, "all", 3.5).endswith(f"{K}__all_T3.5.yaml")   # legacy, reproduces the mocap cache
		cache(d, mocap_tag(), 3)
		assert FP.existing(K, "all", 3.5) is None                             # legacy, does not
		os.environ[SS.ENV] = ""
		cache(d, "", 3)
		assert FP.existing(K, "all", 3.5) is None                             # a truth probe never reads it (bug 1)


def test_failprobe_tagged_dump_by_recorded_sensor():
	with Env("mocap") as d:
		m = mocap_tag()
		write(os.path.join(d, "failprobe"), f"{K}__all{m}_T3.5.yaml", dump_body([True], m))
		assert FP.existing(K, "all", 3.5).endswith(f"{K}__all{m}_T3.5.yaml")
		os.environ[SS.ENV] = ""
		write(os.path.join(d, "failprobe"), f"{K}__all_T3.5.yaml", dump_body([True], m))
		assert FP.existing(K, "all", 3.5) is None


def test_trace_gate_mismatches():
	dump = dump_body([True, False, True, True])["episodes"]
	sink = [0.0] * (4 * SINK)
	for ep, crashed in ((0, 1.0), (1, 1.0), (2, 1.0)):
		sink[ep * SINK + 4] = crashed
	assert TP.mismatches(dump, 99990101, [0, 1, 2, 3], sink) == [1, 3]
	assert TP.mismatches(dump, 99990101, [0, 2], sink) == []


def test_gain_phase_gate_finds_the_mocap_cache():
	with Env(None) as d:
		cache(d, mocap_tag(), 1882)
		assert GP.gate(K, "all", 3.5, dict(fails=1882, rmse_xy=0.25)) == "gate n/a (no track cache)"   # the bug's state
		SS.resolve(d, K, "all", 3.5, None)
		assert GP.gate(K, "all", 3.5, dict(fails=1882, rmse_xy=0.25)).startswith("gate ok")


def test_hold_trace_resolves_and_gates_on_the_allin_sensor():
	"""Bug 3 (hold_trace): unset env scored the TRUTH and gated against whatever all+pos-* cache the glob found."""
	import numpy as np
	from wnn.control_bench.probes import hold_trace as HT
	with Env(None) as d:
		old = os.environ.get("ALLIN_DATA")
		os.environ["ALLIN_DATA"] = d
		try:
			tag = mocap_tag()
			np.savez(os.path.join(d, f"{K}__all{tag}__10s.npz"), units=np.array([[99990118, 0, 0, 0, 7]]))
			assert HT.allin_tags(K) == [tag]
			line = HT.resolve_sensor(K, None)
			assert os.environ[SS.ENV] == "mocap" and C.pos_sensor_tag() == tag, line
			assert HT.cached_fails(K, 99990118) == 7
			np.savez(os.path.join(d, f"{K}__all+pos-flow-0123abcd__10s.npz"), units=np.array([[1, 0, 0, 0, 0]]))
			os.environ.pop(SS.ENV)
			try:
				HT.resolve_sensor(K, None)
				raise AssertionError("two all-in sensors must be refused")
			except SystemExit:
				pass
			HT.resolve_sensor(K, "truth")
			try:
				HT.cached_fails(K, 99990118)
				raise AssertionError("a truth trace has no truth cache here: the gate must fail, not read mocap")
			except SystemExit:
				pass
		finally:
			_set("ALLIN_DATA", old)


if __name__ == "__main__":
	for name, fn in list(globals().items()):
		if name.startswith("test_"):
			fn()
			print("ok", name)
