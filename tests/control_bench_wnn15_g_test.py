"""WNN-15 a2: the Python half of arm G (needs the ABI-92 controller wheel).

  1. MemoryGAConfig: arms gq / gb -> QUAD_WEIGHTED / BINARY, refusals;
  2. SfPoolScorer: the SimpleFlight sink is attached to BOTH Rust scorers for the call only, summed per controller
     by identity across pools and chunks, and the scorers are restored (also on an error);
  3. MemoryGaPopulation is exported by the wheel with the trainer's surface.
Run: python tests/control_bench_wnn15_g_test.py   (or pytest)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import wnn.control._accel as A  # noqa: E402
from wnn.control.memory_ga_config import ARMS, MemoryGAConfig  # noqa: E402
from wnn.control.sf_pool_scorer import SCORERS, SfPoolScorer  # noqa: E402


def test_config_arms_and_refusals():
	assert ARMS == {"gq": "QUAD_WEIGHTED", "gb": "BINARY"}
	assert MemoryGAConfig(arm="gb").memory_mode == "BINARY"
	for bad in (dict(arm="rq"), dict(generations=0), dict(device="tpu")):
		try:
			MemoryGAConfig(**bad)
			raise AssertionError(f"{bad} accepted")
		except ValueError:
			pass


class FakeEv:
	"""Two CRN pools; each pool scores the population in two chunks through the (tapped) Rust scorers."""
	def __init__(self, fail=False):
		self.fail = fail

	def _ensure_ga_ready(self):
		pass

	def _advance_fold(self):
		return 0

	def _score_fitness(self, cs, keys):
		for pool in range(2):
			for chunk, name in ((cs[:1], SCORERS[0]), (cs[1:], SCORERS[1])):
				getattr(A, name)(chunk, pool)
		if self.fail:
			raise RuntimeError("boom")


def test_sf_pool_scorer_sums_per_controller_and_restores():
	real = {n: getattr(A, n) for n in SCORERS}
	calls = []

	def fake(cs, pool, sf_out=None):
		calls.append(len(cs))
		for c in cs:
			sf_out.extend([10.0 * c.v + pool, 5.0, 4.0])
		return []
	try:
		for n in SCORERS:
			setattr(A, n, fake)

		class C:
			def __init__(self, v):
				self.v = v
		cs = [C(1), C(2), C(3)]
		out = SfPoolScorer(FakeEv()).score(cs)
		# per controller: (10 v + 0 + 10 v + 1) / (4 + 4) episodes
		assert out == [(20.0 * c.v + 1.0) / 8.0 for c in cs], out
		assert calls == [1, 2, 1, 2]
		assert all(getattr(A, n) is fake for n in SCORERS), "the taps were not removed"
		try:
			SfPoolScorer(FakeEv(fail=True)).score(cs)
			raise AssertionError("the scorer error was swallowed")
		except RuntimeError:
			pass
		assert all(getattr(A, n) is fake for n in SCORERS), "the taps survived an error"
	finally:
		for n, f in real.items():
			setattr(A, n, f)


def test_wheel_exports_the_population():
	ra = A.require_accel()
	P = ra.MemoryGaPopulation
	for name in ("pending", "controllers", "tell", "breed", "grow_round", "score_cpu", "fitness", "ranking", "export"):
		assert hasattr(P, name), name


if __name__ == "__main__":
	for name, f in list(globals().items()):
		if name.startswith("test_"):
			f()
			print(f"ok {name}")
