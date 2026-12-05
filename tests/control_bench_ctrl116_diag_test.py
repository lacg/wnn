"""CTRL-116 #0: the parsing / aggregation arithmetic of the diagnostics (no wheel, no scorer).

  1. harmonic.transfer recovers a known gain and lag — full period, half period (a lap-1 failure window), and at 2ω;
  2. harmonic.accel differentiates a sinusoid to the right amplitude and phase (gain 1, lag 0 vs the analytic a_ref);
  3. student_obs.occupancy / past bin samples exactly as the thermometer reads them (cuts strictly below x);
  4. student_obs.keep_mask drops the ramp rows and every row after the first observed |e| > crash_m, per episode;
  5. stage_table.parse / headline read a real phased_ga STAGE TABLE block (incl. n/a steady, inf p99, the HEADLINE mark);
  6. gain_phase.aggregate splits failed / survived and takes medians over the finite values only.
Run: python tests/control_bench_ctrl116_diag_test.py   (or pytest)
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wnn.control_bench.probes import harmonic as H  # noqa: E402
from wnn.control_bench.probes import stage_table as ST  # noqa: E402
from wnn.control_bench.probes import student_obs as SO  # noqa: E402

W = 2 * math.pi / 3.5


def test_transfer_known_gain_and_lag():
	for span, mult in ((3.5, 1), (1.75, 1), (3.5, 2)):
		t = np.arange(0.0, span, 0.001) + 1.0
		om = mult * W
		ref = np.cos(om * t) - 1.0
		ach = 0.8 * np.cos(om * t - math.radians(25.0)) - 0.97
		g, lag = H.transfer(t, ach, ref, om)
		assert abs(g - 0.8) < 1e-6 and abs(lag - 25.0) < 1e-4, (span, mult, g, lag)


def test_transfer_degenerate_window_is_nan():
	g, lag = H.transfer([0.0, 0.001], [1.0, 1.0], [0.0, 0.0], W)
	assert math.isnan(g) and math.isnan(lag)


def test_decompose_splits_offset_fundamental_rest():
	t = np.arange(0.0, 3.5, 0.001)
	e = 0.3 + 0.2 * np.cos(W * t + 0.4) + 0.05 * np.cos(3 * W * t)
	dc, fu, re = H.decompose(t, e, W)
	assert abs(dc - 0.3) < 1e-6 and abs(fu - 0.2 / math.sqrt(2)) < 1e-6 and abs(re - 0.05 / math.sqrt(2)) < 1e-4, (dc, fu, re)


def test_accel_matches_analytic():
	t = np.arange(0.0, 3.5, 0.001)
	v = -W * np.sin(W * t)        # x = cos ωt
	a_ref = -W * W * np.cos(W * t)
	g, lag = H.transfer(t, H.accel(t, v), a_ref, W)
	assert abs(g - 1.0) < 1e-4 and abs(lag) < 0.1, (g, lag)


def test_occupancy_and_past():
	cuts = [-1.0, -0.1, 0.1, 1.0]
	x = [-2.0, -1.0, -0.5, 0.0, 0.05, 0.5, 1.0, 3.0]
	occ = SO.occupancy(x, cuts)
	assert occ == [2 / 8, 1 / 8, 2 / 8, 2 / 8, 1 / 8], occ   # -1.0 sits in bin 0 (no cut strictly below it)
	assert SO.past(x, cuts) == 2 / 8                           # strictly outside [-1, 1]: -2.0, 3.0
	assert all(math.isnan(v) for v in SO.occupancy([], cuts)) and math.isnan(SO.past([], cuts))


def test_keep_mask_ramp_and_crash():
	per, steps, dt = 10, 10000, 0.001          # 10 rows over 10 s: 1 row per second, ramp 1 s = 1 row
	ex = np.zeros((2, per))
	ex[1, 6:] = [0.5, 1.2, 0.3, 0.2]           # ep 1 crosses 1 m at row 7, then comes back: still cut from row 7
	cols = np.vstack([ex.reshape(-1), np.zeros(2 * per)])
	keep = SO.keep_mask(cols, ["e_x", "e_y"], per, steps, dt, 1.0).reshape(2, per)
	assert keep[0].tolist() == [False] + [True] * 9
	assert keep[1].tolist() == [False] + [True] * 6 + [False] * 3
	assert SO.keep_mask(cols, ["e_x", "e_y"], None, steps, dt, 1.0).all()


STAGE_OUT = """
========================================================================
  STAGE TABLE — every stage published; headline = val-selected (union rank)
========================================================================
  GRID      stable=69.3% err=4.61°  steady=3.27°  jerk=0.0032
    GRID#0         val 68.5%/4.63°/3.26°      rw -18.49 jrk 0.0032 mono 18.1 alt 0.104m pos 0.353m fit=0.0207 p99=6.84° R=5.0
    GRID#1         val 54.5%/5.04°/n/a      rw -20.85 jrk 0.0031 mono 16.8 alt 0.099m pos 0.331m fit=0.2207 p99=inf R=14.0
  NEURONS   stable=56.8% err=4.97°  steady=3.98°
    NEURONS#1      val 66.7%/4.66°/3.11°      rw -18.52 jrk 0.0028 mono 38.7 alt 0.114m pos 0.357m fit=0.0471 p99=6.38° R=4.0  <- HEADLINE
  (published triple = REPORT seeds, always pop[0])
  [stage-select] HEADLINE stage=NEURONS genome=NEURONS#1 (union rank over 9 candidates = top-3 of every stage, on 20 val seeds; NEVER on the test seeds)
"""


def test_stage_table_parse():
	r = ST.parse(STAGE_OUT)
	assert list(r) == ["GRID#0", "GRID#1", "NEURONS#1"]
	assert r["GRID#0"] == dict(val_stable=68.5, val_err=4.63, val_steady=3.26, fit=0.0207, p99=6.84, R=5.0, headline=False)
	assert r["GRID#1"]["val_steady"] is None and r["GRID#1"]["p99"] == float("inf")
	assert r["NEURONS#1"]["headline"] and ST.headline(STAGE_OUT) == "NEURONS#1"
	assert ST.parse("no table here") == {} and ST.headline("nothing") is None


def test_gain_phase_aggregate():
	from wnn.control_bench.probes.gain_phase import aggregate
	eps = [dict(crashed=True, lap1_x_pos_gain=0.5), dict(crashed=True, lap1_x_pos_gain=0.7),
	       dict(crashed=True, lap1_x_pos_gain=float("nan")), dict(crashed=False, lap1_x_pos_gain=0.9)]
	a = aggregate(eps)
	med, _, _, n = a["failed"]["lap1"]["x_pos_gain"]
	assert n == 2 and abs(med - 0.6) < 1e-12
	assert a["survived"]["lap1"]["x_pos_gain"][0] == 0.9 and a["survived"]["last"]["y_acc_lag"][3] == 0


if __name__ == "__main__":
	for name, fn in list(globals().items()):
		if name.startswith("test_"):
			fn()
			print("ok", name)
