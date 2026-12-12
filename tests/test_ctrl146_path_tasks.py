"""CTRL-146: the shape reads (SimpleFlight pentagram / zigzag / polynomial + the waypoint mission) — Python side.

Fast tests: the figure read is untouched (cache names, the report pool's track kwarg), a shape's report kwarg is the
6-tuple shape wire with an EMPTY table (so a floored cell's pool selection never has to select per-episode tables), the
summary keys are success % (higher = better), and the mission aggregation reads the Rust record layout.
The Rust side (tables, record, flag-off through the real scorers) is pinned in cargo: ctrl146_flag_off_pins, ref_shape_spec,
mission_record, shape_wire, row_b_fixture_carries_a_shape.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # THIS checkout's wnn package (never the live tree)

import pytest  # noqa: E402

from wnn.control.track_config import TrackConfig  # noqa: E402
from wnn.control.tracking import SINK  # noqa: E402
from wnn.control_bench.scoring import track as TK  # noqa: E402
from wnn.control_bench.scoring import track_shape_summary as S  # noqa: E402

try:
	from wnn.control import _accel as A
	HAVE_90 = int(A.EXPECTED_ABI) >= 90 and hasattr(A, "track_shape_wire")
except Exception:   # a stale wheel: the accel-backed tests skip, the pure ones still run
	HAVE_90 = False
needs_wheel = pytest.mark.skipif(not HAVE_90, reason="needs the ABI-90 ram_controller wheel")


def ep(crashed=False, max3=0.1, n_w=10, rec=()):
	return [1.0, 1.0, 1.0, max3, 1.0 if crashed else 0.0, 5.0 if crashed else -1.0, float(n_w), 0.5 * max3 * n_w] + list(rec)


def test_figure_reads_keep_their_names():
	assert TK.read_tag(5.5) == "fig8_T5.5" and TK.read_label(15.0) == "T=15" and TK.sink_width(3.5) == SINK
	assert TK.trk_bar_deg(5.5) == 8.63 and TK.trk_bar_deg("pentagram:1") is None


def test_threshold_successes_are_success_pct():
	eps = [ep(max3=0.1), ep(max3=0.4), ep(max3=0.9), ep(crashed=True, max3=0.2)]
	s = S.summarize_shape([x for e in eps for x in e], (0, 0, []))
	assert s["succ_at_m"] == {"0.15": 25.0, "0.3": 25.0, "0.5": 50.0, "1": 75.0}
	assert s["ep_max3"] == [0.1, 0.4, 0.9, None] and s["success_pct"] == 75.0
	assert s["med3"] == pytest.approx(0.5 * (0.1 + 0.4 + 0.9) / 3), "MEDxyz over the successes only (ABI 94)"
	assert "mission" not in s


def test_mission_aggregation_reads_the_record_layout():
	# 2 waypoints, radii (0.15, 0.5): per waypoint [t(0.15), t(0.5), path_mean, path_max]
	a = ep(rec=[0.01, 0.01, -1, -1, 1.2, 0.8, 0.02, 0.05])   # both settled at both radii
	b = ep(rec=[0.01, 0.01, -1, -1, -1, 2.0, 0.10, 0.30])    # WP1 only at 0.5
	c = ep(crashed=True, rec=[0.01, 0.01, -1, -1, 1.0, 1.0, 0.0, 0.0])   # a D7 loss never counts
	s = S.summarize_shape([x for e in (a, b, c) for x in e], (8, 2, [0.15, 0.5]))
	m = s["mission"]["per_radius"]
	assert m["0.15"]["mission_success_pct"] == 33.33 and m["0.5"]["mission_success_pct"] == 66.66
	assert m["0.15"]["reach_pct"] == [66.66, 33.33] and m["0.5"]["t_settle_s"][1] == pytest.approx(1.4)
	assert s["mission_success_pct"] == 33.33
	assert s["mission"]["path_mean_m"][0] != s["mission"]["path_mean_m"][0], "WP0 has no path (nan)"
	assert s["mission"]["path_max_m"][1] == pytest.approx((0.05 + 0.30 + 0.0) / 3)


def test_report_without_a_shape_is_the_figure_call(monkeypatch):
	tr = TrackConfig(eval_period_s=5.5)
	seen = []
	monkeypatch.setattr(TrackConfig, "fixed", lambda self, p, steps, dt, w0=None: seen.append((p, steps, dt, w0)) or "fixed")
	assert tr.report(100, 0.001, 7) == "fixed" and seen == [(5.5, 100, 0.001, None)]


def test_a_shape_and_a_period_are_exclusive():
	with pytest.raises(ValueError):
		TrackConfig(eval_period_s=5.5, eval_shape="zigzag").validate()


@needs_wheel
def test_shape_report_is_the_wire_with_no_table():
	tr = TrackConfig(eval_shape="zigzag")
	steps, w0 = tr.shape_steps(0.001)
	t = tr.report(steps, 0.001, 1000)
	assert len(t) == 6 and t[0] == [] and t[2] is True and t[3] == w0 == 1000 and steps == 21000
	from wnn.control_bench.scoring import stress_cells as C
	assert len(t) % C.FLOOR_POOL, "the tuple is never mistaken for a per-episode pool argument"
	wp = TrackConfig(eval_shape="waypoints")
	assert wp.shape_steps(0.001) == (30000, 0)
	assert TK.sink_width("waypoints") == SINK + 6 * 6 and TK.read_tag("pentagram:1") == "pentagram-v1-l2"
