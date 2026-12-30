"""MEDxyz (controller ABI 94): the mean 3-D distance to the reference over the tracking window, success-conditioned like
MEDxy — summarize_sink -> med3, the standard tracking table's MEDxyz column BESIDE MEDxy, '?' for a cache scored before
the sink carried Σe3 (never fabricated from other floats)."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # THIS checkout's wnn package (never the live tree)

from wnn.control_bench.tables import constants as C  # noqa: E402
from wnn.control_bench.tables import shape_read as SR  # noqa: E402
from wnn.control_bench.tables import track_read as TR  # noqa: E402
from wnn.control.tracking import SINK, summarize_sink  # noqa: E402


def ep(sum_e3, n_w=4, crashed=False):
	return [0.0, 0.0, 0.0, 1.0, 1.0 if crashed else 0.0, 3.0 if crashed else -1.0, float(n_w), sum_e3]


def test_sink_is_eight_floats_and_med3_is_success_conditioned():
	assert SINK == 8
	s = summarize_sink(ep(0.4) + ep(1.2) + ep(99.0, crashed=True) + ep(0.0, n_w=0))
	assert s["med3"] == (0.1 + 0.3) / 2 and s["successes"] == 2
	assert math.isnan(summarize_sink(ep(1.0, crashed=True))["med3"]), "no success: nan, printed '–'"


def test_medxyz_column_sits_beside_medxy():
	i = C.TRACK_COLS.index("MEDxy m")
	assert C.TRACK_COLS[i + 1] == "MEDxyz m" and "RMSE3 m" in C.TRACK_COLS
	labels = [lab for lab, _ in C.TRACK_MERGED_COLS]
	j = labels.index("LIT MEDxyz m")   # printed xyz first, then xy (Luiz 30/12/2026)
	assert labels[j + 1] == "LIT MEDxy m" and "LIT RMSExyz m" in labels


def test_old_cache_prints_question_mark_new_prints_value():
	i = C.TRACK_COLS.index("MEDxyz m")
	old = dict(success_pct=99.0, rmse3=0.2, rmse_xy=0.1, med_xy=0.09, max3=0.5, episodes=3500, fails=35)
	assert TR._track_cells(old)[i] == "?"
	assert TR._track_cells({**old, "med3": 0.1234})[i] == "0.123"
	assert TR._track_cells({**old, "med3": float("nan")})[i] == "–"
	seeds = {1: {**old, "med3": 0.1}, 2: {**old, "med3": 0.3}}
	assert TR._track_mean_row("X", seeds, [1, 2])[1 + i] == "0.200"
	assert TR._track_mean_row("X", {**seeds, 3: old}, [1, 2, 3])[1 + i] == "?", "a seed without med3: unknown, never partial"
	assert TR._track_seed_row("X", {1: seeds[1], 3: old}, [1, 3])[1 + i] == "0.100 | ?"


def test_shape_block_medxyz():
	d = {"success_pct": 90.0, "rmse_xy": 0.1, "med_xy": 0.08, "err": 3.0, "succ_at_m": {}}
	assert SR._shape_cells(d, False)[7] == "?"
	assert SR._shape_cells({**d, "med3": 0.11}, False)[7] == "0.110"
	assert "med3" not in SR._shape_mean([d, {**d, "med3": 0.2}])
	assert SR._shape_mean([{**d, "med3": 0.1}, {**d, "med3": 0.3}])["med3"] == 0.2
