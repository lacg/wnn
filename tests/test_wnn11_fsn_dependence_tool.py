"""WNN-11 P1b: the record-keeping and ranking helpers of probes/fsn_records.py and probes/fsn_dependence.py.

Pure Python: no wheel, no flight.
"""
import numpy as np

from wnn.control.fsn_coupling import load_json
from wnn.control_bench.probes import fsn_dependence as FD
from wnn.control_bench.probes import fsn_records as FR


def test_keep_rows_drops_ramp_and_everything_after_a_crash():
	names = ["e_x", "e_y", "vz"]
	e = np.array([0.1, 0.2, 0.3, 1.5, 0.1, 0.1, 0.2, 0.3, 0.4, 0.5])
	f = np.stack([e, np.zeros_like(e), np.zeros_like(e)], axis=1)
	ep = np.array([0] * 5 + [1] * 5)
	keep = FR.keep_rows(f, ep, names, 1)
	assert keep.tolist() == [False, True, True, False, False, False, True, True, True, True]


def test_ramp_rows_is_zero_for_hover_and_one_second_of_decisions_otherwise():
	ep = np.array([0] * 1500 + [1] * 1400)
	assert FR.ramp_rows(None, ep, 7500, 0.002) == 0
	assert FR.ramp_rows(3.5, ep, 7500, 0.002) == 100


def test_units_merge_twins_and_keep_unlisted_rows():
	names = ["gyro_x", "vz", "new_row", "vz_o", "gyro_x_o"]
	u = FD.units_for(names, load_json("physics_v1"))
	assert u["vz"] == ["vz", "vz_o"] and u["gyro_x"] == ["gyro_x", "gyro_x_o"] and u["new_row"] == ["new_row"]
	assert "alt_err" not in u


def test_pair_percentile_is_mid_rank_among_unordered_pairs():
	m = np.array([[0, 3, 1], [3, 0, 2], [1, 2, 0]], dtype=float)
	assert FD.pair_pct(m, 0, 1) == 100.0 and FD.pair_pct(m, 0, 2) == 0.0 and FD.pair_pct(m, 1, 2) == 50.0


def test_laps_capped_by_flight_seconds():
	assert FD.laps_for(3.5, 4, 30) == 4 and FD.laps_for(15.0, 4, 30) == 2.0 and FD.laps_for(None, 4, 30) == 4
