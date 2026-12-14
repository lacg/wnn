"""OURS trk-stbl % per T on the figure-8 track read (bar frozen by Luiz 11/12/2026 ~16:20 EST, Plane CTRL-114).

trk_fail = the episodes that diverged OR whose whole-episode mean attitude err > bar(T) = 5° + the perfect tracker's
led-reference cost (5.25 / 8.63 / 17.14° at T = 15 / 5.5 / 3.5 s); trk-stbl % = 100 − trk-fail %, floored.

Fast tests (always): bar table, counting, floor, the backfill reproduction gate, the table's '?' for pre-column caches.
Recount tests (WNN_TRACK_RECOUNT=1, one TEST unit, nice it): WNN — the per-episode err export reproduces the Rust
scorer's OWN 5° verdict (row stable_rate), and trk_fail equals the recount against bar(T); rival — trk_fail equals the
scorer's per-episode verdict (episode_out) at stable_deg = bar(T). Freeze discipline: no test prints a trk value.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # THIS checkout's wnn package (never the live tree)

from wnn.control_bench.scoring import track as TK  # noqa: E402
from wnn.control_bench.scoring.capture import SENT, SinkCall  # noqa: E402
from wnn.control.tracking import SINK  # noqa: E402
from wnn.control_bench.tables import constants as C  # noqa: E402
from wnn.control_bench.tables import track_read as TR  # noqa: E402
from wnn.control_bench.tables.formatting import stable_pct  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

RECOUNT = os.environ.get("WNN_TRACK_RECOUNT") == "1"
CACHED_WNN = "l2bnmp_mocap_trpl2h5otb10_s1"   # a tick row with a mocap track cache at every T


def _sink(n):
	return [0.0] * (SINK * n)


def test_imports_this_checkout():
	assert Path(TK.__file__).resolve().is_relative_to(ROOT), TK.__file__


def test_frozen_bar():
	assert (TK.trk_bar_deg(15), TK.trk_bar_deg(5.5), TK.trk_bar_deg(3.5)) == (5.25, 8.63, 17.14)
	assert TK.trk_bar_deg(7.0) is None


def test_trk_fails_from_errs():
	errs = [[1.0, 5.25, 5.26, SENT, 0.5]]
	assert TK.trk_fails_from_errs(errs, 5.25) == 2   # > bar (not >=) and the diverged sentinel
	assert TK.trk_fails_from_errs(errs, 17.14) == 1
	assert TK.trk_fails_from_errs(errs, None) is None
	with pytest.raises(SystemExit):
		TK.trk_fails_from_errs([[1.0], [2.0]], 5.25)


def test_trk_fails_from_rate():
	assert TK.trk_fails_from_rate(1.0, _sink(100), 8.63) == 0
	assert TK.trk_fails_from_rate(0.97, _sink(100), 8.63) == 3
	assert TK.trk_fails_from_rate(1 - 1 / 3, _sink(3), 8.63) == 1   # rate × n back to the exact integer
	assert TK.trk_fails_from_rate(0.5, _sink(100), None) is None


def test_trk_fields_floor():
	assert TK.trk_fields(None, 3500, 5.25) == {} and TK.trk_fields(3, 3500, None) == {}
	assert TK.trk_fields(0, 3500, 5.25) == dict(trk_fail=0, trk_stable_pct=100.0, bar_deg=5.25)
	assert TK.trk_fields(1, 3500, 5.25)["trk_stable_pct"] == 99.97   # one fail never prints 100.00


def test_summary_sums_units():
	units = [_sink(2), _sink(2)]
	s = TK.summary("k", "tag", "all", 3.5, units, [(1.0, 2.0, 1), (3.0, 4.0, 2)], 4.0)
	assert (s["trk_fail"], s["episodes"], s["trk_stable_pct"], s["bar_deg"]) == (3, 4, 25.0, 17.14)
	assert (s["err"], s["steady"]) == (2.0, 3.0)
	assert "att_fail" not in s and "stable_pct" not in s   # never the hold's 5° keys
	assert "trk_fail" not in TK.summary("k", "tag", "all", 7.0, units, [(1.0, 2.0, None), (3.0, 4.0, None)], 4.0)


def test_reproduce_diff():
	nan = float("nan")
	old = dict(a=1, b=0.5, c=nan, wall_s=9.0, abi=86, gate="x", rows=dict(A=dict(e=1.0)))
	assert TK.reproduce_diff(old, dict(a=1, b=0.5, c=nan, abi=89, rows=dict(A=dict(e=1.0, att_fail=3)))) == []
	assert TK.reproduce_diff(old, dict(a=1, b=0.5000001, c=nan, rows=dict(A=dict(e=1.0)))) == [("b", 0.5, 0.5000001)]
	assert TK.reproduce_diff(old, dict(a=1.0, b=0.5, c=nan, rows=dict(A=dict(e=2.0)))) == [("a", 1, 1.0), ("rows.A.e", 1.0, 2.0)]
	assert TK.reproduce_diff(dict(x=1), {}) == [("x", 1, None)]


def test_backfill_keeps_existing_bytes(tmp_path, monkeypatch):
	out = tmp_path / "k.yaml"
	old = dict(controller="k", episodes=3500, fails=12, err=1.25, wall_s=3.0, abi=86)
	ry.dump(old, out)
	before = out.read_text()
	monkeypatch.setattr(TK, "_resolve", lambda k, cell, t, clamp, ai, att, tpo=None: ("led", "led", str(out)))
	monkeypatch.setattr(TK, "compute", lambda *a: dict(old, wall_s=None, abi=94, trk_fail=7, trk_stable_pct=99.8, bar_deg=17.14,
	                                                   med3=0.25))
	TK.backfill("k", "all", 3.5, 4.0)
	after = out.read_text()
	assert after.startswith(before)   # every existing key / value byte-identical, new keys appended
	d = ry.loads(after)
	assert (d["trk_fail"], d["trk_stable_pct"], d["bar_deg"], d["trk_fail_abi"], d["abi"]) == (7, 99.8, 17.14, 94, 86)
	assert (d["med3"], d["med3_abi"]) == (0.25, 94)


def test_backfill_adds_med3_to_a_row_with_trk(tmp_path, monkeypatch):
	"""MEDxyz (ABI 94, Luiz 13/12): a cache that already has the trk block gets only med3 / med3_abi."""
	out = tmp_path / "k.yaml"
	old = dict(controller="k", episodes=3500, fails=12, err=1.25, abi=89, trk_fail=7, trk_stable_pct=99.8, bar_deg=17.14)
	ry.dump(old, out)
	before = out.read_text()
	monkeypatch.setattr(TK, "_resolve", lambda k, cell, t, clamp, ai, att, tpo=None: ("led", "led", str(out)))
	monkeypatch.setattr(TK, "compute", lambda *a: dict(old, abi=94, med3=0.31))
	TK.backfill("k", "all", 3.5, 4.0)
	after = out.read_text()
	assert after.startswith(before)
	d = ry.loads(after)
	assert (d["med3"], d["med3_abi"], d["trk_fail"]) == (0.31, 94, 7) and "trk_fail_abi" not in d


def test_backfill_refuses_a_pre_abi94_wheel(tmp_path, monkeypatch):
	out = tmp_path / "k.yaml"
	old = dict(episodes=3500, err=1.25, trk_fail=7)
	ry.dump(old, out)
	monkeypatch.setattr(TK, "_resolve", lambda k, cell, t, clamp, ai, att, tpo=None: ("led", "led", str(out)))
	monkeypatch.setattr(TK, "compute", lambda *a: dict(old, abi=89))
	with pytest.raises(SystemExit):
		TK.backfill("k", "all", 3.5, 4.0)
	assert "med3" not in ry.load(out)


def test_backfill_refuses_a_non_reproduction(tmp_path, monkeypatch):
	out = tmp_path / "k.yaml"
	ry.dump(dict(episodes=3500, err=1.25), out)
	monkeypatch.setattr(TK, "_resolve", lambda k, cell, t, clamp, ai, att, tpo=None: ("led", "led", str(out)))
	monkeypatch.setattr(TK, "compute", lambda *a: dict(episodes=3500, err=1.26, abi=89, trk_fail=7, trk_stable_pct=99.8, bar_deg=17.14))
	with pytest.raises(SystemExit):
		TK.backfill("k", "all", 3.5, 4.0)
	assert "trk_fail" not in ry.load(out)


def test_table_column_old_and_new_cache():
	i = C.TRACK_COLS.index("trk-stbl %")
	assert C.TRACK_COLS[i + 1] == "err °"   # added beside err, never replacing it
	assert TR._track_cells(dict(episodes=3500, err=1.0))[i] == "?"
	assert TR._track_cells(dict(episodes=3500, att_fail=1))[i] == "?"   # a hold-style 5° key is never read as trk
	assert TR._track_cells(dict(episodes=3500, trk_fail=1))[i] == "99.97"
	assert TR._track_cells(dict(episodes=3500, trk_fail=0))[i] == "100.00"
	assert "5.25 / 8.63 / 17.14°" in C.TRK_STBL_NOTE and "hold stable % uses 5°" in C.TRK_STBL_NOTE


def test_table_mean_row_pools_and_unknown():
	i = 1 + C.TRACK_COLS.index("trk-stbl %")
	both = {1: dict(episodes=3500, trk_fail=10), 2: dict(episodes=3500, trk_fail=20)}
	assert TR._track_mean_row("x", both, [1, 2])[i] == "%.2f" % stable_pct(15, 3500, 2)
	part = {1: dict(episodes=3500, trk_fail=10), 2: dict(episodes=3500)}
	assert TR._track_mean_row("x", part, [1, 2])[i] == "?"   # one seed without the column: unknown, never partial


class RecountCall(SinkCall):
	"""SinkCall that keeps the full WNN rows (stable_rate = row[2], the scorer's own 5° verdict) and, on the rival
	scorer, arms episode_out (per episode [mean err deg, stable at the call's stable_deg]); measurement only."""
	last = None

	def sinks(self) -> dict:
		RecountCall.last, self.pairs = self, []
		if self._wnn():
			return super().sinks()
		return {**super().sinks(), "episode_out": self.pairs}

	def _rows(self, out):
		self.full = out
		return super()._rows(out)


@pytest.mark.skipif(not RECOUNT, reason="WNN_TRACK_RECOUNT=1 flies one TEST unit")
@pytest.mark.parametrize("t", (15.0, 5.5, 3.5))
def test_wnn_recount_one_unit(monkeypatch, t):
	monkeypatch.setenv("ALLIN_POS_SENSOR", "mocap")
	monkeypatch.setattr(TK, "SinkCall", RecountCall)
	pc = TK.load_published(CACHED_WNN)
	units, metrics, _ = TK.score_pc(pc, "all", t, 4.0, TK.UNITS[:1])
	call = RecountCall.last
	ep, n = call.ep_errs[0], len(units[0]) // SINK
	assert len(ep) == n == 100
	at5 = sum(1 for e in ep if e >= SENT or e > 5.0)
	assert at5 == round((1.0 - call.full[0][2]) * n)   # the export reproduces the Rust scorer's own 5° verdict
	assert metrics[0][2] == sum(1 for e in ep if e >= SENT or e > TK.trk_bar_deg(t)) <= at5


@pytest.mark.skipif(not RECOUNT, reason="WNN_TRACK_RECOUNT=1 flies one TEST unit")
@pytest.mark.parametrize("t", (15.0, 5.5, 3.5))
def test_rival_recount_one_unit(monkeypatch, t):
	monkeypatch.setenv("ALLIN_POS_SENSOR", "mocap")
	monkeypatch.setenv("TRACK_UNITS", "1")
	monkeypatch.setattr(TK, "SinkCall", RecountCall)
	_, units, metrics, _ = TK.score_rival("pid", "all", t, 4.0)
	flat = RecountCall.last.pairs   # two floats per episode, flat: [err deg, stable at bar(T)]
	ep = list(zip(flat[0::2], flat[1::2]))
	assert len(ep) == len(units[0]) // SINK
	assert all(st == 0.0 for e, st in ep if e > TK.trk_bar_deg(t))   # the flag carries the bar(T) rule
	assert metrics[0][2] == sum(1 for _, st in ep if st == 0.0)


OLD_PROBE = ("[track] row B88: succ 99.3 RMSE3 0.1500 RMSExy 0.1290 RMSExy_pooled 0.1300 MEDxy 0.1110 max 0.4000 "
             "fails 26/3500 err 9.587000 steady 9.148000")


def test_probe_rows_old_and_new_build():
	old = TK.probe_rows(OLD_PROBE, 17.14)["B88"]
	assert "trk_fail" not in old and (old["err"], old["steady"], old["fails"]) == (9.587, 9.148, 26)
	new = TK.probe_rows(OLD_PROBE + " trk_fail 12", 17.14)["B88"]
	assert {k: v for k, v in new.items() if k not in ("trk_fail", "trk_stable_pct", "bar_deg")} == old   # flag-free identical
	assert (new["trk_fail"], new["trk_stable_pct"], new["bar_deg"]) == (12, TK.floor_pct(12, 3500), 17.14)
	assert "med3" not in new, "a pre-ABI-94 probe build has no MEDxyz: never fabricated"
	m3 = TK.probe_rows(OLD_PROBE + " trk_fail 12 MEDxyz 0.1234", 17.14)["B88"]
	assert m3["med3"] == 0.1234 and {k: v for k, v in m3.items() if k != "med3"} == new
