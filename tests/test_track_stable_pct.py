"""OURS stable % per T on the figure-8 track read (Luiz 11/12/2026).

att_fail = the episodes the Rust scorer marks NOT stable (sim diverged OR whole-episode mean attitude err > 5° vs the
G5 tracking law), aggregated from each unit's stable_rate; stable % = 100 − att-fail %, floored.

Fast tests (always): the aggregation, the floor, the backfill reproduction gate, the table's '?' for pre-column caches.
Recount tests (WNN_TRACK_RECOUNT=1, one TEST unit, nice it): the count equals an independent recount from the scorer's
per-episode export (WNN: the ABI-59 episode-tail sink, diverged = sentinel; rival: score_classical_baseline episode_out).
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # THIS checkout's wnn package (never the live tree)
sys.path.insert(0, str(ROOT / "scripts"))

from wnn.control_bench.scoring import track as TK  # noqa: E402
from wnn.control_bench.scoring.capture import N_MET, SENT, SinkCall  # noqa: E402
from wnn.control.tracking import SINK  # noqa: E402
import ctrl_seed_table as T  # noqa: E402

RECOUNT = os.environ.get("WNN_TRACK_RECOUNT") == "1"
CACHED_WNN = "l2bnmp_mocap_trpl2h5otb10_s1"   # a tick row with a mocap track cache at every T


def _sink(n):
	return [0.0] * (SINK * n)


def test_imports_this_checkout():
	assert Path(TK.__file__).resolve().is_relative_to(ROOT), TK.__file__


def test_att_fails_from_stable_rate():
	assert TK.att_fails(1.0, _sink(100)) == 0
	assert TK.att_fails(0.97, _sink(100)) == 3
	assert TK.att_fails(0.0, _sink(100)) == 100
	assert TK.att_fails(1 - 1 / 3, _sink(3)) == 1   # rate × n back to the exact integer


def test_stable_fields_floor():
	assert TK.stable_fields(None, 3500) == {}
	assert TK.stable_fields(0, 3500) == dict(att_fail=0, stable_pct=100.0)
	assert TK.stable_fields(1, 3500) == dict(att_fail=1, stable_pct=99.97)   # one fail never prints 100.00
	assert TK.stable_fields(3500, 3500)["stable_pct"] == 0.0


def test_summary_sums_units(monkeypatch):
	import ram_controller  # noqa: F401  (summary stamps the wheel ABI)
	units = [_sink(2), _sink(2)]
	s = TK.summary("k", "tag", "all", 3.5, units, [(1.0, 2.0, 1), (3.0, 4.0, 2)], 4.0)
	assert (s["att_fail"], s["episodes"], s["stable_pct"]) == (3, 4, 25.0)
	assert (s["err"], s["steady"]) == (2.0, 3.0)


def test_reproduce_diff():
	nan = float("nan")
	old = dict(a=1, b=0.5, c=nan, wall_s=9.0, abi=86, gate="x", rows=dict(A=dict(e=1.0)))
	assert TK.reproduce_diff(old, dict(a=1, b=0.5, c=nan, abi=89, rows=dict(A=dict(e=1.0, att_fail=3)))) == []
	assert TK.reproduce_diff(old, dict(a=1, b=0.5000001, c=nan, rows=dict(A=dict(e=1.0)))) == [("b", 0.5, 0.5000001)]
	assert TK.reproduce_diff(old, dict(a=1.0, b=0.5, c=nan, rows=dict(A=dict(e=2.0)))) == [("a", 1, 1.0), ("rows.A.e", 1.0, 2.0)]
	assert TK.reproduce_diff(dict(x=1), {}) == [("x", 1, None)]


def test_backfill_keeps_existing_bytes(tmp_path, monkeypatch):
	import json
	out = tmp_path / "k.json"
	old = dict(controller="k", episodes=3500, fails=12, err=1.25, wall_s=3.0, abi=86)
	out.write_text(json.dumps(old, indent=1))
	before = out.read_text()
	monkeypatch.setattr(TK, "_resolve", lambda k, cell, t, clamp, ai, att: ("led", "led", str(out)))
	monkeypatch.setattr(TK, "compute", lambda *a: dict(old, wall_s=None, abi=89, att_fail=7, stable_pct=99.8))
	TK.backfill("k", "all", 3.5, 4.0)
	after = out.read_text()
	assert after.startswith(before[:-2])   # every existing key / value byte-identical, new keys appended
	d = json.loads(after)
	assert (d["att_fail"], d["stable_pct"], d["att_fail_abi"], d["abi"]) == (7, 99.8, 89, 86)


def test_backfill_refuses_a_non_reproduction(tmp_path, monkeypatch):
	import json
	out = tmp_path / "k.json"
	out.write_text(json.dumps(dict(episodes=3500, err=1.25)))
	monkeypatch.setattr(TK, "_resolve", lambda k, cell, t, clamp, ai, att: ("led", "led", str(out)))
	monkeypatch.setattr(TK, "compute", lambda *a: dict(episodes=3500, err=1.26, abi=89, att_fail=7, stable_pct=99.8))
	with pytest.raises(SystemExit):
		TK.backfill("k", "all", 3.5, 4.0)
	assert "att_fail" not in json.loads(out.read_text())


def test_table_column_old_and_new_cache():
	i = T.TRACK_COLS.index("stable %")
	assert T.TRACK_COLS[i + 1] == "err °"   # added beside err, never replacing it
	assert T._track_cells(dict(episodes=3500, err=1.0))[i] == "?"
	assert T._track_cells(dict(episodes=3500, att_fail=1))[i] == "99.97"
	assert T._track_cells(dict(episodes=3500, att_fail=0))[i] == "100.00"


def test_table_mean_row_pools_and_unknown():
	i = 1 + T.TRACK_COLS.index("stable %")
	both = {1: dict(episodes=3500, att_fail=10), 2: dict(episodes=3500, att_fail=20)}
	assert T._track_mean_row("x", both, [1, 2])[i] == "%.2f" % T.stable_pct(15, 3500, 2)
	part = {1: dict(episodes=3500, att_fail=10), 2: dict(episodes=3500)}
	assert T._track_mean_row("x", part, [1, 2])[i] == "?"   # one seed without the column: unknown, never partial


class RecountCall(SinkCall):
	"""SinkCall + the scorer's per-episode export on the SAME flown call (measurement only, pinned in Rust): the WNN
	call's ABI-59 episode-tail sink (a diverged episode = SENT), the rival's episode_out [err deg, stable]."""
	last = None

	def __call__(self, *aa, **kk):
		if self.cap.floor is not None:
			aa, kk = self.cap._select(aa, kk)
		self.cap.calls.append((aa, kk))
		self.sink, RecountCall.last = [], self
		if self.cap.name == "score_classical_baseline":
			self.ep = []
			return self.cap.real(*aa, **{**kk, "track_out": self.sink, "episode_out": self.ep})
		rows = self.cap.real(*aa, **{**kk, "track_out": self.sink, "episode_errs": True, "tail_diverged_err_deg": SENT})
		self.ep = list(rows[0][N_MET + 1:N_MET + 1 + int(rows[0][N_MET])])
		return [list(r[:N_MET]) for r in rows]


@pytest.mark.skipif(not RECOUNT, reason="WNN_TRACK_RECOUNT=1 flies one TEST unit")
@pytest.mark.parametrize("t", (15.0, 5.5, 3.5))
def test_wnn_recount_one_unit(monkeypatch, t):
	monkeypatch.setenv("ALLIN_POS_SENSOR", "mocap")
	monkeypatch.setattr(TK, "SinkCall", RecountCall)
	pc = TK.load_published(CACHED_WNN)
	units, metrics, _ = TK.score_pc(pc, "all", t, 4.0, TK.UNITS[:1])
	ep = RecountCall.last.ep
	assert len(ep) == len(units[0]) // SINK == 100
	recount = sum(1 for e in ep if e >= SENT or e > 5.0)
	print(f"[recount] {CACHED_WNN} u{TK.UNITS[0]} T={t:g}: att_fail {metrics[0][2]} recount {recount} "
	      f"diverged {sum(1 for e in ep if e >= SENT)}")
	assert metrics[0][2] == recount


@pytest.mark.skipif(not RECOUNT, reason="WNN_TRACK_RECOUNT=1 flies one TEST unit")
@pytest.mark.parametrize("t", (15.0, 5.5))
def test_rival_recount_one_unit(monkeypatch, t):
	monkeypatch.setenv("ALLIN_POS_SENSOR", "mocap")
	monkeypatch.setenv("TRACK_UNITS", "1")
	monkeypatch.setattr(TK, "SinkCall", RecountCall)
	_, units, metrics, _ = TK.score_rival("pid", "all", t, 4.0)
	flat = RecountCall.last.ep   # two floats per episode, flat: [err deg, stable]
	ep = list(zip(flat[0::2], flat[1::2]))
	assert len(ep) == len(units[0]) // SINK
	recount = sum(1 for _, st in ep if st == 0.0)
	assert all(st == 0.0 for e, st in ep if e > 5.0)   # the flag carries the > 5° rule
	print(f"[recount] pid u{TK.UNITS[0]} T={t:g}: att_fail {metrics[0][2]} recount {recount}")
	assert metrics[0][2] == recount


OLD_PROBE = ("[track] row B88: succ 99.3 RMSE3 0.1500 RMSExy 0.1290 RMSExy_pooled 0.1300 MEDxy 0.1110 max 0.4000 "
             "fails 26/3500 err 9.587000 steady 9.148000")


def test_probe_rows_old_and_new_build():
	old = TK.probe_rows(OLD_PROBE)["B88"]
	assert "att_fail" not in old and (old["err"], old["steady"], old["fails"]) == (9.587, 9.148, 26)
	new = TK.probe_rows(OLD_PROBE + " att_fail 3412")["B88"]
	assert {k: v for k, v in new.items() if k not in ("att_fail", "stable_pct")} == old   # flag-free fields identical
	assert (new["att_fail"], new["stable_pct"]) == (3412, TK.floor_pct(3412, 3500))
