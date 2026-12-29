"""CTRL-215: the classical rows with R3-B's hover thrust error: the call, the gates' refusals, the table. Made-up numbers; one short real flight."""
import pytest

import wnn.control._accel as A
from wnn.control_bench.crossflow.stack_call import UnitCall
from wnn.control_bench.mismatch import classical_thrust_error as C
from wnn.control_bench.mismatch import classical_thrust_error_table as T
from wnn.control_bench.tables.constants import ONE_FAIR_ROWS, ONE_REFERENCE
from wnn.io import research_yaml as ry


def scorer(teacher_id, steps, s1_collective_frac=(), hover_thrust_error=False):
	return teacher_id, steps, list(s1_collective_frac), hover_thrust_error


def test_the_error_is_armed_on_the_published_call_and_factor_one_zeroes_every_draw():
	call = UnitCall(scorer, (4,), dict(steps=10, s1_collective_frac=[0.1, -0.05]))
	assert C.erred(call, "error").reissue({}) == (4, 10, [0.1, -0.05], True)
	assert C.erred(call, "one").reissue({}) == (4, 10, [0.0, 0.0], True)
	assert call.reissue({}) == (4, 10, [0.1, -0.05], False)   # the published call itself is not touched


def test_the_labels_are_the_one_tables():
	assert {r.label for r in C.ROWS} == {ONE_REFERENCE} | {lab for k, lab in ONE_FAIR_ROWS if k in ("fgeo", "pidabp")}


def test_nothing_is_read_before_the_gates_nor_twice(tmp_path, monkeypatch):
	monkeypatch.setenv("CTRL215_DATA", str(tmp_path))
	monkeypatch.setattr(C, "fly", lambda *a: pytest.fail("flown"))
	with pytest.raises(SystemExit, match="gates not passed"):
		C.read("fgeo", "hold")
	(tmp_path / "gates").mkdir()
	for g in ["factors", "motors", *(f"one_{r.id}_{t}" for r in C.ROWS for t in C.TASKS)]:
		C.passed(g).touch()
	ry.dump({}, C.read_path("fgeo", "error", "hold"))
	with pytest.raises(SystemExit, match="read once"):
		C.read("fgeo", "hold")


def test_a_failed_gate_leaves_no_mark(tmp_path, monkeypatch):
	monkeypatch.setenv("CTRL215_DATA", str(tmp_path))
	with pytest.raises(SystemExit):
		C.settle("motors", ["x"], "")
	assert not C.passed("motors").exists()
	C.settle("motors", [], "")
	assert C.passed("motors").exists()


def test_one_changed_bit_in_the_figure8_is_seen(tmp_path, monkeypatch):
	row = C.row_of("pidabp")
	monkeypatch.setattr(C, "published_path", lambda *_: tmp_path / "p.yaml")
	got = dict(episodes=2, lost=0, rmse3=0.1, rmse_xy=0.1, med3=0.1, max3=0.1, per_unit=[dict(tilt=1.0, heading=2.0)])
	ry.dump(dict(fails=0, episodes=2, rmse3=0.1, rmse_xy=0.1, med3=0.1, max3=0.1), tmp_path / "p.yaml")
	ry.dump(dict(per_unit=[[1.0, 2.0]]), tmp_path / "path_attitude" / "p.yaml")
	assert C.differs_fig8(row, "3.5", got) == []
	assert C.differs_fig8(row, "3.5", got | dict(rmse3=0.1 + 2e-17 + 1e-16)) == ["rmse3"]
	assert C.differs_fig8(row, "3.5", got | dict(per_unit=[dict(tilt=1.0, heading=2.0000001)])) == ["attitude per drone"]


def test_the_table_has_every_column_side_by_side():
	row = {(t, c): 1.0 for t, c, _ in T.COLUMNS}
	lines = T.table({"exact": row, "error": row | {("3.5", "succ %"): 98.5}})
	assert len(lines) == 1 + 6 + 3 * 5
	assert next(x for x in lines if x.startswith("3.5") and "succ" in x).split()[-2:] == ["1.00", "98.50"]


@pytest.mark.skipif("hover_thrust_error" not in (A.score_classical_baseline.__text_signature__ or ""), reason="a controller wheel without CTRL-215 (site215_hover_error has it)")
def test_a_rival_without_a_hover_command_is_refused():
	with pytest.raises(ValueError, match="hover feed-forward"):
		A.score_classical_baseline(3, [1.0, 0.0, 0.0, 0.0], [0.0] * 3, 10, 5.0, hover_thrust_error=True)
