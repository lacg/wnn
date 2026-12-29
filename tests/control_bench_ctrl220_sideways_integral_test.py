"""CTRL-220: the sideways position integral on MPCOF and on the old PID with the tilt correction: 0 is the row as it was, and a tuning chooses with and without it."""
import pytest

from wnn.control_bench.fair import flights as F, search_space as S, tune as T
from wnn.control_bench.fair.frozen import FROZEN
from wnn.control_bench.ordinary_day import read as D
from wnn.control_bench.ordinary_day.flyer import Flyer, chosen
from wnn.io import research_yaml as ry

DRONE = D.PRIVATE_FIRST


@pytest.fixture(autouse=True)
def mocap(monkeypatch):
	monkeypatch.setenv("ALLIN_POS_SENSOR", "mocap")


def mpcof(ki):
	return S.recipe("mpcof", {**T.START["mpcof"], S.SUM: ki})


def test_no_integral_is_the_row_as_it_was():
	assert "probe_xy_ki" not in mpcof(0.0).scorer_kwargs() and mpcof(0.2).scorer_kwargs()["probe_xy_ki"] == 0.2
	assert S.recipe("pidabp", {S.SUM: 0.0}) == FROZEN["pidabp"]
	assert dict(S.recipe("pidabp", {S.SUM: 0.2}).gains) == {**dict(FROZEN["pidabp"].gains), S.SUM: 0.2}


def test_a_zero_gain_flies_the_shipped_bits_and_a_gain_another_flight():
	call = F.unit_call("5.5", DRONE, "day", "mpcofA")
	rows = []
	for ki in (None, 0.0, 0.2):
		sink = []
		call.reissue({**mpcof(0.0).scorer_kwargs(), **({} if ki is None else {"probe_xy_ki": ki}), "track_out": sink})
		rows.append(sink)
	assert rows[0] == rows[1] and rows[0] != rows[2]


@pytest.mark.parametrize("bad", (-0.1, float("nan"), float("inf")))
def test_a_bad_gain_is_refused(bad):
	with pytest.raises(ValueError, match="probe_xy_ki"):
		F.unit_call("hold", DRONE, "day", "mpcofA").reissue({"probe_xy_ki": bad})


def test_the_standing_offset_shrinks_on_both_rows():
	"""The day's attitude error pushes every flight sideways for good; only the sum takes it back (T = 15 s, 60 s of flight)."""
	for off, on in ((mpcof(0.0), mpcof(0.2)), (S.recipe("pidabp", {S.SUM: 0.0}), S.recipe("pidabp", {S.SUM: 0.2}))):
		(n, kept, err), (n2, kept2, err2) = (F.fly(r, "15", DRONE, "day") for r in (off, on))
		assert kept == kept2 == n and err2 < 0.7 * err


class FakeTuning(T.Tuning):
	"""The real search over an invented score, best at `best_ki`."""
	best_ki = 0.0

	def flown_now(self, cands, units, stage):
		cost = lambda f, v: 0.1 + (v[S.SUM] - self.best_ki) ** 2 + 0.01 * sum(abs(x - T.START.get(f, {}).get(k, 0.0)) for k, x in v.items() if k != S.SUM)
		return [T.record(f, v, (cost(f, v), {}), stage) for f, v in cands]


@pytest.mark.parametrize("controller", tuple(S.CONTROLLERS))
@pytest.mark.parametrize("ki", (0.0, 0.2))
def test_the_choice_with_and_without(tmp_path, monkeypatch, controller, ki):
	monkeypatch.setattr(FakeTuning, "best_ki", ki)
	out = str(tmp_path / f"{controller}_{ki}.yaml")
	t = FakeTuning(None, controller, out, "day")
	best = t.run()
	without = T.best_of(t.log, False)
	assert without["values"][S.SUM] == 0.0 and best["score"] <= without["score"]
	assert best["values"][S.SUM] == 0.0 if ki == 0.0 else best["values"][S.SUM] > 0.0
	assert chosen(out) == S.recipe(best["form"], best["values"]) and chosen(out, False) == S.recipe(without["form"], without["values"])
	stages = [r["stage"] for r in t.log]
	assert stages == ["final"] * 17 if controller == "pidabp" else (len(stages) > 176 and stages.count("final") == T.FINALISTS and 1 <= stages.count("without") <= T.FINALISTS)
	again = FakeTuning(None, controller, out, "day")   # a finished tuning started again flies nothing
	monkeypatch.setattr(again, "flown_now", None)
	assert again.run() == best


def test_an_unfinished_tuning_is_not_read(tmp_path):
	f = tmp_path / "t.yaml"
	ry.dump(dict(cell="day", candidates=[dict(form="mpcof", stage="final", score=0.1, values=T.START["mpcof"])]), f)
	with pytest.raises(SystemExit, match="not finished"):
		chosen(str(f))


def test_the_reader_takes_the_choice_with_or_without(tmp_path):
	f = tmp_path / "t.yaml"
	rows = [dict(form="pidabp", stage="final", score=s, values={S.SUM: k}) for k, s in ((0.0, 0.2), (0.3, 0.1))]
	ry.dump(dict(cell="day", candidates=rows), f)
	argv = ["--tuned", str(f), "--name", "x", "--task", "hold", "--out-dir", str(tmp_path)]
	for extra, ki in (([], 0.3), (["--sum", "with"], 0.3), (["--sum", "without"], 0.0)):
		o = D.parse(argv + extra)
		assert dict(chosen(o.tuned, D.SUMS[o.sum]).gains)[S.SUM] == ki
	assert Flyer("x", tuned=str(f), with_sum=False).call("day", "hold", DRONE).kwargs["fair_rival"].__repr__() == FROZEN["pidabp"].rival().__repr__()
	with pytest.raises(SystemExit):
		D.parse(["--id", "lqi", "--sum", "with", "--task", "hold", "--out-dir", "x"])
