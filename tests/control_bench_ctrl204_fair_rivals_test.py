"""CTRL-204: the fair classical rivals: their rows in the one table, the gain search, the scorer hook. Made-up numbers; nothing is flown."""
import pytest

import wnn.control._accel as A
from wnn.control_bench.fair import flights as F
from wnn.control_bench.fair import hook, search_space as S, tune as T
from wnn.control_bench.fair.recipe import FairRecipe
from wnn.control_bench.registry import controller_ids as ids
from wnn.control_bench.scoring.published import UNITS
from wnn.control_bench.tables import fair_rows
from wnn.control_bench.tables.constants import ONE_FAIR_ROWS, ONE_LABELS
from wnn.io import research_yaml as ry

needs_wheel = pytest.mark.skipif(not hasattr(A, "FairRival"), reason="a controller wheel without CTRL-204 (site204_fairpid has it)")
SFX = "all+pos-mocap-087307d6"


@pytest.fixture
def test_reads(tmp_path, monkeypatch):
	monkeypatch.setenv("WNN_CTRL_LOGS", str(tmp_path))
	monkeypatch.setenv("WNN_REPO_ROOT", str(tmp_path))
	d = tmp_path / "ctrl204" / "test"
	ry.dump(dict(controller="fpid+ai-pi", err=2.0, steady=1.0, pos=0.111, fails=9, episodes=3500, track_fail=7, n_succ=3493, tilt_succ=2.0, pos_succ=0.1),
		d / "allin" / f"fpid+ai-pi__{SFX}__10s.yaml")
	ry.dump(dict(success_pct=97.5, rmse3=0.123, fails=10, episodes=3500, track_fail_pct=2.5), d / "track" / f"fpid__track_{SFX}+ai-pi_fig8_T5.5.yaml")
	return d


def old(k):
	return dict(fails=0, episodes=3500, pos=0.9, err=1.0, steady=1.0, stable=100.0, track_fail=0, pos_succ=0.9, controller=k)


def test_the_fair_rows_stand_where_the_old_pid_was(test_reads):
	rows = fair_rows.hold_rows({k + "+ai-pi": old(k) for k in ("mpcofA", "pid", "lqi")}, 10.0)
	assert [r[0] for r in rows] == ["est-fed", *(lab for _, lab in ONE_FAIR_ROWS), "LQI"]
	assert "0.111" in rows[1] and rows[2][2] == "pending"
	fig8 = fair_rows.track_rows(5.5, lambda k, lab: [k], lambda p: ["–"] if p is None else [ry.load(p)["rmse3"]])
	assert fig8 == [["mpcofA"], ["PID tuned", 0.123], ["Geometric tuned", "–"], ["PID + tilt correction", "–"], ["PID stock firmware", "–"], ["lqi"]]


def test_two_reads_of_one_rival_are_refused(test_reads):
	ry.dump({}, test_reads / "track" / "fpid__track_all+pos-mocap-other+ai-pi_fig8_T5.5.yaml")
	with pytest.raises(SystemExit, match="2 TEST reads"):
		fair_rows.track_rows(5.5, lambda k, lab: [k], lambda p: [])


def test_the_labels_are_new_and_the_ids_never_scored_by_default():
	assert not {lab for _, lab in ONE_FAIR_ROWS} & set(ONE_LABELS.values())
	assert set(k for k, _ in ONE_FAIR_ROWS) <= set(ids.FAIR_IDS) and not set(ids.FAIR_IDS) & set(ids.RIVAL_IDS)
	assert not set(ids.FAIR_IDS) & set(ids.all_controllers()) and ids.rival("fpid")[1:4] == (0, 0, True)
	assert [ids.controller_id(k) for k in ids.FAIR_IDS] == list(ids.FAIR_IDS)   # allin.py score finds them


def test_no_test_drone_is_tuned_on():
	assert not set(T.VAL_UNITS) & set(UNITS) and len(T.VAL_UNITS) == 20


@needs_wheel
@pytest.mark.parametrize("controller", tuple(c for c in S.CONTROLLERS if c not in S.GRID))
def test_the_budget_is_160_settings_inside_the_ranges(controller):
	t = T.Tuning(None, controller, "unused")
	first = t.first()
	assert len(first) + len(T.ROUNDS) * T.PER_ROUND == 160 and len({str(c) for c in first}) == len(first)
	t.log = [T.record(f, v, (1.0 + i, {}), "fill") for i, (f, v) in enumerate(first)]
	for form, values in first + t.around_best(T.ROUNDS[0]):
		assert all(a.lo - 1e-6 <= values[a.name] <= a.hi + 1e-6 for a in S.SPACES[form]), (form, values)
		assert S.recipe(form, values).scorer_kwargs()   # Rust accepts it


def test_a_lost_flight_costs_a_metre():
	s = F.score([(100, 100, 10.0), (100, 50, 10.0)])
	assert s["succ"] == 75.0 and s["pos"] == pytest.approx(20 / 150) and s["cost"] == pytest.approx(0.75 * 20 / 150 + 0.25)
	assert F.score([(100, 0, 0.0)])["cost"] == 1.0


@needs_wheel
def test_the_hook_adds_the_options_to_the_call_and_leaves_no_trace(monkeypatch):
	seen = []
	scorer = lambda *aa, **kk: seen.append((aa, kk))  # noqa: E731
	monkeypatch.setattr(A, "score_classical_baseline", scorer)
	with hook.armed("pid"):
		assert A.score_classical_baseline is scorer
	with hook.armed("fwpid"):
		A.score_classical_baseline(1, alt_pd_omega=9.0)
	assert A.score_classical_baseline is scorer
	assert seen[0][0] == (1,) and seen[0][1]["probe_bias_comp"] is False and "Firmware" in repr(seen[0][1]["fair_rival"])


@needs_wheel
def test_the_lead_beyond_r3s_is_refused_by_the_flight():
	r = FairRecipe("pid", tuple((k, v) for k, v in {**T.START["pid"], "lead_s": 0.2}.items() if k != "z_omega"))
	with pytest.raises(Exception, match="further ahead"):
		F.fly(r, "3.5", T.VAL_UNITS[0])
