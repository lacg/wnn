"""CTRL-153: the CTRL-152 rival variant (--rival-teacher-omega) flies mpcofA / pid / lqi on all-in through long_score
(score_classical_baseline teacher_pos_omega, ABI >= 97); --rival-knobs binds row B88 only (mpcofBt) and every other id
refuses it — allin, long_score and track alike (never silently dropped).
Fast: no wheel, no caches (the scorer call and the child process are stubbed)."""
import dataclasses as dc
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # THIS checkout's wnn package (never the live tree)

import pytest  # noqa: E402

from wnn.control_bench.scoring import allin as A  # noqa: E402
from wnn.control_bench.scoring import long_score as L  # noqa: E402
from wnn.control_bench.scoring import track as T  # noqa: E402
from wnn.control_bench.scoring.rival_variant import RivalVariant as RV  # noqa: E402

KNOBS = (0.25, 100.0, 0.125, 0.02)


@dc.dataclass(frozen=True)
class _Ec:
	alt_integral: str = "off"
	teacher_pos_omega: float | None = None


def test_long_score_argv_carries_ai_and_omega():
	assert RV().long_score_argv() == []
	assert RV(ai="pi").long_score_argv() == ["--alt-integral", "pi"]
	assert RV(tpo=2.0).long_score_argv() == ["--rival-teacher-omega", "2"]
	assert RV(ai="pi", tpo=2.0).long_score_argv() == ["--alt-integral", "pi", "--rival-teacher-omega", "2"]


def test_knobs_have_no_classical_binding():
	assert RV(tpo=2.0).classical_ok() and not RV(knobs=KNOBS).classical_ok()
	with pytest.raises(SystemExit, match="no knob binding"):
		RV(knobs=KNOBS).require_classical("mpcofA")
	with pytest.raises(AssertionError):
		RV(knobs=KNOBS).long_score_argv()


def test_variant_arg_round_trips_the_child_argv():
	for v in (RV(), RV(ai="pi"), RV(tpo=2.0), RV(ai="pole3", tpo=0.5)):
		assert L.variant_arg(v.long_score_argv()) == v
	with pytest.raises(SystemExit):
		L.variant_arg(["--bogus", "1"])


def test_variant_meta_is_empty_for_the_published_row():
	assert L.variant_meta(RV()) == {}
	assert L.variant_meta(RV(ai="pi")) == {"alt_integral": "pi"}
	assert list(L.variant_meta(RV(ai="pi", tpo=2.0)).items()) == [("alt_integral", "pi"), ("teacher_pos_omega", 2.0)]


def _stub_rival_scorer(monkeypatch, seen):
	class _A:
		test_episodes = 1
	monkeypatch.setattr(L, "load_run", lambda tag: (tag, "", _A(), "EC0"))
	monkeypatch.setattr(L, "long_ec", lambda ec0, cell, s: (_Ec(), 10))
	monkeypatch.setattr(L, "UNITS", [1])

	def call(a, ec, unit, rv, cell, axes):
		seen.append(ec)
		ax = dict(episodes_all=1, episodes_hold=1, err_yaw=0.0, err_roll=0.0, err_pitch=0.0)
		return dict(stable_rate=1.0, mean_attitude_error_deg=0.1, mean_steady_error_deg=0.1, mean_position_error_m=0.1,
		            axes=ax, lit=[0, 1, 0.0, 0.0, 0.0]), None, None, None
	monkeypatch.setattr(L, "rival_call", call)


@pytest.mark.parametrize("k", ["mpcofA", "pid", "lqi"])
def test_score_rival_flies_the_variant(monkeypatch, k):
	monkeypatch.delenv("ALLIN_ERR_REF", raising=False)
	seen = []
	_stub_rival_scorer(monkeypatch, seen)
	L.score(k, "all", 0.01)
	L.score(k, "all", 0.01, RV(ai="pi", tpo=2.0))
	assert seen == [_Ec(), _Ec(alt_integral="pi", teacher_pos_omega=2.0)]


def test_score_rival_refuses_knobs_before_flying(monkeypatch):
	seen = []
	_stub_rival_scorer(monkeypatch, seen)
	with pytest.raises(SystemExit, match="no knob binding"):
		L.score("pid", "all", 0.01, RV(knobs=KNOBS))
	assert seen == []


def test_long_score_refuses_a_student_variant():
	with pytest.raises(SystemExit, match="rivals only"):
		L.score("l2bnm_s1", "all", 10.0, RV(tpo=2.0))


@pytest.mark.parametrize("k", ["mpcofA", "pid", "lqi", "mpcofB"])
def test_allin_refuses_knobs_outside_row_b88(k):
	with pytest.raises(SystemExit, match="no knob binding"):
		A.refuse_variant(k, RV(knobs=KNOBS))


def test_allin_accepts_the_omega_for_every_rival():
	for k in ("mpcofA", "pid", "lqi", "mpcofB", "mpcofBt"):
		A.refuse_variant(k, RV(tpo=2.0))
	A.refuse_variant("mpcofBt", RV(knobs=KNOBS))
	with pytest.raises(SystemExit, match="its run's own flags"):
		A.refuse_variant("l2bnm_s1", RV(tpo=2.0))


def _stub_allin_child(monkeypatch, tmp_path, seen):
	monkeypatch.setenv("ALLIN_DATA", str(tmp_path))
	monkeypatch.delenv("ALLIN_POS_SENSOR", raising=False)
	monkeypatch.delenv("ALLIN_ERR_REF", raising=False)
	monkeypatch.setattr(A, "run_child", lambda module, args: seen.update(module=module, args=args))
	monkeypatch.setattr(A, "summary_npz", lambda k, h, npz: dict(controller=k, stable=100.0, err=0.1, steady=0.1,
	                                                              pos=0.1, fails=0, episodes=3500))
	monkeypatch.setattr(A, "write_summary", lambda path, s: seen.update(path=path, s=s))


def test_allin_score_long_writes_the_variant_cache(monkeypatch, tmp_path):
	seen = {}
	_stub_allin_child(monkeypatch, tmp_path, seen)
	A.score("mpcofA", 10.0, RV(tpo=2.0))
	assert seen["module"] == "wnn.control_bench.scoring.long_score"
	assert seen["args"][-2:] == ["--rival-teacher-omega", "2"]
	assert Path(seen["path"]).name == "mpcofA+tpo-2__all__10s.yaml"
	s = seen["s"]
	assert s["controller"] == "mpcofA+tpo-2" and s["teacher_pos_omega"] == 2.0 and "alt_integral" not in s
	assert s["gate"] == "probe gate n/a (rival variant re-score)"


def test_allin_score_long_ai_only_keeps_its_summary(monkeypatch, tmp_path):
	seen = {}
	_stub_allin_child(monkeypatch, tmp_path, seen)
	A.score("pid", 10.0, RV(ai="pi"))
	s = seen["s"]
	assert s["controller"] == "pid+ai-pi" and s["alt_integral"] == "pi" and "teacher_pos_omega" not in s
	assert s["gate"] == "probe gate n/a (alt-integral re-score)"
	assert seen["args"][-2:] == ["--alt-integral", "pi"]


@pytest.mark.parametrize("k", ["mpcofA", "pid", "lqi"])
def test_track_refuses_knobs_for_a_classical_rival(k):
	with pytest.raises(SystemExit, match="no knob binding"):
		T._resolve(k, "all", 15.0, None, "off", None, RV(knobs=KNOBS))


def test_track_keeps_knobs_for_the_row_b_probe():
	att, own, out = T._resolve("mpcofB", "all", 15.0, None, "off", None, RV(knobs=KNOBS))
	assert "+k-0.25-100-0.125-0.02" in Path(out).name
