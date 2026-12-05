"""CTRL-121 --track-val-T: the stage-select VAL units fly every listed figure period, pooled.

  unset (default) : today's VAL — one call per unit on the eval config as is, the same stage
                    labels, the same headline, byte-identical stdout.
  3.5,5.5         : each unit is flown at T=3.5 AND T=5.5 (eval_period_s set per call), the
                    candidate's val metrics average over units x periods — a candidate that
                    wins at 5.5 but loses at 3.5 can lose the pick.

The val scorer is monkeypatched (no simulator): it returns metrics keyed by (genome, period),
read off the eval config it is handed — the only channel the period can travel through.
"""
import contextlib
import dataclasses as dc
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "wnn"))

from wnn.control import phased_ga as P
from wnn.control.track_config import TrackConfig
from wnn.control.val_track_periods import (parse_track_val_T, track_val_token, val_episode_configs,
                                           validate_track_val_T)


@dc.dataclass
class _Ec:
	"""The two fields the selector path touches: the tracking task and nothing else."""
	track: TrackConfig


def _metric(err, jerk):
	return SimpleNamespace(reward=-err, acc=1.0, stable_rate=1.0, mean_attitude_error_deg=err,
	                       mean_steady_error_deg=1.0, motor_jerk_mean=jerk,
	                       mono_violations_total=0.0, mean_effort=0.5)


# A is the 5.5 specialist (best there, poor at 3.5); B is slightly worse at 5.5, far better at 3.5.
_TABLE = {("A", 5.5): _metric(1.0, 0.4), ("A", 3.5): _metric(6.0, 0.4),
          ("B", 5.5): _metric(1.2, 0.4), ("B", 3.5): _metric(2.0, 0.4),
          ("C", 5.5): _metric(2.5, 0.4), ("C", 3.5): _metric(7.0, 0.4)}


class _Genome:
	def __init__(self, name: str):
		self.name, self.cells = name, None


def _entries():
	pops = {"NEURONS": [_Genome("A"), _Genome("B")], "MEMORY": [_Genome("C")]}
	return [(label, SimpleNamespace(tag=label), SimpleNamespace(best_genome=pop[0], final_population=pop))
	        for label, pop in pops.items()]


def _args(val_t=None):
	base = dict(fit_weight_err_sq=0.7, fit_weight_stable=0.0, fit_weight_jerk=0.3,
	            fit_weight_mono=0.0, fit_weight_steady=0.0, fit_weight_effort=0.0,
	            fit_aggregation="zscore", zrank_clamp=3.0, stage_select_top_k=3, val_units=2,
	            track="fig8")
	if val_t is not None:
		base["track_val_T"] = val_t
	return SimpleNamespace(**base)


@pytest.fixture
def seen(monkeypatch):
	calls = []

	def fake_holdout(args, ec, spec, genome, final_population, vs, train, stage_label="",
	                 episode_sink=None):
		t = ec.track.eval_period_s
		calls.append((genome.name, vs, t, stage_label))
		return _TABLE[(genome.name, t)]

	monkeypatch.setattr(P, "_holdout_report", fake_holdout)
	monkeypatch.setattr(P, "_maybe_holdout", lambda *a, **k: _metric(1.0, 1.0))
	return calls


def _run(args):
	seeds = SimpleNamespace(val=1000, train=7, test=11)
	ec = _Ec(track=TrackConfig(eval_period_s=5.5))
	out = io.StringIO()
	with contextlib.redirect_stdout(out):
		pick = P._select_headline_stage(args, ec, seeds, _entries(), {})
	return pick, out.getvalue(), ec


def test_flag_off_is_todays_selection(seen):
	"""Unset == a namespace without the attribute == '' (falsy): one call per unit at the eval
	period, labels '<key>-VAL<seed>', the 5.5 specialist A wins, stdout identical."""
	pick_absent, out_absent, ec = _run(_args())
	calls_absent = list(seen)
	seen.clear()
	pick_none, out_none, _ = _run(_args(""))
	assert out_none == out_absent and list(seen) == calls_absent
	assert all(t == 5.5 for _, _, t, _ in calls_absent)
	assert [lbl for *_, lbl in calls_absent][:2] == ["NEURONS#0-VAL1000", "NEURONS#0-VAL1001"]
	assert len(calls_absent) == 3 * 2
	assert pick_absent.genome.name == "A"
	assert "--track-val-T" not in out_absent
	assert ec.track.eval_period_s == 5.5


def test_multi_period_pools_units_x_periods(seen):
	"""Each unit flies 3.5 then 5.5 (unit-major); the pooled mean picks B, the all-round tracker.
	The eval config handed in is never mutated (the in-run TEST blocks keep --track-eval-T)."""
	pick, out, ec = _run(_args("3.5,5.5"))
	a_calls = [(vs, t, lbl) for g, vs, t, lbl in seen if g == "A"]
	assert a_calls == [(1000, 3.5, "NEURONS#0-VAL1000-T3.5"), (1000, 5.5, "NEURONS#0-VAL1000-T5.5"),
	                   (1001, 3.5, "NEURONS#0-VAL1001-T3.5"), (1001, 5.5, "NEURONS#0-VAL1001-T5.5")]
	assert len(seen) == 3 * 2 * 2
	assert pick.genome.name == "B"
	assert "--track-val-T 3.5,5.5" in out and "T=3.5 s, T=5.5 s" in out
	assert ec.track.eval_period_s == 5.5


def test_single_period_overrides_val_only(seen):
	"""One listed period: VAL flies it instead of --track-eval-T (labels carry -T<T>)."""
	pick, _out, _ec = _run(_args("3.5"))
	assert {t for _, _, t, _ in seen} == {3.5}
	assert pick.genome.name == "B"


def test_parse_validate_token():
	assert parse_track_val_T("3.5,5.5") == (3.5, 5.5)
	for bad in ("", "3.5,x", "0,5.5", "-1", "3.5,3.5", "nan"):
		with pytest.raises(SystemExit):
			parse_track_val_T(bad)
	validate_track_val_T(_args("3.5,5.5"))
	validate_track_val_T(SimpleNamespace(track="off"))          # unset: nothing to check
	with pytest.raises(SystemExit):
		validate_track_val_T(SimpleNamespace(track="off", track_val_T="3.5"))
	assert track_val_token(_args()) == "" and track_val_token(_args("3.5,5.5")) == ",val_T=3.5+5.5"
	ec = _Ec(track=TrackConfig(eval_period_s=5.5))
	assert val_episode_configs(_args(), ec) == [("", ec)]
	assert [(s, e.track.eval_period_s) for s, e in val_episode_configs(_args("3.5,5.5"), ec)] == \
		[("-T3.5", 3.5), ("-T5.5", 5.5)]


def test_cli_default_unset_and_registered():
	ap = P.build_arg_parser()
	assert ap.parse_args([]).track_val_T is None
	assert ap.parse_args(["--track-val-T", "3.5,5.5"]).track_val_T == "3.5,5.5"
	from wnn.ram.experiments.params import KNOWN_PARAMS
	assert "controller_track_val_T" in KNOWN_PARAMS
	from wnn.control.flow_adapter import _refuse_unbuilt_keys
	with pytest.raises(ValueError):
		_refuse_unbuilt_keys({"controller_track_val_T": "3.5,5.5"})
	from wnn.control_bench.experiment.argv_rebuild import SELECT_FLAGS
	assert "--track-val-T" in SELECT_FLAGS
