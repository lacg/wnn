"""CTRL-151 A3: the stage-select HOLD term (`--select-hold wobble`, wnn.control.hold_select, controller ABI 98).

  H1  hold_value: (diverged, mean wobble deg); an empty pool refuses
  H2  hold_rank_winner: a constant hold term = the --select-tail winner exactly (invariant); the hold term
      re-picks among near-tied fits; without --select-tail it is rank(fit) + rank(hold)
  H3  hold_episode_config drops the eval figure (and a shape); no --track = ec unchanged; the VAL hold read is 10 s
  H4  --select-hold: default off; a bad mode / no --translation refuses at launch
  H5  _select_headline_stage, flag OFF: no hold read, no wobble sink, the fit winner (byte-level contract:
      every VAL call is the pre-flag call)
  H6  _select_headline_stage, flag ON: one hold read per (candidate, VAL unit), on the VAL units only, on the
      hold episode config, and the headline = argmin rank(fit) + rank(hold)
  H7  (wheel ABI 98 + a recorded trace) the Rust band (tilt_wobble_band_rms) reproduces the diagnosis'
      numpy `dtilt_mid_win` (/tmp/ctrl_gap_hold/decomp.py) per episode

Run:  PYTHONPATH=src/wnn:src python -m pytest -q tests/controller_ctrl151_hold_select.py
H7 needs the ABI-98 wheel on sys.path (the private site) and CTRL151_TRACE_DIR (default /tmp/ctrl_gap_hold).
"""

from __future__ import annotations

import dataclasses as dc
import math
import os
from types import SimpleNamespace as ns

import pytest

R = math.radians


# ---------------------------------------------------------------- H1
def test_hold_value():
	from wnn.control.hold_select import hold_value
	assert hold_value([R(1.0), R(3.0)], "k") == pytest.approx((0, 2.0))
	n, m = hold_value([R(1.0), float("nan"), R(2.0)], "k")
	assert n == 1 and m == pytest.approx(1.5)
	assert hold_value([float("nan")], "k") == (1, math.inf)
	with pytest.raises(RuntimeError):
		hold_value([], "k")


# ---------------------------------------------------------------- H2
def test_hold_rank_winner():
	from wnn.control.hold_select import hold_rank_winner
	from wnn.control.select_tail import tail_rank_winner
	labels = ["A", "B", "C", "D"]
	fits = {"A": 0.10, "B": 0.11, "C": 0.30, "D": 0.12}
	tails = {"A": 3.0, "B": 2.0, "C": 1.0, "D": 2.5}
	same = {l: (0, 1.0) for l in labels}
	assert hold_rank_winner(labels, fits, tails, same)[0] == tail_rank_winner(labels, fits, tails)[0]
	# The hold term re-picks: A wobbles, B and D are still; without a tail B (2nd fit) wins.
	holds = {"A": (0, 1.2), "B": (0, 0.3), "C": (0, 0.2), "D": (0, 0.5)}
	w, comb = hold_rank_winner(labels, fits, {}, holds)
	assert w == "B" and comb["B"] == pytest.approx(2.0 + 2.0)
	# A crash in hover ranks behind any wobble.
	holds["B"] = (1, 0.1)
	assert hold_rank_winner(labels, fits, {}, holds)[1]["B"] == pytest.approx(2.0 + 4.0)


# ---------------------------------------------------------------- H3
def test_hold_episode_config():
	from wnn.control.hold_select import hold_episode_config
	from wnn.control.track_config import TrackConfig
	tr = TrackConfig(eval_period_s=5.5)
	h = hold_episode_config(_dc_ec(tr))
	assert h.track.eval_period_s is None and h.track.eval_shape is None and h.track.lead_s == tr.lead_s
	assert h.steps_per_episode == 5000                                   # the all-in reference: horizon untouched
	assert hold_episode_config(_dc_ec(None)).track is None
	from wnn.control.hold_select import val_hold_episode_config
	v = val_hold_episode_config(_dc_ec(tr))
	assert v.steps_per_episode == 10000 and v.track.eval_period_s is None


@dc.dataclass(frozen=True)
class _Ec:
	track: object
	dt: float = 0.001
	steps_per_episode: int = 5000


def _dc_ec(tr):
	return _Ec(track=tr)


# ---------------------------------------------------------------- H4
def test_flag_and_validation():
	from wnn.control import phased_ga as P
	from wnn.control.hold_select import validate_select_hold
	ap = P.build_arg_parser()
	assert ap.parse_args([]).select_hold == "off"
	assert ap.parse_args(["--select-hold", "wobble"]).select_hold == "wobble"
	with pytest.raises(SystemExit):
		ap.parse_args(["--select-hold", "steady"])
	with pytest.raises(SystemExit):
		validate_select_hold(ns(select_hold="wobble", translation=False))
	validate_select_hold(ns(select_hold="wobble", translation=True))
	validate_select_hold(ns(select_hold="off", translation=False))


# ---------------------------------------------------------------- H5 / H6
VAL = [501, 502, 503]


class _Calc:
	name = "fake"
	aggregation = "arithmetic"

	def fitness(self, ms):
		return [m.mean_attitude_error_deg for m in ms]


def _metrics(err):
	return ns(acc=1.0, stable_rate=1.0, mean_attitude_error_deg=err, reward=-1.0, fitness=-1.0,
	          mean_steady_error_deg=err, motor_jerk_mean=0.1, mono_violations_total=0.0, mean_effort=0.5,
	          mean_altitude_error_m=None, mean_position_error_m=None, mean_dx_m=None, mean_dy_m=None,
	          mean_position_hold_m=None, mean_dz_hold_m=None, mean_mid_error_deg=None)


@pytest.fixture
def selector(monkeypatch):
	from wnn.control import phased_ga as P
	calls = []
	err = {"g0": 1.00, "g1": 1.01, "g2": 1.50}          # fit: g0 < g1 < g2
	wob = {"g0": 2.0, "g1": 0.3, "g2": 0.4}             # hold: g1 < g2 < g0

	def fake_val(args, ec, spec, genome, final_population, vs, train, stage_label="",
	             episode_sink=None, wobble_sink=None, threshold_ec=None):
		calls.append((genome.name, vs, stage_label, ec, wobble_sink is not None, threshold_ec))
		assert vs in VAL, "a stage-select read on a non-VAL unit"
		if wobble_sink is not None:
			wobble_sink.extend([R(wob[genome.name])] * 4)
		return _metrics(err[genome.name])

	monkeypatch.setattr(P, "_holdout_report", fake_val)
	monkeypatch.setattr(P, "checked_val_unit_seeds", lambda args, seeds: list(VAL))
	monkeypatch.setattr(P, "_stage_select_calculator", lambda args: _Calc())
	monkeypatch.setattr(P, "_maybe_holdout", lambda *a, **k: _metrics(9.0))
	fake_hold_evaluator(monkeypatch, calls, wob, err)
	from wnn.control.track_config import TrackConfig
	ec = _dc_ec(TrackConfig(eval_period_s=5.5))
	pop = [ns(name=f"g{i}", cells=object()) for i in range(3)]
	entries = [("NEURONS", ns(tag="N"), ns(final_population=pop, best_genome=pop[0]))]

	def run(hold):
		calls.clear()
		args = ns(select_hold=hold, select_tail="off", stage_select_dedupe="off", track_val_T=None,
		          stage_select_top_k=3, test_episodes=4, eval_episodes=4, train_workers=1, num_eval_folds=5)
		h = P._select_headline_stage(args, ec, ns(val=500, train=7), entries, {"NEURONS": _metrics(1.0)})
		return h, list(calls)
	run.wob = wob
	return run


def fake_hold_evaluator(monkeypatch, calls, wob, err):
	"""CTRL-163: the stage-select hold read is batched (phased_ga._val_hold_terms_batched): ControllerEvaluator
	stands in, logging one call per (genome, VAL unit) in fake_val's layout — (name, unit, label, the HOLD config,
	wobble armed, the config the thresholds were fit on) — and filling the per-genome wobble by batch index."""
	from wnn.control import phased_ga as P

	class _Ev:
		def __init__(self, spec, num_eval_episodes, seed, episode_config, thresholds, rg_config,
		             max_train_workers, num_eval_folds):
			self.seed, self.ec, self.thr_ec = seed, episode_config, thresholds.ec
			self.tilt_wobble_by_genome = None
			self.score_mid_window = False

		def score_genomes(self, genomes):
			assert self.tilt_wobble_by_genome == {}, "the batched hold read must arm the per-genome sink"
			for i, g in enumerate(genomes):
				calls.append((g.name, self.seed, "BATCH-VALHOLD", self.ec, True, self.thr_ec))
				self.tilt_wobble_by_genome[i] = [R(wob[g.name])] * 4
			return [_metrics(err[g.name]) for g in genomes]

	monkeypatch.setattr(P, "ControllerEvaluator", _Ev)
	monkeypatch.setattr(P, "_test_thresholds", lambda args, ec, *a, **k: ns(ec=ec))
	monkeypatch.setattr(P, "_rg_config", lambda *a, **k: None)
	monkeypatch.setattr(P, "mid_armed_from_args", lambda args: False)


def test_flag_off_is_the_pre_flag_selection(selector):
	h, calls = selector("off")
	assert h.key == "NEURONS#0"
	assert len(calls) == 3 * len(VAL) and not any(c[4] or c[5] is not None for c in calls)
	assert not any("VALHOLD" in c[2] for c in calls)


def test_flag_on_reads_hold_on_val_and_reranks(selector):
	h, calls = selector("wobble")
	hold_calls = [c for c in calls if c[4]]
	assert len(hold_calls) == 3 * len(VAL)
	assert {c[1] for c in hold_calls} == set(VAL)
	assert all("VALHOLD" in c[2] and c[3].track.eval_period_s is None for c in hold_calls)
	# The hold read flies 10 s; its address thresholds are fit on the RUN's episode config (5 s, the figure).
	assert all(c[3].steps_per_episode == 10000 and c[5].steps_per_episode == 5000
	           and c[5].track.eval_period_s == 5.5 for c in hold_calls)
	assert all(c[3].track.eval_period_s == 5.5 and c[5] is None for c in calls if not c[4])
	# R = rank(fit) + rank(hold): g0 = 1 + 3 = 4, g1 = 2 + 1 = 3, g2 = 3 + 2 = 5 -> g1 (flag off: g0).
	assert h.key == "NEURONS#1"


# ---------------------------------------------------------------- H7
def _decomp():
	import importlib.util
	d = os.environ.get("CTRL151_TRACE_DIR", "/tmp/ctrl_gap_hold")
	p = os.path.join(d, "decomp.py")
	if not os.path.exists(p):
		return None, d
	spec = importlib.util.spec_from_file_location("ctrl151_decomp", p)
	m = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(m)
	return m, d


def test_rust_band_reproduces_the_diagnosis():
	import numpy as np
	try:
		from wnn.control import _accel
		band = _accel._ctl.tilt_wobble_band_rms
	except Exception:
		pytest.skip("the ABI-98 controller wheel is not on sys.path")
	m, d = _decomp()
	traces = sorted(f for f in os.listdir(d) if f.endswith(".npz") and "twtm" in f) if m else []
	if not traces:
		pytest.skip(f"no diagnosis traces in {d}")
	n = 0
	for f in traces[:2]:
		tr = m.load(os.path.join(d, f))
		dt = float(tr[1, 3] - tr[0, 3])
		for ep in np.unique(tr[:, 1])[:8]:
			r = tr[tr[:, 1] == ep]
			if r[0, 36] > 0:
				continue
			want = m.episode(r, dt)["dtilt_mid_win"]
			win = (r[:, 2] - 1) >= np.ceil(0.8 * r[:, 2].max() - 1e-9)
			rr, rp = m.ref_tilt(r)
			got = math.degrees(band(list(r[win, 28] - rr[win]), list(r[win, 29] - rp[win]), dt))
			assert got == pytest.approx(want, rel=1e-9, abs=1e-12), f"{f} ep {ep}"
			n += 1
	assert n > 0
