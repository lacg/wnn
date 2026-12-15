"""CTRL-159 A1: the stage-select hold GATE (`--select-hold gate`, wnn.control.hold_select).

  G1  hold_gate_survivors: no hover crash and wobble <= the median of the non-crashed (even count = mean of the
      middle two, so at least half survive); all crashed -> the fewest crashes; never empty
  G2  hold_gate_winner: R is the OFF-mode R (rank(fit) [+ rank(tail)]) over the WHOLE pool, so whenever the off-mode
      winner survives the pick is identical (with and without --select-tail); otherwise the best-R survivor
  G3  _select_headline_stage, gate: the same VAL hold reads as wobble (VAL units only), the headline = the best-fit
      survivor; when the fit winner holds well the headline is the flag-off headline
  G4  --select-hold gate validates like wobble (needs --translation); provenance select= suffix ',hold=gate'
  G5  A2 --select-hold-pool full: default topk (A1 / flag-off identical: no extra read); refused without the gate;
      the pool = top-K union + the rest of the last stage; every member flies the VAL hold read, only survivors fly
      the tracking read, the off-mode fit runs on the survivors, and A2 CAN publish a genome outside the top-K;
      an arch-only extra member is tracking-read first (its cells); --recalc-headline loads the whole last stage

Run:  PYTHONPATH=src/wnn:src python -m pytest -q tests/controller_ctrl159_hold_gate.py
"""

from __future__ import annotations

from types import SimpleNamespace as ns

import pytest

from controller_ctrl151_hold_select import R, VAL, _Calc, _dc_ec, _metrics, selector  # noqa: F401  (CTRL-151 fixtures)


# ---------------------------------------------------------------- G1
def test_hold_gate_survivors():
	from wnn.control.hold_select import hold_gate_survivors
	labels = ["A", "B", "C", "D"]
	holds = {"A": (0, 1.2), "B": (0, 0.3), "C": (1, 0.1), "D": (0, 0.5)}
	assert hold_gate_survivors(labels, holds) == ["B", "D"]          # median of {1.2, 0.3, 0.5} = 0.5; C crashed
	holds["C"] = (0, 0.1)
	assert hold_gate_survivors(labels, holds) == ["B", "C"]          # even: median = (0.3 + 0.5) / 2 = 0.4
	same = {l: (0, 0.7) for l in labels}
	assert hold_gate_survivors(labels, same) == labels               # a constant hold term vetoes nobody
	crashed = {"A": (2, 0.1), "B": (1, 0.9), "C": (1, 0.2), "D": (3, 0.0)}
	assert hold_gate_survivors(labels, crashed) == ["B", "C"]        # all crashed: the fewest crashes


# ---------------------------------------------------------------- G2
def test_hold_gate_winner_invariant_and_veto():
	from wnn.control.hold_select import hold_gate_winner
	from wnn.control.select_tail import tail_rank_winner
	labels = ["A", "B", "C", "D"]
	fits = {"A": 0.10, "B": 0.11, "C": 0.30, "D": 0.12}
	tails = {"A": 3.0, "B": 2.0, "C": 1.0, "D": 2.5}
	off_tail, off_comb = tail_rank_winner(labels, fits, tails)
	# The off-mode winner holds well -> identical pick and identical R (with --select-tail).
	good = {"A": (0, 0.9), "B": (0, 0.2), "C": (0, 1.5), "D": (0, 0.3)}
	assert off_tail == "B"
	w, comb, surv = hold_gate_winner(labels, fits, tails, good)
	assert w == off_tail and comb == off_comb and "B" in surv
	# Without --select-tail: the off winner is the fit winner A; vetoed (worst wobble) -> the next-best survivor.
	bad = {"A": (0, 2.0), "B": (0, 0.2), "C": (0, 1.5), "D": (0, 0.3)}
	w, comb, surv = hold_gate_winner(labels, fits, {}, bad)
	assert surv == ["B", "D"] and w == "B" and comb["A"] == pytest.approx(1.0)
	# Removing candidates never re-ranks the survivors (Borda over the whole pool): D keeps its off-mode R.
	assert comb["D"] == pytest.approx(3.0)


# ---------------------------------------------------------------- G3
def test_gate_vetoes_the_poor_holding_fit_winner(selector):  # noqa: F811
	# fixture: fit g0 < g1 < g2, wobble g0 = 2.0 (worst), g1 = 0.3, g2 = 0.4 -> median 0.4, g0 vetoed -> g1.
	h, calls = selector("gate")
	hold_calls = [c for c in calls if c[4]]
	assert len(hold_calls) == 3 * len(VAL) and {c[1] for c in hold_calls} == set(VAL)
	assert all("VALHOLD" in c[2] for c in hold_calls)
	assert h.key == "NEURONS#1"
	h_off, _ = selector("off")
	assert h_off.key == "NEURONS#0"


def test_gate_keeps_a_well_holding_fit_winner(selector, monkeypatch):  # noqa: F811
	import controller_ctrl151_hold_select as T
	# Re-run with g0 the best holder: the gate must return the flag-off headline.
	h_off, _ = selector("off")
	from wnn.control import phased_ga as P
	real = P._holdout_report

	def swap(args, ec, spec, genome, final_population, vs, train, stage_label="", episode_sink=None,
	         wobble_sink=None, threshold_ec=None):
		m = real(args, ec, spec, genome, final_population, vs, train, stage_label, episode_sink, None, threshold_ec)
		if wobble_sink is not None:
			wobble_sink.extend([T.R({"g0": 0.1, "g1": 0.3, "g2": 0.4}[genome.name])] * 4)
		return m

	monkeypatch.setattr(P, "_holdout_report", swap)
	h, _ = selector("gate")
	assert h.key == h_off.key == "NEURONS#0"


# ---------------------------------------------------------------- G4
def test_gate_validation_and_token():
	from wnn.control.hold_select import SELECT_HOLD_MODES, hold_token, validate_select_hold
	assert "gate" in SELECT_HOLD_MODES
	validate_select_hold(ns(select_hold="gate", translation=True))
	with pytest.raises(SystemExit):
		validate_select_hold(ns(select_hold="gate", translation=False))
	assert hold_token(ns(select_hold="gate")) == ",hold=gate"
	assert hold_token(ns(select_hold="off")) == ""


# ---------------------------------------------------------------- G5
ERR6 = {f"g{i}": 1.0 + 0.01 * i for i in range(6)}                  # fit: g0 < g1 < ... < g5
WOB6 = {"g0": 2.0, "g1": 1.5, "g2": 0.9, "g3": 0.2, "g4": 0.3, "g5": 1.0}


@pytest.fixture
def pool6(monkeypatch):
	"""One NEURONS stage with SIX members, top-K 2: A1 sees g0, g1; A2 sees all six."""
	from wnn.control import phased_ga as P
	calls = []

	def fake_val(args, ec, spec, genome, final_population, vs, train, stage_label="",
	             episode_sink=None, wobble_sink=None, threshold_ec=None):
		calls.append((genome.name, vs, "VALHOLD" in stage_label))
		assert vs in VAL, "a stage-select read on a non-VAL unit"
		if genome.cells is None:
			genome.cells = object()          # the tracking read stamps an arch-only candidate's cells
		if wobble_sink is not None:
			wobble_sink.extend([R(WOB6[genome.name])] * 4)
		return _metrics(ERR6[genome.name])

	monkeypatch.setattr(P, "_holdout_report", fake_val)
	monkeypatch.setattr(P, "checked_val_unit_seeds", lambda args, seeds: list(VAL))
	monkeypatch.setattr(P, "_stage_select_calculator", lambda args: _Calc())
	monkeypatch.setattr(P, "_maybe_holdout", lambda *a, **k: _metrics(9.0))
	from wnn.control.track_config import TrackConfig
	ec = _dc_ec(TrackConfig(eval_period_s=5.5))

	def run(hold, pool=None, arch_only=()):
		calls.clear()
		pop = [ns(name=f"g{i}", cells=None if f"g{i}" in arch_only else object()) for i in range(6)]
		entries = [("NEURONS", ns(tag="N"), ns(final_population=pop, best_genome=pop[0]))]
		args = ns(select_hold=hold, select_tail="off", stage_select_dedupe="off", track_val_T=None, stage_select_top_k=2)
		if pool is not None:
			args.select_hold_pool = pool
		h = P._select_headline_stage(args, ec, ns(val=500, train=7), entries, {"NEURONS": _metrics(1.0)})
		return h, list(calls)
	return run


def _reads(calls, hold: bool) -> set:
	return {c[0] for c in calls if c[2] == hold}


def test_pool_flag_default_and_refusal():
	from wnn.control import phased_ga as P
	from wnn.control.hold_select import hold_token, validate_select_hold
	ap = P.build_arg_parser()
	assert ap.parse_args([]).select_hold_pool == "topk"
	assert ap.parse_args(["--select-hold", "gate", "--select-hold-pool", "full"]).select_hold_pool == "full"
	with pytest.raises(SystemExit):
		validate_select_hold(ns(select_hold="wobble", select_hold_pool="full", translation=True))
	with pytest.raises(SystemExit):
		validate_select_hold(ns(select_hold="off", select_hold_pool="full", translation=True))
	validate_select_hold(ns(select_hold="gate", select_hold_pool="full", translation=True))
	assert hold_token(ns(select_hold="gate", select_hold_pool="full")) == ",hold=gate,hold_pool=full"
	assert hold_token(ns(select_hold="gate", select_hold_pool="topk")) == ",hold=gate"


def test_flag_off_and_a1_untouched_by_the_pool_flag(pool6):
	h, calls = pool6("off")
	assert h.key == "NEURONS#0" and _reads(calls, False) == {"g0", "g1"} and not _reads(calls, True)
	# A1 (pool topk, explicit or absent): the gate over g0, g1 only (median 1.75 -> g1); no extra member is read.
	for pool in (None, "topk"):
		h, calls = pool6("gate", pool)
		assert h.key == "NEURONS#1", pool
		assert _reads(calls, False) == {"g0", "g1"} and _reads(calls, True) == {"g0", "g1"}


def test_a2_selects_outside_the_top_k(pool6):
	# A2: hold over all six (median (0.9 + 1.0) / 2 = 0.95 -> g2, g3, g4 survive); tracking reads = the top-K union
	# (A1's reads) + the surviving extras only (g5 vetoed: never tracking-read); fit over the survivors -> g2,
	# a genome A1 never sees (outside the top-2).
	h, calls = pool6("gate", "full")
	assert _reads(calls, True) == {f"g{i}" for i in range(6)}
	assert _reads(calls, False) == {"g0", "g1", "g2", "g3", "g4"}
	assert h.key == "NEURONS#2" and h.genome.name == "g2"
	assert h.population[0] is h.genome and len(h.population) == 6


def test_a2_arch_only_extra_is_tracking_read_first(pool6):
	h, calls = pool6("gate", "full", arch_only=("g5",))
	g5 = [i for i, c in enumerate(calls) if c[0] == "g5"]
	assert not calls[g5[0]][2], "an arch-only extra member must fly the tracking read (its cells) before the hold read"
	assert h.key == "NEURONS#2"
