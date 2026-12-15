"""CTRL-159 A1: the stage-select hold GATE (`--select-hold gate`, wnn.control.hold_select).

  G1  hold_gate_survivors: no hover crash and wobble <= the median of the non-crashed (even count = mean of the
      middle two, so at least half survive); all crashed -> the fewest crashes; never empty
  G2  hold_gate_winner: R is the OFF-mode R (rank(fit) [+ rank(tail)]) over the WHOLE pool, so whenever the off-mode
      winner survives the pick is identical (with and without --select-tail); otherwise the best-R survivor
  G3  _select_headline_stage, gate: the same VAL hold reads as wobble (VAL units only), the headline = the best-fit
      survivor; when the fit winner holds well the headline is the flag-off headline
  G4  --select-hold gate validates like wobble (needs --translation); provenance select= suffix ',hold=gate'

Run:  PYTHONPATH=src/wnn:src python -m pytest -q tests/controller_ctrl159_hold_gate.py
"""

from __future__ import annotations

from types import SimpleNamespace as ns

import pytest

from controller_ctrl151_hold_select import VAL, selector  # noqa: F401  (the CTRL-151 stage-select fixture)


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
