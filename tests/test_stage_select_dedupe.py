"""CTRL-118 --stage-select-dedupe: a genome listed by two stages is ranked ONCE.

The pool below is the mechanism in miniature: NEURONS#0 = A is carried unchanged into
MEMORY (MEMORY#0 = A', same fingerprint). Counted twice, A pulls the z-score median of
both columns onto its own values, its z goes to 0 and B wins; ranked once, A wins.

  off (default) : today's selection — copies scored and ranked, stdout byte-identical
                  to a namespace that predates the flag.
  on            : the copy is dropped before scoring (first listed copy kept).

The val scorer is monkeypatched (no simulator, no controller slot); the fitness combine
is the real one (ram_controller.fitness_combine).
"""
import contextlib
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "wnn"))

from wnn.control import phased_ga as P
from wnn.control.stage_select_dedupe import (collapse_duplicates, dedupe_token,
                                             validate_stage_select_dedupe)


class _Genome:
	"""A candidate with a fingerprint (the RecurrentArchGenome identity), a name the fake
	scorer keys its metrics by, and cells=None (arch-only: nothing to train here)."""

	def __init__(self, name: str, fp: tuple):
		self.name, self._fp, self.cells = name, fp, None

	def fingerprint(self) -> tuple:
		return self._fp


def _metric(err, jerk):
	return SimpleNamespace(reward=-err, acc=1.0, stable_rate=1.0, mean_attitude_error_deg=err,
	                       mean_steady_error_deg=1.0, motor_jerk_mean=jerk,
	                       mono_violations_total=0.0, mean_effort=0.5)


# (err, jerk) per genome name: A is the carried genome, A-copy its MEMORY listing.
_TABLE = {"A": _metric(1.4, 0.5), "A-copy": _metric(1.4, 0.5), "B": _metric(2.3, 0.3),
          "C": _metric(2.7, 0.2), "D": _metric(2.8, 0.5)}


def _entries():
	a = ("arch-A", "cells-A")
	pops = {"NEURONS": [_Genome("A", a), _Genome("B", ("arch-B", "cells-B"))],
	        "MEMORY": [_Genome("A-copy", a), _Genome("C", ("arch-C", "cells-C")),
	                   _Genome("D", ("arch-D", "cells-D"))]}
	return [(label, SimpleNamespace(tag=label),
	         SimpleNamespace(best_genome=pop[0], final_population=pop))
	        for label, pop in pops.items()]


def _args(dedupe=None):
	base = dict(fit_weight_err_sq=0.5, fit_weight_stable=0.0, fit_weight_jerk=0.5,
	            fit_weight_mono=0.0, fit_weight_steady=0.0, fit_weight_effort=0.0,
	            fit_aggregation="zscore", zrank_clamp=3.0, stage_select_top_k=3)
	if dedupe is not None:
		base["stage_select_dedupe"] = dedupe
	return SimpleNamespace(**base)


@pytest.fixture
def seen(monkeypatch):
	scored = []

	def fake_holdout(args, ec, spec, genome, final_population, vs, train, stage_label="",
	                 episode_sink=None):
		scored.append(genome.name)
		return _TABLE[genome.name]

	monkeypatch.setattr(P, "_holdout_report", fake_holdout)
	monkeypatch.setattr(P, "_maybe_holdout", lambda *a, **k: _metric(1.0, 1.0))
	return scored


def _run(args):
	seeds = SimpleNamespace(val=1000, train=7, test=11)
	out = io.StringIO()
	with contextlib.redirect_stdout(out):
		pick = P._select_headline_stage(args, None, seeds, _entries(), {})
	return pick, out.getvalue()


def test_flag_off_is_todays_selection(seen):
	"""off == a namespace without the attribute (the pre-flag call): same headline, same
	scored genomes, byte-identical stdout — and the copy still counts, so B wins."""
	pick_absent, out_absent = _run(_args())
	scored_absent = list(seen)
	seen.clear()
	pick_off, out_off = _run(_args("off"))
	assert out_off == out_absent
	assert list(seen) == scored_absent
	assert (pick_off.key, pick_off.label) == (pick_absent.key, pick_absent.label) == ("NEURONS#1", "NEURONS")
	assert "A-copy" in seen, "off must still score the duplicate listing"
	assert "dedupe" not in out_off


def test_flag_on_ranks_the_duplicate_once(seen):
	"""The copy is dropped before scoring; A is no longer counted twice and wins."""
	pick, out = _run(_args("on"))
	assert "A-copy" not in seen
	assert sorted(set(seen)) == ["A", "B", "C", "D"]
	assert (pick.key, pick.label) == ("NEURONS#0", "NEURONS")
	assert pick.genome.name == "A"
	assert "4 distinct genomes (fingerprint twins dropped: MEMORY#0=NEURONS#0)" in out
	assert "MEMORY#0       = NEURONS#0" in out
	assert "over ALL 4 candidates" in out and "(1 duplicate listing(s) collapsed)" in out


def test_collapse_keeps_first_copy_and_same_arch_mutants():
	g = lambda n, fp: _Genome(n, fp)
	cand = [("NEURONS#0", "NEURONS", None, g("a", ("x", 1))),
	        ("NEURONS#1", "NEURONS", None, g("b", ("x", 1))),      # within-stage twin
	        ("MEMORY#0", "MEMORY", None, g("c", ("x", 2))),        # same arch, other cells
	        ("MEMORY#1", "MEMORY", None, g("d", ("x", 1))),
	        ("MEMORY#2", "MEMORY", None, SimpleNamespace(name="e"))]  # no fingerprint
	kept, twin_of = collapse_duplicates(cand)
	assert [k for k, *_ in kept] == ["NEURONS#0", "MEMORY#0", "MEMORY#2"]
	assert twin_of == {"NEURONS#1": ("NEURONS", "NEURONS#0"), "MEMORY#1": ("MEMORY", "NEURONS#0")}


def test_provenance_token_and_validation():
	assert dedupe_token(_args()) == "" and dedupe_token(_args("off")) == ""
	assert dedupe_token(_args("on")) == ",dedupe=on"
	validate_stage_select_dedupe(_args("on"))
	with pytest.raises(SystemExit):
		validate_stage_select_dedupe(_args("yes"))


def test_cli_default_off_and_registered():
	ap = P.build_arg_parser()
	assert ap.parse_args([]).stage_select_dedupe == "off"
	assert ap.parse_args(["--stage-select-dedupe", "on"]).stage_select_dedupe == "on"
	from wnn.ram.experiments.params import KNOWN_PARAMS
	assert "controller_stage_select_dedupe" in KNOWN_PARAMS
	from wnn.control.flow_adapter import _refuse_unbuilt_keys
	with pytest.raises(ValueError):
		_refuse_unbuilt_keys({"controller_stage_select_dedupe": "on"})
	from wnn.control_bench.experiment.argv_rebuild import SELECT_FLAGS
	assert "--stage-select-dedupe" in SELECT_FLAGS
