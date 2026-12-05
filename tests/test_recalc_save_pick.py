"""CTRL-121 --recalc-headline --save-winner: a re-pick is saved like a live headline.

  no --save-winner : nothing is written (the historical report-only recalc).
  --save-winner P  : _save_winner(P, spec of the pick, best_genome = the pick, population = the pick's stage top-K
                     with the pick at [0], headline_key = the pick's key).
  no headline      : refused loudly (never a silent missing winner).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "wnn"))

from wnn.control import phased_ga as P


def _headline():
	g = object()
	return SimpleNamespace(label="NEURONS", key="NEURONS#1", spec="SPEC", genome=g, population=[g, object()])


def _capture(monkeypatch):
	calls = []
	monkeypatch.setattr(P, "_save_winner", lambda *a, **k: calls.append((a, k)))
	return calls


def test_no_save_winner_writes_nothing(monkeypatch):
	calls = _capture(monkeypatch)
	P._recalc_save_pick(SimpleNamespace(save_winner=None), _headline())
	assert calls == []


def test_save_winner_writes_the_pick(monkeypatch):
	calls = _capture(monkeypatch)
	h = _headline()
	args = SimpleNamespace(save_winner="/tmp/x_winner.yaml.gz")
	P._recalc_save_pick(args, h)
	(a, k), = calls
	assert a[0] == "/tmp/x_winner.yaml.gz" and a[1] is args and a[2] == "SPEC"
	assert a[3] is h.genome and a[4][0] is h.genome and a[4] is h.population
	assert k == {"headline_key": "NEURONS#1"}


def test_no_headline_is_refused(monkeypatch):
	_capture(monkeypatch)
	with pytest.raises(SystemExit):
		P._recalc_save_pick(SimpleNamespace(save_winner="/tmp/x"), None)
