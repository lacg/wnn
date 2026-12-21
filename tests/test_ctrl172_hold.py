"""CTRL-172: a HELD spec cell (`hold: <reason>`, e.g. XB1 pending prereg amendment A1) flies nothing and is left out of
the unseal completeness check; every other cell keeps its roster."""
from wnn.control_bench.crossflow import score as S


def _spec(out):
	return {"out": str(out), "controllers": ["a", "mellinger"], "tasks": {"hold10": {}},
		"cells": {"X1": {"cell": "all", "plant": "crazyflow", "units": 0},
			"XB1": {"cell": "all", "plant": "crazyflow_rate", "controllers": ["a"], "hold": "amendment A1"},
			"XM0": {"cell": "nom", "plant": "crazyflow_mellinger", "controllers": ["mellinger"], "units": 0}}}


def test_held_cell_flies_nothing(tmp_path):
	spec = _spec(tmp_path)
	assert not S.flies(spec, "XB1", "a")
	assert S.flies(spec, "X1", "a") and not S.flies(spec, "X1", "mellinger")
	assert S.flies(spec, "XM0", "mellinger") and not S.flies(spec, "XM0", "a")


def test_lifting_the_hold_restores_the_roster(tmp_path):
	spec = _spec(tmp_path)
	del spec["cells"]["XB1"]["hold"]
	assert S.flies(spec, "XB1", "a") and not S.flies(spec, "XB1", "mellinger")


def test_unseal_skips_the_held_cell(tmp_path, capsys):
	spec = _spec(tmp_path)
	S.unseal(spec)   # X1 / XM0 have 0 units -> complete; XB1 held -> not required
	assert "held cells excluded" in capsys.readouterr().out
