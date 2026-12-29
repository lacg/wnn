"""CTRL-167 (23/12/2026): the size column counts the cells a deployed memory must hold, in both memory modes."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import count_true_keys as ctk  # noqa: E402
import export_controller_c as exp  # noqa: E402

CELLS = SimpleNamespace(output_universe=[(0, 1), (0, 2), (0, 5), (1, 0), (1, 7)], output_values=[0, 1, 3, 2, 3])


def _onset(quad: bool) -> dict:
	onsets, kept, dropped = exp._onsets_by_neuron(CELLS, quad)
	keys, off = exp._concat_onsets(onsets, 2)
	return dict(keys=keys, off=off, n_true=kept, n_false=dropped, neurons=2, bits=3, conn=[0] * 6, widths=[3, 3],
		quad=quad, n_value_true=exp._count_true(CELLS, quad))


def test_quad_stores_every_cell_but_the_unwritten_value():
	m = _onset(True)
	assert (m["keys"], m["off"], m["n_false"]) == ([1, 2, 5, 7], [0, 3, 4], 1)
	e = ctk.entry_from_onset(m, str(ROOT / "x"))
	assert (e["stored_cells"], e["true_keys"], e["populated"], e["memory"]) == (4, 2, 5, "QUAD")
	assert e["bytes_uint32"] == 4 * 4 + 6 + 1   # keys + connectivity + four 2-bit values


def test_binary_stores_true_only():
	e = ctk.entry_from_onset(_onset(False), str(ROOT / "x"))
	assert (e["stored_cells"], e["true_keys"], e["bytes_uint32"], e["memory"]) == (1, 1, 4 + 6, "BINARY")


def test_table_reads_stored_cells_and_old_binary_entries(tmp_path, monkeypatch):
	from wnn.control_bench.tables import run_index
	from wnn.io import research_yaml as ry
	ry.dump({"new": {"true_keys": 2, "stored_cells": 4}, "old": {"true_keys": 9}}, tmp_path / "k.yaml")
	monkeypatch.setattr(run_index.BenchPaths, "keys_cache", property(lambda self: tmp_path / "k.yaml"))
	assert run_index.load_cells(["new", "old"]) == {"new": 4, "old": 9}


def test_paper_arms_share_the_hold_table_labels():
	from wnn.control_bench.tables.constants import TRACK_ARM_LABEL, TRACK_ARM_ORDER
	tick = (ROOT / "scripts" / "ctrl_tick_table.sh").read_text()
	paper = [lab for arm, lab in TRACK_ARM_LABEL if arm.startswith("ps167_")]
	assert len(paper) == 4 and all(f"--arm '{lab}=" in tick and lab in TRACK_ARM_ORDER for lab in paper)


def test_dwc_size_is_its_whole_circuit(tmp_path, monkeypatch):
	import numpy as np
	from wnn.control_bench.registry import mlp_ids
	from wnn.control_bench.tables.mlp_size import mlp_size_cells
	np.savez(tmp_path / "h.npz", wiring0=np.zeros(1), meta="{cost: {luts: 99, table_bytes: 1024, wiring_bytes: 2048}}")
	monkeypatch.setattr(mlp_ids, "payload_path", lambda k: tmp_path / "h.npz")
	assert mlp_size_cells(["mlpdwcpb1_s1"], {}) == ["–", "3", "–", "?"]   # ? = its training time is not known
