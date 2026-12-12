#!/usr/bin/env python
"""IDS-90 ensemble deploy identity check: existing flow configs must resolve IDENTICALLY.

Read-only (DB opened mode=ro, no dashboard call, no dataset load). For each flow it digests what
the worker resolves at ingestion from the stored params + experiment rows, with whatever `wnn`
tree is first on PYTHONPATH:
  params      validate_flow_params: unknown keys + every logged line
  settings    IdsEvaluatorSettings.from_params (repr)
  cache_key   build_test_cache_key (the TEST-row cache pin)
  phases      FlowWorker._build_experiment_configs over the flow's experiment rows (repr)
  checks      check_graft_phase passes; the ensemble check (stderr only) must print None for
              every existing flow on the patched tree

Run it on the deployed tree and on the patched tree; the two JSON digests must be byte-identical:

  PYTHONPATH=/Users/lacg/wnn/src python scripts/ids90_ensemble_identity_check.py > /tmp/before.yaml
  PYTHONPATH=<patched tree>/src python scripts/ids90_ensemble_identity_check.py > /tmp/after.yaml
  cmp /tmp/before.yaml /tmp/after.yaml && echo IDENTICAL
"""

from __future__ import annotations

import json
import sqlite3
import sys
from wnn.io import research_yaml as ry
from wnn.io.canonical_key import canonical_sha256

DB = "file:/Users/lacg/wnn/db/wnn.db?mode=ro"
# GW / AB / host / E / G flows of the live unswr cohort + the running host (default set).
DEFAULT_FLOWS = (7591, 7592, 7593, 7654, 7655, 7669, 7670, 7671, 7672, 7673, 7674, 7675, 7677, 7679, 7681, 7683, 7684)


def flow_rows(db, flow_id: int) -> tuple[dict, list[dict]]:
	params = json.loads(db.execute("select config_json from flows where id=?", (flow_id,)).fetchone()[0])["params"]  # WNN-12 phase 2
	cols = ("name", "phase_type", "params_json", "population_size", "max_iterations", "sequence_order")
	rows = db.execute(f"select {','.join(cols)} from experiments where flow_id=? order by sequence_order", (flow_id,)).fetchall()
	exps = []
	for row in rows:
		e = dict(zip(cols, row))
		e["params"] = json.loads(e.pop("params_json") or "{}")  # WNN-12 phase 2
		exps.append(e)
	return params, exps


def ensemble_check(params: dict, phases: list) -> str:
	try:
		from wnn.ram.experiments.ensemble_settings import EnsembleSettings
	except ImportError:
		return "n/a (tree without the ensemble module)"
	return repr(EnsembleSettings.check_phase(params, phases))


def digest(flow_id: int, params: dict, exps: list[dict]) -> dict:
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	from wnn.ram.experiments.ids_param_resolution import check_graft_phase
	from wnn.ram.experiments.params import validate_flow_params
	from wnn.ram.experiments.test_cache_key import build_test_cache_key
	from wnn.ram.experiments.worker import FlowWorker
	lines = []
	unknown = validate_flow_params(dict(params), log=lines.append, flow_id=flow_id)
	phases = [e.get("phase_type", "") for e in exps]
	check_graft_phase(params, phases, 34)
	worker = FlowWorker.__new__(FlowWorker)
	worker._log = lambda m: None
	configs = worker._build_experiment_configs([dict(e) for e in exps], dict(params), 2)
	out = {"unknown": unknown, "lines": lines, "settings": repr(IdsEvaluatorSettings.from_params(params)),
		"cache_key": build_test_cache_key(params, bool(params.get("wnn_order_independent_train"))),
		"phases": [repr(c) for c in configs]}
	print(f"flow {flow_id}: ensemble check -> {ensemble_check(params, phases)}", file=sys.stderr)
	return {"flow": flow_id, "sha256": canonical_sha256(out), **out}  # WNN-14: was sha256(json.dumps(out, sort_keys=True))


def main(flow_ids: list[int]) -> None:
	db = sqlite3.connect(DB, uri=True)
	print(ry.dumps([digest(f, *flow_rows(db, f)) for f in flow_ids], sort_keys=True), end="")


if __name__ == "__main__":
	main([int(a) for a in sys.argv[1:]] or list(DEFAULT_FLOWS))
