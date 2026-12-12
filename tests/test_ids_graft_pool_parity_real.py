"""IDS-86 rfgain80_v1 pool parity on the REAL unswr TRAIN (read-only).

The graft's SeparatingBitSelector, fitted on ALL of TRAIN through the production loader (flow
7591's params + the graft's retained strata columns), must reproduce the IDS-85/86 pools bit for
bit: S 205 separating bits, hash with the 14 TTL anchor bits 1180d782c0bca6f9; T 195 bits, hash
a6f74fe963453ab5 (docs/ids_focused_fine_sweep_and_strata.md A.1.5).

Needs the local HuggingFace cache of the unswr dataset and the read-only DB, so it is opt-in:
	WNN_GRAFT_REAL=1 PYTHONPATH=src python -m pytest tests/test_ids_graft_pool_parity_real.py -q
"""

import os
import sqlite3

import numpy as np
import pytest
from wnn.io import research_yaml as ry

if os.environ.get("WNN_GRAFT_REAL") != "1":
	pytest.skip("real-data parity is opt-in (WNN_GRAFT_REAL=1)", allow_module_level=True)

DB_URI = os.environ.get("WNN_DB_RO", "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro")
SOURCE_FLOW = 7591
KNEE = {
	"ids_graft_strata_map": "strata_v1", "ids_graft_strata": ["S", "T"],
	"ids_graft_widths": [[112], [80]], "ids_graft_qs": [[0, 32], [0, 32]],
	"ids_graft_fpr_margin": 0.00033,
}
EXPECTED = {"S": (205, "c9e43b01e197ed34", "1180d782c0bca6f9"), "T": (195, "95ed98ce91593911", "a6f74fe963453ab5")}


def source_params() -> dict:
	row = sqlite3.connect(DB_URI, uri=True).execute("select config_json from flows where id=?", (SOURCE_FLOW,)).fetchone()
	return ry.loads(row[0])["params"]


@pytest.fixture(scope="module")
def loaded():
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	from wnn.ids.graft_strata_map import GraftStrataMap
	from wnn.ids.separating_bit_selector import SeparatingBitSelector
	s = IdsEvaluatorSettings.from_params({**source_params(), **KNEE})
	dataset = IdsEvaluatorFactory(log=print).load(s)
	strata = GraftStrataMap.load("strata_v1", s.dataset_name, ("S", "T"))
	return dataset, strata, SeparatingBitSelector(strata, dataset)


def test_full_train_pools_reproduce_the_ids86_hashes(loaded):
	dataset, strata, sel = loaded
	anchors = set(strata.anchor_bits(dataset.encoder))
	assert len(anchors) == 14, "TTL anchors = sttl + ct_state_ttl + dttl thermometer bits"
	pools = sel.pools(np.arange(len(dataset.y_train_binary)))
	for name, pool in zip(strata.names, pools):
		n, sep_hash, ttl_hash = EXPECTED[name]
		got = (len(pool), sel.pool_hash(pool), sel.pool_hash(set(pool) | anchors))
		print(f"[pool-parity] {name}: {got[0]} bits, sep {got[1]}, +TTL {len(set(pool) | anchors)} bits {got[2]}")
		assert got == (n, sep_hash, ttl_hash), f"{name}: {got} != {EXPECTED[name]}"


def test_off_retains_nothing(loaded):
	"""The flag-off settings ask the loader for no column (and the dataset field stays None)."""
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	assert IdsEvaluatorSettings.from_params(source_params()).retain_train_columns == ()
	dataset, _, _ = loaded
	assert sorted(dataset.train_columns) == ["ct_state_ttl", "sttl"]
