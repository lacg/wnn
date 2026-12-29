"""IDS-104 development analysis: shared loaders (UNSW random_3way, TRAIN and VAL only).

TEST never enters a model or a Rust cache here: the report slot of every evaluator holds held-out TRAIN rows or VAL.
CPU only (WNN_NO_METAL), 4 threads. Nothing is written to the database; outputs go to IDS104_OUT.
"""
import os
import sys
from pathlib import Path

os.environ["WNN_NO_METAL"] = "1"
os.environ.setdefault("RAYON_NUM_THREADS", "4")
HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent)]

import sqlite3

import numpy as np

import ids57_abi_equivalence as H

OUT = Path(os.environ.get("IDS104_OUT", "/Users/lacg/wnn/logs/ids/ids201"))   # the real folder: filed as IDS-201 until 28/12/2026
OUT.mkdir(parents=True, exist_ok=True)
SPLIT = "random_3way"
E_FLOW = 7593                                   # the adopted E recipe (legacy list)
GW_PAIRS = ((7591, 7669), (7592, 7670), (7593, 7671))   # (E flow, GW flow)
NEURONS, WIDTH = 250, 80


def params(flow: int, ranking: str) -> dict:
	"""A flow's stored params with the feature list switched."""
	p = H.flow_params(sqlite3.connect(H.DB_URI, uri=True), flow)
	if p["ids_split"] != SPLIT:
		raise SystemExit(f"flow {flow}: split {p['ids_split']}, only {SPLIT} is allowed here")
	return {**p, "ids_feature_ranking": ranking}


def factory():
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	return IdsEvaluatorFactory(log=lambda m: None)


def settings(ranking: str):
	p = params(7671, ranking)
	H.apply_production_env(p)
	return H.settings_for(p)


def load(ranking: str):
	"""(factory, settings, dataset) of one feature list; the TRAIN rule columns are retained."""
	fac, s = factory(), settings(ranking)
	return fac, s, fac.load(s)


def regions(dataset) -> dict:
	st, cs = np.asarray(dataset.train_columns["sttl"]), np.asarray(dataset.train_columns["ct_state_ttl"])
	S, T, U = (st == 254) & (cs == 1), (st == 254) & (cs == 2), (st == 62) & (cs == 1)
	return {"S": S, "T": T, "U": U, "rest": ~(S | T | U)}


def random_genome(seed: int, total_bits: int):
	"""A 2 x 250 x 80-bit network with random distinct connections (a stand-in host, no search)."""
	from wnn.ram.genome import ClusterGenome
	rng = np.random.default_rng([201, seed])   # 201 is part of the seed of the stored results: never change it
	conns = [int(b) for _ in range(2 * NEURONS) for b in rng.choice(total_bits, WIDTH, replace=False)]
	return ClusterGenome(bits_per_neuron=[WIDTH] * (2 * NEURONS), neurons_per_cluster=[NEURONS] * 2, connections=conns)
