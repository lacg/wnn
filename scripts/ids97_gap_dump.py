"""IDS-97 diagnostic dump (READ-ONLY, offline, no flow, no DB write).

One host flow's reported genome (GA best_f1, final) is retrained EXACTLY as the worker does
(IdsEvaluatorFactory, Rust score_multiclass_sets), gated against its stored TEST
margin_val_cal cell, and dumped with:
	- per-row K-vector scores on TEST / VAL / TRAIN (Rust),
	- per-neuron effective cells on TEST (Rust export_neuron_outputs, packed),
	- per-unit trained key counts + cell-value histogram (Rust export_trained),
	- the multiclass attack-family label of every TEST / VAL row,
	- RF (100 trees, the IDS-95 comparator) on the SAME encoded bits: TEST / VAL probabilities
	  + per-bit importances, and the encoder's feature -> bit ranges.
No RAM lookup is done in Python.

	RAYON_NUM_THREADS=4 nice -n 15 python scripts/ids97_gap_dump.py 7741 /tmp/ids97/7741.npz
"""

import gzip
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
from wnn.io import research_yaml as ry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ids57_abi_equivalence import apply_production_env  # noqa: E402

DB = "file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
CHECKPOINTS = Path("/Users/lacg/wnn/checkpoints")


def log(m):
	print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def host(flow_id: int):
	db = sqlite3.connect(DB, uri=True)
	name, cfg = db.execute("select name, config_json from flows where id=?", (flow_id,)).fetchone()
	exp_id, seq = db.execute("select id, sequence_order from experiments where flow_id=? and phase_type='ga_neurons'",
		(flow_id,)).fetchone()
	ghash, tm = db.execute("select genome_hash, threshold_metadata from test_summaries where experiment_id=? and "
		"test_point='final' and genome_type='best_f1'", (exp_id,)).fetchone()
	return name, json.loads(cfg)["params"], seq, ghash, json.loads(tm)  # WNN-12 phase 2


def genome_from_checkpoint(name: str, seq: int, wanted: str):
	from wnn.ram.experiments.flow import read_experiment_checkpoint
	from wnn.ram.experiments.flow_dir_name import flow_dir_name
	from wnn.ram.genome_hash import genome_hash
	path = ry.glob(CHECKPOINTS / flow_dir_name(name) / f"exp_{int(seq):02d}", "*.yaml.gz")[0]
	r = read_experiment_checkpoint(path, "ids97")
	for g in [r.best_genome, *(r.final_population or [])]:
		if genome_hash(g) == wanted:
			return g
	raise SystemExit(f"genome {wanted} not in {path}")


def main():
	flow_id, out = int(sys.argv[1]), Path(sys.argv[2])
	skip_rf = "--no-rf" in sys.argv
	out.parent.mkdir(parents=True, exist_ok=True)
	name, params, seq, ghash, stored = host(flow_id)
	apply_production_env(params)
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	s = IdsEvaluatorSettings.from_params(params)
	fac = IdsEvaluatorFactory(log)
	ds = fac.load(s)
	_opt, ev = fac.flat(ds, s)
	g = genome_from_checkpoint(name, seq, ghash)
	log(f"flow {flow_id} genome {ghash}: neurons/cluster {list(g.neurons_per_cluster)}")

	test, train, val, y_test, y_train, y_val = ev.score_multiclass_sets(g)
	dec = ev.decode_multiclass_scores(test, train, val, y_test, y_train, y_val)["modes"]
	for mode in ("margin_val_cal", "margin_fixed0"):
		got, want = dec[mode], stored[mode]
		bad = [k for k in ("macro_f1", "benign_fpr", "acc", "tau") if got.get(k) != want.get(k)]
		if bad:
			raise SystemExit(f"GATE FAIL {mode}: {[(k, got.get(k), want.get(k)) for k in bad]}")
	log(f"[gate] TEST margin_val_cal + margin_fixed0 reproduced exactly (F1 {dec['margin_val_cal']['macro_f1']})")
	y_test = np.asarray(y_test)
	if not np.array_equal(y_test, np.asarray(ds.y_test_binary)):
		raise SystemExit("evaluator TEST labels != dataset y_test_binary order")

	no = ev.export_neuron_outputs(g, partition="test", packed=True)
	cells_test = no.unpacked_cells()
	log(f"neuron outputs: {cells_test.shape} weights {no.cell_weights} npc {no.neurons_per_cluster}")
	unit_keys, unit_cluster, unit_hist = [], [], []
	try:
		tl = ev.export_trained_layer(g)
		for u in tl.units:
			unit_keys.append(len(u.keys))
			unit_cluster.append(u.cluster)
			unit_hist.append(np.bincount(u.cells, minlength=4)[:4])
		log(f"trained layer: {len(tl.units)} units, miss_cell {tl.miss_cell}, footprint {tl.footprint}")
	except Exception as e:  # noqa: BLE001 — report-only
		log(f"export_trained_layer unavailable: {e!r}")

	ranges = ds.encoder.feature_bit_ranges()
	feat_names = sorted(ranges, key=lambda f: ranges[f][0])
	bit_feature = np.zeros(ds.X_train.total_bits, dtype=np.int32)
	for i, f in enumerate(feat_names):
		a, b = ranges[f]
		bit_feature[a:b] = i
	res = dict(flow=flow_id, genome_hash=ghash, scores_test=np.asarray(test), scores_val=np.asarray(val),
		scores_train=np.asarray(train), y_test=y_test, y_val=np.asarray(y_val), y_train=np.asarray(y_train),
		ymc_test=np.asarray(ds.y_test_multi), ymc_val=np.asarray(ds.y_val_multi), ymc_train=np.asarray(ds.y_train_multi),
		category_names=np.asarray(list(ds.category_names)), cells_test=cells_test.astype(np.uint8),
		npc=np.asarray(no.neurons_per_cluster), cell_weights=np.asarray(no.cell_weights),
		bits=np.asarray(g.bits_per_neuron), connections=np.asarray(g.connections, dtype=np.int64),
		bit_feature=bit_feature, feat_names=np.asarray(feat_names),
		unit_keys=np.asarray(unit_keys), unit_cluster=np.asarray(unit_cluster), unit_hist=np.asarray(unit_hist),
		tau_val_cal=dec["margin_val_cal"]["tau"])
	if not skip_rf:
		from sklearn.ensemble import RandomForestClassifier
		Xtr = ds.X_train.to_numpy_bool()
		rf = RandomForestClassifier(n_estimators=100, max_depth=None, n_jobs=6, random_state=int(params["seed"]))
		t0 = time.time()
		rf.fit(Xtr, np.asarray(ds.y_train_binary))
		log(f"RF fit {time.time() - t0:.0f}s")
		del Xtr
		res["rf_test"] = rf.predict_proba(ds.X_test.to_numpy_bool())[:, 1]
		res["rf_val"] = rf.predict_proba(ds.X_val.to_numpy_bool())[:, 1]
		res["rf_importance"] = rf.feature_importances_
	np.savez_compressed(out, **res)
	log(f"wrote {out}")


if __name__ == "__main__":
	main()
