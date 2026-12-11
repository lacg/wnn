"""IDS-97 lever probe (READ-ONLY, offline, no flow, no DB write): rescore ONE host genome under
write-side / read-side overrides and genome surgery, on TRAIN-CV and VAL only (TEST is never
read here — a probe ranks levers, the flows report them).

Per arm: the 5-fold CV of the genome (Rust evaluate_per_fold_mean: train on 4 folds of the 80 %
train, score the 5th) -> mean +- SE of F1 / FPR at the search decode, and the VAL partition:
ROC-AUC of the margin (threshold-free) + the val_cal cell (tau fitted on VAL, in-sample, so
optimistic by the same amount for every arm). Everything computed in Rust except AUC (counting).

	RAYON_NUM_THREADS=4 nice -n 15 python scripts/ids97_lever_probe.py 7741 [arm ...]
"""

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ids57_abi_equivalence import apply_production_env  # noqa: E402
from ids97_gap_dump import genome_from_checkpoint, host, log  # noqa: E402

# name -> (param overrides, genome surgery)
ARMS = {
	"host": ({}, None),
	"vs05": ({"ids_vote_share": 0.05}, None),
	"vs10": ({"ids_vote_share": 0.10}, None),
	"vs20": ({"ids_vote_share": 0.20}, None),
	"vs50": ({"ids_vote_share": 0.5}, None),
	"lattice": ({"ids_write_rule": "lattice", "ids_vote_share": None}, None),
	"rate50": ({"neuron_sample_rate": 0.5}, None),
	"rate100": ({"neuron_sample_rate": 1.0}, None),
	"balance": ({"balance_classes": True}, None),
	"b64": ({}, ("bits", 64)),
	"b48": ({}, ("bits", 48)),
	"b32": ({}, ("bits", 32)),
	"b24": ({}, ("bits", 24)),
	"n50pc": ({}, ("neurons", 0.5)),
	"n25pc": ({}, ("neurons", 0.25)),
	"n10pc": ({}, ("neurons", 0.10)),
	"n05pc": ({}, ("neurons", 0.05)),
	"n02pc": ({}, ("neurons", 0.02)),
	"n10b48": ({}, ("neurons_bits", (0.10, 48))),
	"vs15": ({"ids_vote_share": 0.15}, None),
	"vs30": ({"ids_vote_share": 0.30}, None),
	"vs10bal": ({"ids_vote_share": 0.10, "balance_classes": True}, None),
	"vs20bal": ({"ids_vote_share": 0.20, "balance_classes": True}, None),
	"vs05bal": ({"ids_vote_share": 0.05, "balance_classes": True}, None),
	"vs10r50": ({"ids_vote_share": 0.10, "neuron_sample_rate": 0.5}, None),
	"vs20r50": ({"ids_vote_share": 0.20, "neuron_sample_rate": 0.5}, None),
	"vs10r100": ({"ids_vote_share": 0.10, "neuron_sample_rate": 1.0}, None),
	"b96r": ({}, ("extend", 96)),
	"b112r": ({}, ("extend", 112)),
	"vs10b96r": ({"ids_vote_share": 0.10}, ("extend", 96)),
	"n05b48": ({}, ("neurons_bits", (0.05, 48))),
}


@dataclass(frozen=True)
class SameGenomeFolds:
	"""One genome on every fold (the GraftFoldGenomes shape evaluate_per_fold_mean reads)."""
	folds: tuple
	genomes: tuple


def truncate_bits(g, b: int):
	"""Keep each neuron's first b connections (its address = those b bits)."""
	from wnn.ram.genome import ClusterGenome
	conns, out, pos = list(g.connections), [], 0
	for nb in g.bits_per_neuron:
		out += conns[pos:pos + min(b, nb)]
		pos += nb
	return ClusterGenome([min(b, nb) for nb in g.bits_per_neuron], list(g.neurons_per_cluster), out, g.threshold)


def extend_bits(g, b: int, seed: int = 97):
	"""Append seeded random distinct input bits to each neuron up to b (its first bits intact)."""
	from wnn.ram.genome import ClusterGenome
	rng = np.random.default_rng(seed)
	total = int(max(g.connections)) + 1
	conns, out, pos = list(g.connections), [], 0
	for nb in g.bits_per_neuron:
		own = conns[pos:pos + nb]
		pool = np.setdiff1d(np.arange(total), own)
		out += own + [int(x) for x in rng.choice(pool, size=b - nb, replace=False)]
		pos += nb
	return ClusterGenome([b] * len(g.bits_per_neuron), list(g.neurons_per_cluster), out, g.threshold)


def subsample_neurons(g, frac: float, seed: int = 97):
	"""Keep a seeded random frac of each cluster's neurons (connections intact)."""
	from wnn.ram.genome import ClusterGenome
	rng = np.random.default_rng(seed)
	starts = np.concatenate([[0], np.cumsum(g.bits_per_neuron)])
	bits, conns, npc, first = [], [], [], 0
	for n in g.neurons_per_cluster:
		keep = np.sort(rng.choice(n, size=max(1, int(round(frac * n))), replace=False)) + first
		for j in keep:
			bits.append(g.bits_per_neuron[j])
			conns += list(g.connections[starts[j]:starts[j + 1]])
		npc.append(len(keep))
		first += n
	return ClusterGenome(bits, npc, conns, g.threshold)


def surgery(g, spec):
	if spec is None:
		return g
	kind, v = spec
	if kind == "extend":
		return extend_bits(g, v)
	if kind == "neurons_bits":
		return truncate_bits(subsample_neurons(g, v[0]), v[1])
	return truncate_bits(g, v) if kind == "bits" else subsample_neurons(g, v)


def probe(fac, ds, params: dict, g, overrides: dict, spec) -> dict:
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	p = {k: v for k, v in {**params, **overrides}.items() if v is not None}
	apply_production_env(p)
	opt, ev = fac.flat(ds, IdsEvaluatorSettings.from_params(p))
	g2 = surgery(g, spec)
	folds = tuple(range(opt.k_folds))
	mean, per = opt.evaluate_per_fold_mean([SameGenomeFolds(folds, tuple(g2 for _ in folds))])[0]
	f1 = np.array([m.f1 for m in per]) * 100
	fpr = np.array([m.fpr for m in per]) * 100
	test, train, val, y_test, y_train, y_val = ev.score_multiclass_sets(g2)
	dec = ev.decode_multiclass_scores(test, train, val, y_test, y_train, y_val)
	vc = dec["val_partition"]["margin_val_cal"]
	val = np.asarray(val)
	auc = roc_auc_score(np.asarray(y_val), val[:, 1] - val[:, 0])
	se = lambda a: a.std(ddof=1) / np.sqrt(len(a))
	cells = ev.evaluate_multiclass_at_thresholds(g2)["footprint"].logical_cells   # TEST modes discarded unread
	del opt, ev
	return {"neurons": int(sum(g2.neurons_per_cluster)), "bits": int(max(g2.bits_per_neuron)), "cells": int(cells),
		"cv_f1": float(f1.mean()), "cv_f1_se": float(se(f1)), "cv_fpr": float(fpr.mean()), "cv_fpr_se": float(se(fpr)),
		"val_auc": float(auc), "val_f1": 100 * vc["macro_f1"], "val_fpr": 100 * vc["benign_fpr"]}


def main():
	flow_id = int(sys.argv[1])
	arms = sys.argv[2:] or list(ARMS)
	name, params, seq, ghash, _stored = host(flow_id)
	apply_production_env(params)
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	fac = IdsEvaluatorFactory(lambda m: None)
	ds = fac.load(IdsEvaluatorSettings.from_params(params))
	g = genome_from_checkpoint(name, seq, ghash)
	print(f"flow {flow_id} genome {ghash} npc {list(g.neurons_per_cluster)}")
	print("arm      | neurons | bits | cells | CV F1 % (mean+-SE) | CV FPR % (mean+-SE) | VAL AUC | VAL val_cal F1 / FPR (in-sample)")
	for arm in arms:
		t0 = time.time()
		r = probe(fac, ds, params, g, *ARMS[arm])
		print(f"{arm:<8} | {r['neurons']:>7} | {r['bits']:>4} | {r['cells']:>9} | {r['cv_f1']:.3f} +- {r['cv_f1_se']:.3f} | "
			f"{r['cv_fpr']:.3f} +- {r['cv_fpr_se']:.3f} | {r['val_auc']:.5f} | {r['val_f1']:.3f} / {r['val_fpr']:.3f}"
			f"   ({time.time() - t0:.0f}s)", flush=True)
		with open(f"/tmp/ids97/probe_{flow_id}.jsonl", "a") as f:
			f.write(json.dumps({"arm": arm, **r}) + "\n")


if __name__ == "__main__":
	main()
