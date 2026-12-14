"""Shared fixtures for the IDS-86 focused-graft tests: a tiny 3-way IDS dataset with two
TTL-like strata, a fixture strata map over it, the evaluators and a graft settings object."""

import numpy as np
import pandas as pd

from wnn.ids.dataset import IDSDataset
from wnn.ids.encoded_array import InMemoryEncoded
from wnn.representations.thermometer import ThermometerEncoder

CATEGORIES = ["Normal", "Fuzzers", "Other"]
FEATURES = ["f1", "f2", "f3", "ttl1", "ttl2", "dttl"]


def frame(n: int, rng) -> tuple[pd.DataFrame, np.ndarray]:
	"""Rows + multiclass labels: S = ttl1 254 & ttl2 1, T = ttl1 254 & ttl2 2; inside a
	stratum Fuzzers depend on f2 (S) / f3 (T), elsewhere attacks depend on f1."""
	df = pd.DataFrame({"f1": rng.normal(size=n), "f2": rng.normal(size=n), "f3": rng.normal(size=n),
		"ttl1": rng.choice([0, 254], size=n), "ttl2": rng.choice([0, 1, 2], size=n), "dttl": rng.integers(0, 6, size=n)})
	s = (df.ttl1 == 254) & (df.ttl2 == 1)
	t = (df.ttl1 == 254) & (df.ttl2 == 2)
	fuzz = (s & (df.f2 + 0.3 * rng.normal(size=n) > 0.2)) | (t & (df.f3 + 0.3 * rng.normal(size=n) > 0.1))
	other = ~(s | t) & (df.f1 + 0.3 * rng.normal(size=n) > 0.4)
	return df, np.where(fuzz, 1, np.where(other, 2, 0)).astype(np.int64)


def dataset(n_train: int = 1500, n_test: int = 300, n_val: int = 300, seed: int = 86, with_columns: bool = True) -> IDSDataset:
	"""with_columns=False builds the dataset a flag-off load returns (no retained columns; the
	pre-graft IDSDataset has no such field, which the flag-off harness relies on)."""
	rng = np.random.default_rng(seed)
	(dtr, ytr), (dte, yte), (dva, yva) = frame(n_train, rng), frame(n_test, rng), frame(n_val, rng)
	enc = ThermometerEncoder(n_bits=8)
	enc.fit(dtr[FEATURES])
	enc_x = lambda d: InMemoryEncoded(enc.transform(d[FEATURES])[0], total_bits=enc.total_bits)
	cols = {"train_columns": {"ttl1": dtr.ttl1.to_numpy().copy(), "ttl2": dtr.ttl2.to_numpy().copy()}} if with_columns else {}
	return IDSDataset(
		X_train=enc_x(dtr), y_train_binary=(ytr > 0).astype(np.int64), y_train_multi=ytr,
		X_test=enc_x(dte), y_test_binary=(yte > 0).astype(np.int64), y_test_multi=yte,
		encoder=enc, category_names=list(CATEGORIES), feature_names=list(FEATURES),
		X_val=enc_x(dva), y_val_binary=(yva > 0).astype(np.int64), y_val_multi=yva, **cols,
	)


def strata_map():
	from pathlib import Path
	from wnn.ids.graft_strata_map import GraftStrataMap, GraftStratum
	s = GraftStratum("S", (("ttl1", (254,)), ("ttl2", (1,))), "Fuzzers", "benign", (("f1", "f2"),))
	t = GraftStratum("T", (("ttl1", (254,)), ("ttl2", (2,))), "Fuzzers", "benign", (("f2", "f3"),))
	return GraftStrataMap("fixture_v1", "fixture", ("ttl1", "ttl2", "dttl"), (s, t), Path("fixture.yaml"))


def settings(search: str = "grid", select: str = "one_se", pool: str = "focused", widths=((10, 12), (8,)),
		qs=((0, 2, 4), (0, 2)), fpr_margin: float = 0.05, coarse_widths=(), refine=(), fine_step: int = 2,
		fine_radius: int = 1, seed: int = 20421, source_flow=None):
	from wnn.ram.experiments.graft_settings import GraftSettings
	return GraftSettings(strata_map="fixture_v1", strata=("S", "T"), bit_rule="rfgain80_v1", widths=widths, qs=qs,
		search=search, coarse_widths=coarse_widths, refine=refine, fine_step=fine_step, fine_radius=fine_radius,
		select=select, anchor_bits=2, fpr_margin=fpr_margin, replace_rule="random_lastcopy_v1", pool=pool, seed=seed,
		source_flow=source_flow)


def graft_for(ds, s):
	from wnn.ram.strategies.connectivity.focused_graft import FocusedGraft, GraftPool, GraftReplaceRule
	m = strata_map()
	return FocusedGraft(m.names, m.anchor_bits(ds.encoder), ds.X_train.total_bits, s.anchor_bits, GraftPool(s.pool),
		GraftReplaceRule(s.replace_rule), s.seed)


def evaluators(ds, s=None):
	"""(optimizer, test) exactly as the factory pairs them: 2-cluster binary BINARY + vote, 5-fold."""
	from wnn.ids.separating_bit_selector import SeparatingBitSelector
	from wnn.ram.architecture.ids_evaluator import IDSEvaluator
	common = dict(classification="binary", memory_mode=3, write_rule="vote", seed=7, neuron_sample_rate=0.5)
	opt = IDSEvaluator(ds, num_parts=5, k_folds=5, **common)
	test = IDSEvaluator(ds, num_parts=1, k_folds=1, reuse_cache=opt._cache, **common)
	if s is not None:
		opt.set_focused_graft(graft_for(ds, s), SeparatingBitSelector(strata_map(), ds), s)
	return opt, test


def genome(total_bits: int, neurons: int = 12, bits: int = 8, seed: int = 3):
	"""2 clusters, every 4th neuron a duplicate of the previous one."""
	from wnn.ram.genome import ClusterGenome
	rng = np.random.default_rng(seed)
	conns = []
	for _c in range(2):
		prev = None
		for k in range(neurons):
			row = prev if (k % 4 == 3 and prev is not None) else [int(x) for x in rng.choice(total_bits, bits, replace=False)]
			conns.extend(row)
			prev = row
	return ClusterGenome(bits_per_neuron=[bits] * (2 * neurons), neurons_per_cluster=[neurons, neurons], connections=conns)
