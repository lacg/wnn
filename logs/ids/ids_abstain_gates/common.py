"""Shared loader / readout for the abstaining-neuron VAL gates (30/11/2026). VAL + TRAIN only; TEST never enters
the Rust cache (VAL is rebound to the report slot, H.val_as_report). Training and per-neuron reads are Rust
(IdsEvaluatorFactory -> IDSEvaluator -> IDSCacheWrapper); Python only combines exported per-neuron cells /
per-row cluster scores, as the earlier gates did."""
import os, sys, json, sqlite3, gc
os.environ.setdefault("RAYON_NUM_THREADS", "4")
sys.path.insert(0, "/Users/lacg/wnn/scripts")
import numpy as np
import ids57_abi_equivalence as H
from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome

OUT = "/Users/lacg/wnn/logs/ids/ids_abstain_gates"
GAP = "/Users/lacg/wnn/logs/ids/ids_e_gap"
T = 1104
E_FLOWS = (7591, 7592, 7593)
RAND_SEEDS = (1000, 1001, 1002, 1003, 1004)
db = sqlite3.connect(H.DB_URI, uri=True)
BASE = H.flow_params(db, 7591)
FACTORY = IdsEvaluatorFactory(log=lambda m: None)


class Data:
	def __init__(self):
		p = dict(BASE); H.apply_production_env(p); s = H.settings_for(p)
		self.dataset = FACTORY.load(s); self.val = H.val_as_report(self.dataset)
		self.yv = np.asarray(self.dataset.y_val_multi); self.yb = np.asarray(self.dataset.y_val_binary)
		self.FUZ = list(self.dataset.category_names).index("Fuzzers")
		self.P = int((self.yb == 1).sum()); self.N = int((self.yb == 0).sum())
		from datasets import load_dataset
		import verify_ids_baselines as V
		va = load_dataset(V.HF_REPOS["unsw"], "random_3way")["validation"].to_pandas()
		assert np.array_equal(self.yb, va["label"].values)
		self.S = (va["sttl"].values == 254) & (va["ct_state_ttl"].values == 1)
		self.twin = ~np.isnan(np.load(f"{GAP}/val_twin_share_top20.npy"))
		self.fuz = self.yv == self.FUZ
		self._ev = {}

	def evaluator(self, **over):
		"""The full-train VAL-slot evaluator for flow-7591 params with `over` applied (cached per settings)."""
		key = json.dumps(over, sort_keys=True)
		if key not in self._ev:
			p = dict(BASE, **over)
			for k, v in list(p.items()):
				if v is None: p.pop(k)
			H.apply_production_env(p); s = H.settings_for(p)
			opt, ev = FACTORY.flat(self.val, s)
			self._ev[key] = (ev, s)
		return self._ev[key][0]

	def drop(self, **over):
		self._ev.pop(json.dumps(over, sort_keys=True), None); gc.collect()


def e_genome(flow):
	gh = db.execute("select t.genome_hash from test_summaries t join experiments e on e.id=t.experiment_id where t.flow_id=? "
		"and e.phase_type='ga_neurons' and t.test_point='final' and t.genome_type='best_f1'", (flow,)).fetchone()[0]
	return H.stored_genome(db, gh)


def rand_genome(seed, n=250, w=80):
	c = np.random.default_rng(seed).integers(0, T, 2 * n * w)
	return ClusterGenome(bits_per_neuron=[w] * 2 * n, neurons_per_cluster=[n, n], connections=[int(x) for x in c])


def genome(npc, w, conns):
	return ClusterGenome(bits_per_neuron=[w] * sum(npc), neurons_per_cluster=list(npc), connections=[int(x) for x in np.asarray(conns).ravel()])


def weights_of(ex):
	"""Per-neuron weight matrix [rows, N] float32 from the export's own cell->weight table (Rust's)."""
	cells = ex.unpacked_cells(); w = np.asarray(ex.cell_weights, dtype=np.float32)
	return w[cells]


def check_scores(ex, W, tol=1e-5):
	"""The export's production cluster scores must equal the mean of its per-neuron weights (proves the combine)."""
	sc = np.asarray(ex.scores, dtype=np.float64)
	for c, sl in enumerate(ex.cluster_slices()):
		d = np.abs(W[:, sl].astype(np.float64).mean(1) - sc[:, c]).max()
		assert d < tol, f"cluster {c} mean-of-weights differs from Rust score by {d}"


def unit_cells(ev, g):
	"""(per logical neuron unit index, keys per unit) from Rust's export_trained (stored cells = distinct written addresses)."""
	ex = ev.export_trained_layer(g)
	keys = np.array([len(u.keys) for u in ex.units], dtype=np.int64)
	idx = np.asarray(ex.grouping._index_of_list, dtype=np.int64)
	return idx, keys, ex.footprint


def readout(D, m, mask=None):
	"""F1-optimal threshold on the rows in `mask` (margin_val_cal rule) + the strata."""
	yb = D.yb if mask is None else D.yb[mask]; mm = m if mask is None else m[mask]
	P = int((yb == 1).sum()); N = int((yb == 0).sum())
	o = np.argsort(-mm, kind="stable"); ms = mm[o]; ys = yb[o]
	tp = np.cumsum(ys == 1); fp = np.cumsum(ys == 0); last = np.r_[ms[1:] != ms[:-1], True]
	tp, fp, thr = tp[last], fp[last], ms[last]; fn = P - tp; tn = N - fp
	f1 = (2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fn + fp, 1)) / 2
	i = int(np.argmax(f1)); ok = fp / N <= 0.0025
	r = dict(f1=float(f1[i] * 100), fpr=float(fp[i] / N * 100), tau=float(thr[i]), r25=float(tp[ok].max() / P * 100) if ok.any() else 0.0)
	if mask is None:
		pred = m >= thr[i]; F = D.fuz
		r.update(rec=float(tp[i] / P * 100), fuz=float(pred[F].mean() * 100), fuz_S=float(pred[F & D.S].mean() * 100),
			fuz_notwin=float(pred[F & ~D.twin].mean() * 100))
	return r


def f1_at(D, m, tau, mask):
	yb = D.yb[mask]; pred = m[mask] >= tau
	tp = int((pred & (yb == 1)).sum()); fp = int((pred & (yb == 0)).sum()); P = int((yb == 1).sum()); N = int((yb == 0).sum())
	fn = P - tp; tn = N - fp
	return (2 * tp / max(2 * tp + fp + fn, 1) + 2 * tn / max(2 * tn + fn + fp, 1)) / 2 * 100


def split_half(D, base, cands, n_splits=20, seed=0):
	"""Honest selection-corrected delta: on a random half A pick the candidate (and tau) with the best F1, score it on
	half B at tau_A; the base also gets its tau from A. Returns (mean delta over splits, share positive, picks)."""
	rng = np.random.default_rng(seed); n = len(D.yb); deltas = []; picks = []
	for _ in range(n_splits):
		a = np.zeros(n, bool); a[rng.permutation(n)[: n // 2]] = True; b = ~a
		bt = readout(D, base, a)["tau"]; best = None
		for name, m in cands.items():
			r = readout(D, m, a)
			if best is None or r["f1"] > best[1]: best = (name, r["f1"], r["tau"])
		deltas.append(f1_at(D, cands[best[0]], best[2], b) - f1_at(D, base, bt, b)); picks.append(best[0])
	return float(np.mean(deltas)), float(np.mean(np.array(deltas) > 0)), picks


class Log:
	def __init__(self, name):
		self.f = open(f"{OUT}/{name}.jsonl", "a")

	def __call__(self, **kw):
		s = json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in kw.items()})
		print(s, flush=True); self.f.write(s + "\n"); self.f.flush()
