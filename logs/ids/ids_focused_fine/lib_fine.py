"""Fine width x count sweep library (VAL + TRAIN only; TEST never enters a Rust cache: VAL is rebound to the report slot).

Rust does every training and every cell read (IdsEvaluatorFactory -> IDSCacheWrapper.export_neuron_outputs /
export_trained_layer). Python only adds exported per-neuron cell weights, exactly as the production vote does
(score_c = mean over the cluster's neurons of their cell weights).

Probe (probe_indep.py / probe_key.py): a neuron's exported VAL column and its stored keys are a function of
(cluster, connections, occurrence rank) only -- 0 mismatched columns under subsetting and reordering of E 7591, and
a q-prefix of a focused group equals the same neurons trained alone. So each group is trained ONCE and any kept subset
is read by (cluster, connections, occurrence), never by position.

Draw rule (clean, as IDS-86 p2/p1d): each focused neuron = 2 TTL bits + W-2 distinct bits of the TRAIN-chosen pool.
NESTED: one draw per (d) of 100 neurons/cluster at W=128; a W-neuron is the first W bits of that row and the q-group is
the first q rows per cluster. Each (W, q) slice is a valid clean draw; nesting makes the W- and q-curves paired."""
import sys, json, gc
sys.path.insert(0, "/Users/lacg/wnn/logs/ids/ids_abstain_gates")
import numpy as np
from common import Data, e_genome, genome, weights_of, unit_cells, readout, E_FLOWS
FS = "/Users/lacg/wnn/logs/ids/ids_fuzzers_s"; FZ = "/Users/lacg/wnn/logs/ids/ids_fuzzers"; OS = "/Users/lacg/wnn/logs/ids/ids_outside_s"
ENC = json.load(open(f"{FZ}/cutE_encoder.json")); SB = ENC["ranges"]["sbytes"]
TTLB = np.array([b for c in ("sttl", "ct_state_ttl", "dttl") for b in range(*ENC["ranges"][c])])
def _bits(p): return sorted(set(b for s in json.load(open(p)).values() for c in s.values() for b in c))
POOL_S = np.array(sorted(set(_bits(f"{FS}/p1d_sepbits.json")) | set(TTLB.tolist())))
POOL_T = np.array(sorted(set(_bits(f"{OS}/p1b_T_sepbits.json")) | set(TTLB.tolist())))
WS = (80, 88, 96, 104, 112, 120, 128); QS = (16, 24, 32, 48, 64, 80, 100); QMAX = 100; WMAX = 128; DRAWS = range(5)
WT = (80, 104, 128); KT = 32


def draw_nested(rng, pool, n, wmax=WMAX, ttl=TTLB):
	C = np.empty((n, wmax), np.int64)
	for i in range(n):
		t = rng.choice(ttl, 2, replace=False); C[i] = np.r_[t, rng.permutation(np.setdiff1d(pool, t))[: wmax - 2]]
	return C


def s_draw(d): return draw_nested(np.random.default_rng(860000 + d), POOL_S, 2 * QMAX)
def t_draw(d): return draw_nested(np.random.default_rng(870000 + d), POOL_T, 2 * KT)


def keymap(C, npc):
	seen = {}; out = []
	for i, row in enumerate(C):
		c = 0 if i < npc[0] else 1; k = (c, tuple(row.tolist())); n = seen.get(k, 0); seen[k] = n + 1; out.append(k + (n,))
	return out


class EFull:
	"""One Rust training of an E genome; any kept subset read by (cluster, connections, occurrence)."""
	def __init__(self, ev, flow):
		g = e_genome(flow); self.C = np.asarray(g.connections).reshape(-1, 80); self.npc = list(g.neurons_per_cluster)
		self.off = [0, self.npc[0]]
		ex = ev.export_neuron_outputs(g, partition="val", packed=True); self.W = weights_of(ex); del ex
		_, keys, fp = unit_cells(ev, g); self.keys = keys; self.cells = int(fp.physical_cells); assert keys.sum() == self.cells
		self.col = {k: j for j, k in enumerate(keymap(self.C, self.npc))}

	def part(self, keep):
		"""keep = sorted E positions -> (per-cluster sums [rows,2], neurons per cluster [2], cells per cluster [2])."""
		keep = np.sort(np.asarray(keep)); n0 = int((keep < self.npc[0]).sum()); npc = [n0, len(keep) - n0]
		cols = np.array([self.col[k] for k in keymap(self.C[keep], npc)])
		s = np.column_stack([self.W[:, cols[:n0]].sum(1, dtype=np.float64), self.W[:, cols[n0:]].sum(1, dtype=np.float64)])
		return s, np.array(npc), np.array([self.keys[cols[:n0]].sum(), self.keys[cols[n0:]].sum()])

	def part_cells(self, keep):
		keep = np.sort(np.asarray(keep)); n0 = int((keep < self.npc[0]).sum())
		cols = np.array([self.col[k] for k in keymap(self.C[keep], [n0, len(keep) - n0])])
		return np.array([self.keys[cols[:n0]].sum(), self.keys[cols[n0:]].sum()])

	def cluster_cells(self):
		return np.array([self.keys[: self.npc[0]].sum(), self.keys[self.npc[0]:].sum()])

	def order(self, flow, d):
		rng = np.random.default_rng(7100000 + 100 * flow + d)
		return [self.off[c] + rng.permutation(self.npc[c]) for c in (0, 1)]


class Group:
	"""A focused group (n per cluster, width W) trained once in Rust; prefix sums for any q <= n."""
	def __init__(self, ev, C, n, W, qs):
		g = genome([n, n], W, C[:, :W]); ex = ev.export_neuron_outputs(g, partition="val", packed=True); Wt = weights_of(ex); del ex
		_, keys, fp = unit_cells(ev, g); assert keys.sum() == fp.physical_cells
		self.sum = {}; self.cells = {}
		for q in qs:
			self.sum[q] = np.column_stack([Wt[:, :q].sum(1, dtype=np.float64), Wt[:, n:n + q].sum(1, dtype=np.float64)])
			self.cells[q] = np.array([keys[:q].sum(), keys[n:n + q].sum()])
		del Wt; gc.collect()


def combine(parts):
	S = sum(p[0] for p in parts); n = sum(np.asarray(p[1]) for p in parts); sc = S / n; return sc[:, 1] - sc[:, 0]


def keep_equal_count(E, order, qdrop):
	return np.sort(np.r_[order[0][qdrop:], order[1][qdrop:]])


def keep_equal_cells(E, order, add_cells):
	"""Drop E neurons per cluster in the seeded random `order` until cells(E kept)_c + add_cells_c <= cells(E)_c
	(exact: kept cells read by (cluster, connections, occurrence)); at least 8 stay per cluster."""
	tot = E.cluster_cells(); full = [np.arange(E.npc[0]), E.npc[0] + np.arange(E.npc[1])]; keep = []
	for c in (0, 1):
		o = order[c]; budget = tot[c] - add_cells[c]; j = 0
		while j < len(o) - 8:
			rest = [full[0], full[1]]; rest[c] = np.sort(o[j:])
			if E.part_cells(np.r_[rest[0], rest[1]])[c] <= budget: break
			j += 1
		keep.append(np.sort(o[j:]))
	return np.sort(np.r_[keep[0], keep[1]])


def pool_hash(pool):
	import hashlib
	return hashlib.sha256(",".join(map(str, sorted(int(b) for b in pool))).encode()).hexdigest()[:16]


ALLB = np.arange(1104)
def ranchor_draw(d): return draw_nested(np.random.default_rng(880000 + d), ALLB, 2 * QMAX)
def rwide_draw(d):
	rng = np.random.default_rng(890000 + d); return np.stack([rng.permutation(1104)[:WMAX] for _ in range(2 * QMAX)])
