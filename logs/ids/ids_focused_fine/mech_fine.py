"""Mechanism numbers per (W, q) for the nested focused draws (+ controls at W 120/128). Connection stats from the
drawn connections (all 5 draws, q-prefix per cluster); 'share of S addresses also written by non-S TRAIN rows' is a
data count over the production-encoded TRAIN bits (ids_outside_s/addr.py; IDS-85 checked it vs Rust BINARY cells, 0
mismatches), per W on draw 0's first 32 neurons per cluster (q-invariant by construction: per-neuron property)."""
import sys, json, gc, itertools
sys.path.insert(0, "/Users/lacg/wnn/logs/ids/ids_focused_fine"); sys.path.insert(0, "/Users/lacg/wnn/logs/ids/ids_outside_s")
import numpy as np
from lib_fine import *
from addr import keys_of
OUT = "/Users/lacg/wnn/logs/ids/ids_focused_fine"
log = open(f"{OUT}/mech.jsonl", "w")
def L(**kw):
	s = json.dumps(kw, default=float); print(s, flush=True); log.write(s + "\n"); log.flush()
def jac(C, q):
	out = []
	for c in (0, 1):
		S = [set(x.tolist()) for x in C[c * QMAX: c * QMAX + q]] if len(C) == 2 * QMAX else [set(x.tolist()) for x in C[c * (len(C) // 2): c * (len(C) // 2) + q]]
		out += [len(a & b) / len(a | b) for a, b in itertools.combinations(S, 2)]
	return float(np.mean(out))
def conn(C, W, q):
	h = len(C) // 2; P = np.r_[np.arange(q), h + np.arange(q)]; X = C[P, :W]
	return dict(sbytes_cuts=float(((X >= SB[0]) & (X < SB[1])).sum(1).mean()), ttl_bits=float(np.isin(X, TTLB).sum(1).mean()))
draws = {d: s_draw(d) for d in DRAWS}
for W in WS:
	for q in QS:
		js = [jac(draws[d][:, :W], q) for d in DRAWS]; cs = [conn(draws[d], W, q) for d in DRAWS]
		L(step="conn", set="S", W=W, q=q, jaccard=float(np.mean(js)), sbytes_cuts=float(np.mean([c["sbytes_cuts"] for c in cs])), ttl_bits=float(np.mean([c["ttl_bits"] for c in cs])))
from common import Data, e_genome
D = Data(); ds = D.dataset
import verify_ids_baselines as V
from datasets import load_dataset
trd = load_dataset(V.HF_REPOS["unsw"], "random_3way")["train"].to_pandas(); assert np.array_equal(trd.label.values, np.asarray(ds.y_train_binary))
S_tr = (trd.sttl.values == 254) & (trd.ct_state_ttl.values == 1); del trd
XT = np.ascontiguousarray(ds.X_train.to_numpy_bool().T); gc.collect()
def shared(cols):
	k = keys_of(XT, cols); u, inv = np.unique(k, return_inverse=True); s = np.zeros(len(u), bool); o = np.zeros(len(u), bool)
	s[inv[S_tr]] = True; o[inv[~S_tr]] = True; return float((s & o).sum() / max(s.sum(), 1)), int(s.sum())
sets = {f"S_W{W}": draws[0][:, :W] for W in WS}
for nm, fn in (("Ranchor", ranchor_draw), ("Rwide", rwide_draw)):
	C = fn(0)
	for W in (120, 128): sets[f"{nm}_W{W}"] = C[:, :W]
gE = e_genome(7591); CE = np.asarray(gE.connections).reshape(-1, 80); sets["E7591_80b"] = CE
for nm, C in sets.items():
	h = len(C) // 2; idx = np.r_[np.arange(32), h + np.arange(32)] if nm != "E7591_80b" else np.r_[np.arange(32), gE.neurons_per_cluster[0] + np.arange(32)]
	r = [shared(C[i]) for i in idx]
	extra = {} if nm.startswith("S_W") else dict(jaccard_q64=jac(C, 64) if nm != "E7591_80b" else None, **conn(C, C.shape[1], 32))
	L(step="addr", set=nm, W=int(C.shape[1]), S_addr_shared_nonS=float(np.mean([x[0] for x in r])), S_distinct_addr=float(np.mean([x[1] for x in r])), **extra)
print("done", flush=True)
