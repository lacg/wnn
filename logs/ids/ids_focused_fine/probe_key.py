"""Probe 2: map neurons by (cluster, connections, occurrence rank) -- exact tuple vs sorted set -- and check columns."""
import sys
sys.path.insert(0, "/Users/lacg/wnn/logs/ids/ids_abstain_gates")
import numpy as np
from common import Data, e_genome, genome, weights_of
def keymap(C, npc, sort):
	seen = {}; out = []
	for i, row in enumerate(C):
		c = 0 if i < npc[0] else 1; t = tuple(sorted(row.tolist())) if sort else tuple(row.tolist()); k = (c, t); n = seen.get(k, 0); seen[k] = n + 1; out.append((c, t, n))
	return out
D = Data(); ev = D.evaluator()
g = e_genome(7591); C = np.asarray(g.connections).reshape(-1, 80); npc = list(g.neurons_per_cluster)
WE = weights_of(ev.export_neuron_outputs(g, partition="val", packed=True))
rng = np.random.default_rng(1)
keep = np.sort(np.r_[rng.choice(npc[0], npc[0] - 64, replace=False), npc[0] + rng.choice(npc[1], npc[1] - 64, replace=False)])
perm = np.r_[np.arange(npc[0])[::-1], npc[0] + np.arange(npc[1])[::-1]]
k0 = int((keep < npc[0]).sum())
for name, rows, n2 in (("subset", keep, [k0, len(keep) - k0]), ("reversed", perm, npc)):
	W2 = weights_of(ev.export_neuron_outputs(genome(n2, 80, C[rows]), partition="val", packed=True))
	for sort in (False, True):
		full = {k: j for j, k in enumerate(keymap(C, npc, sort))}; ks = keymap(C[rows], n2, sort)
		cols = np.array([full[k] for k in ks]); d = np.abs(W2 - WE[:, cols]).max(0)
		print(name, "sorted" if sort else "exact", "max diff", float(d.max()), "mismatched", int((d > 0).sum()), flush=True)
# exact-duplicate tuples vs set-duplicates
ex = keymap(C, npc, False); st = keymap(C, npc, True)
print("exact dup", sum(k[2] > 0 for k in ex), "set dup", sum(k[2] > 0 for k in st))
