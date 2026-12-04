"""Probe (VAL only): is a neuron's exported VAL cell column a function of (cluster, connections, occurrence) only,
independent of position and of the other neurons in the genome? If yes, every subset/union = column sums of one Rust
training per group. Checked exactly against fresh Rust retrains."""
import sys, json
sys.path.insert(0, "/Users/lacg/wnn/logs/ids/ids_abstain_gates")
import numpy as np
from common import Data, e_genome, genome, weights_of, unit_cells
D = Data(); ev = D.evaluator()
g = e_genome(7591); C = np.asarray(g.connections).reshape(-1, 80); npc = list(g.neurons_per_cluster)
ex = ev.export_neuron_outputs(g, partition="val", packed=True); WE = weights_of(ex)
idx, keys, fp = unit_cells(ev, g)
print("npc", npc, "neurons", len(C), "units", len(keys), "uniq idx", len(np.unique(idx)), "phys", fp.physical_cells, "sum keys(units)", keys.sum(), "sum keys[idx]", keys[idx].sum(), flush=True)
# duplicate connection sets within cluster
for c, sl in ((0, slice(0, npc[0])), (1, slice(npc[0], None))):
	t = [tuple(sorted(x)) for x in C[sl]]; print("cluster", c, "dup conn sets", len(t) - len(set(t)), flush=True)
rng = np.random.default_rng(1)
keep = np.sort(np.r_[rng.choice(npc[0], npc[0] - 64, replace=False), npc[0] + rng.choice(npc[1], npc[1] - 64, replace=False)])
k0 = int((keep < npc[0]).sum()); gk = genome([k0, len(keep) - k0], 80, C[keep])
Wk = weights_of(ev.export_neuron_outputs(gk, partition="val", packed=True))
print("subset vs full columns: max abs diff", float(np.abs(Wk - WE[:, keep]).max()), "n mismatched cols", int((np.abs(Wk - WE[:, keep]).max(0) > 0).sum()), flush=True)
# reversed order within cluster
perm = np.r_[np.arange(npc[0])[::-1], npc[0] + np.arange(npc[1])[::-1]]
Wr = weights_of(ev.export_neuron_outputs(genome(npc, 80, C[perm]), partition="val", packed=True))
print("reversed order: max abs diff", float(np.abs(Wr - WE[:, perm]).max()), flush=True)
# a focused-like width-120 group: prefix of 32 vs full 100
Cf = np.random.default_rng(5).integers(0, 1104, (200, 120))
Wf = weights_of(ev.export_neuron_outputs(genome([100, 100], 120, Cf), partition="val", packed=True))
pre = np.r_[np.arange(32), 100 + np.arange(32)]
Wp = weights_of(ev.export_neuron_outputs(genome([32, 32], 120, Cf[pre]), partition="val", packed=True))
print("W120 prefix32 vs in-100: max abs diff", float(np.abs(Wp - Wf[:, pre]).max()), flush=True)
_, kf, fpf = unit_cells(ev, genome([100, 100], 120, Cf)); _, kp, fpp = unit_cells(ev, genome([32, 32], 120, Cf[pre]))
print("keys prefix equal:", bool(np.array_equal(kp, kf[pre])), fpp.physical_cells, kp.sum(), flush=True)
