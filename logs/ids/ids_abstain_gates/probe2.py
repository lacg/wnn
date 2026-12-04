from common import *
D = Data(); ev = D.evaluator()
g = e_genome(7591); n0, n1 = g.neurons_per_cluster; C = np.asarray(g.connections).reshape(-1, 80)
rng = np.random.default_rng(1); k0 = np.sort(rng.choice(n0, 100, replace=False)); k1 = np.sort(rng.choice(n1, 100, replace=False)) + n0
c1 = ev.export_neuron_outputs(g, partition="val").unpacked_cells()
for name, sel, npc in (("subset", np.r_[k0, k1], (100, 100)), ("perm", np.r_[np.arange(n0)[::-1], n0 + np.arange(n1)], (n0, n1)), ("same", np.arange(n0 + n1), (n0, n1))):
	c2 = ev.export_neuron_outputs(genome(npc, 80, C[sel]), partition="val").unpacked_cells()
	d = (c1[:, sel] != c2).mean(0)
	print(name, "neurons differing", int((d > 0).sum()), "of", len(sel), "mean diff rate", float(d.mean()), "max", float(d.max()), flush=True)
