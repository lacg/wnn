"""Arm I1 (VAL only): max100n base + POSITIVE-ONLY specialists. Base = E's first 100 neurons per cluster (and a
seeded random 100 of E's neurons as a check), retrained by Rust as its own genome (BINARY vote .02, rate .25).
Specialists: k_spec per cluster at 160b, random connections, trained BINARY with ids_suppress_negatives=True (no
FALSE writes: TRUE iff an own-class TRAIN row visited the address; a miss reads FALSE = 0). Read is binary: fires or
abstains. score_c = mean(base_c) + w * fired_c / 100,  w in {1,2,5,10,25} (one-neuron weight = 1/100)."""
from common import *
D = Data(); L = Log("gate_I1")
ev = D.evaluator(); evs = D.evaluator(ids_suppress_negatives=True)
WS = (1, 2, 5, 10, 25)
for f in E_FLOWS:
	g = e_genome(f); npc = list(g.neurons_per_cluster); C = np.asarray(g.connections).reshape(-1, 80)
	sets = {"first100": np.r_[np.arange(100), npc[0] + np.arange(100)]}
	r = np.random.default_rng(f)
	sets["rand100"] = np.r_[np.sort(r.choice(npc[0], 100, replace=False)), npc[0] + np.sort(r.choice(npc[1], 100, replace=False))]
	for bname, sel in sets.items():
		gb = genome((100, 100), 80, C[sel]); exb = ev.export_neuron_outputs(gb, partition="val", packed=True); sb = np.asarray(exb.scores)
		_, _, bfp = unit_cells(ev, gb); bcells = int(bfp.physical_cells)
		mb = sb[:, 1] - sb[:, 0]
		L(flow=f, base=bname, variant="base100", cells=bcells, **readout(D, mb)); np.save(f"{OUT}/m_I1_E{f}_{bname}_base.npy", mb.astype(np.float32))
		for ks in (2, 8, 32):
			sp = genome((ks, ks), 160, np.random.default_rng([f, ks, len(bname)]).integers(0, T, 2 * ks * 160))
			exs = evs.export_neuron_outputs(sp, partition="val"); cs = exs.unpacked_cells() == 1
			fired = np.c_[cs[:, :ks].sum(1), cs[:, ks:].sum(1)].astype(np.float64)
			_, skeys, sfp = unit_cells(evs, sp)
			fstat = dict(fire_att_on_fuzS=float(cs[D.fuz & D.S][:, ks:].mean()), fire_ben_on_fuzS=float(cs[D.fuz & D.S][:, :ks].mean()),
				fire_att_on_benign=float(cs[D.yb == 0][:, ks:].mean()), fire_ben_on_benign=float(cs[D.yb == 0][:, :ks].mean()))
			for w in WS:
				m = (sb[:, 1] + w * fired[:, 1] / 100) - (sb[:, 0] + w * fired[:, 0] / 100)
				L(flow=f, base=bname, variant=f"k{ks}_w{w}", k_spec=ks, w=w, cells=bcells + int(sfp.physical_cells),
					spec_cells=int(sfp.physical_cells), spec_keys_per_neuron=float(skeys.mean()), **fstat, **readout(D, m))
				np.save(f"{OUT}/m_I1_E{f}_{bname}_k{ks}_w{w}.npy", m.astype(np.float32))
			gc.collect()
