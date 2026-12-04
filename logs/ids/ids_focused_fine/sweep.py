"""PART A fine sweep (VAL only). S-focused W in WS x q in QS, variants (a) equal count / (b) equal cells, alone and
with T-focused k=32 at W_T in {80,104,128}. 3 E genomes x 5 nested draws. E drop order = seeded random permutation."""
import sys, json, time
sys.path.insert(0, "/Users/lacg/wnn/logs/ids/ids_focused_fine")
import numpy as np
from lib_fine import *
from sklearn.metrics import roc_auc_score
OUT = "/Users/lacg/wnn/logs/ids/ids_focused_fine"
log = open(f"{OUT}/sweep.jsonl", "a")
def L(**kw):
	s = json.dumps(kw, default=float); print(s, flush=True); log.write(s + "\n"); log.flush()
D = Data(); ev = D.evaluator(); T = np.load(f"{OS}/val_regions.npz")["T"]
masks = {"S": (D.S & D.fuz, D.S & (D.yb == 0)), "T": (T & D.fuz, T & (D.yb == 0))}
def auc(m, k):
	F, N = masks[k]; return float(roc_auc_score(np.r_[np.ones(F.sum()), np.zeros(N.sum())], np.r_[m[F], m[N]]) * 100)
L(step="pools", S=len(POOL_S), T=len(POOL_T), S_hash=pool_hash(POOL_S), T_hash=pool_hash(POOL_T), ttl=len(TTLB), S_bits=POOL_S.tolist(), T_bits=POOL_T.tolist())
t0 = time.time()
GS = {(W, d): Group(ev, s_draw(d), QMAX, W, QS) for W in WS for d in DRAWS}
GT = {(W, d): Group(ev, t_draw(d), KT, W, [KT]) for W in WT for d in DRAWS}
L(step="groups", t=time.time() - t0, S_cells_per_neuron={W: float(np.mean([GS[(W, d)].cells[QMAX].sum() for d in DRAWS]) / (2 * QMAX)) for W in WS},
	T_cells_per_neuron={W: float(np.mean([GT[(W, d)].cells[KT].sum() for d in DRAWS]) / (2 * KT)) for W in WT})
for f in E_FLOWS:
	E = EFull(ev, f); mb = combine([(E.W.sum(1) if False else np.column_stack([E.W[:, :E.npc[0]].sum(1, dtype=np.float64), E.W[:, E.npc[0]:].sum(1, dtype=np.float64)]), E.npc)])
	rb = readout(D, mb); L(step="base", flow=f, cells=E.cells, **rb, aucS=auc(mb, "S"), aucT=auc(mb, "T"))
	if f == E_FLOWS[0]:
		# exact check of the keyed column-sum method against direct Rust retrains: (b) W104 q48 + T80, draw 0
		o = E.order(f, 0); add = GS[(104, 0)].cells[48] + GT[(80, 0)].cells[KT]; kb = keep_equal_cells(E, o, add)
		pe = E.part(kb); m1 = combine([pe, (GS[(104, 0)].sum[48], [48, 48]), (GT[(80, 0)].sum[KT], [KT, KT])])
		from common import genome as G_, weights_of as w_, unit_cells as u_
		n0 = int((kb < E.npc[0]).sum()); gk = G_([n0, len(kb) - n0], 80, E.C[kb]); exk = ev.export_neuron_outputs(gk, partition="val", packed=True)
		Ck = s_draw(0); pre = np.r_[np.arange(48), QMAX + np.arange(48)]; gs = G_([48, 48], 104, Ck[pre, :104]); Ct = t_draw(0); gt = G_([KT, KT], 80, Ct[:, :80])
		def sums(g):
			ex = ev.export_neuron_outputs(g, partition="val", packed=True); Wt = w_(ex); sl = ex.cluster_slices(); return np.column_stack([Wt[:, x].sum(1, dtype=np.float64) for x in sl])
		m2 = combine([(sums(gk), [n0, len(kb) - n0]), (sums(gs), [48, 48]), (sums(gt), [KT, KT])])
		cells2 = sum(int(u_(ev, g)[2].physical_cells) for g in (gk, gs, gt))
		L(step="method_check", max_margin_diff=float(np.abs(m1 - m2).max()), cells_keyed=int(pe[2].sum() + add.sum()), cells_rust=cells2, cells_E=E.cells)
	for d in DRAWS:
		o = E.order(f, d); pa = {}
		def part_a(qd):
			if qd not in pa: pa[qd] = E.part(keep_equal_count(E, o, qd))
			return pa[qd]
		for W in WS:
			for q in QS:
				gS = (GS[(W, d)].sum[q], [q, q]); cS = GS[(W, d)].cells[q]
				for arm, wt in [("S", None)] + [(f"S+T{x}", x) for x in WT]:
					extra = [] if wt is None else [(GT[(wt, d)].sum[KT], [KT, KT])]
					cadd = cS + (0 if wt is None else GT[(wt, d)].cells[KT]); kadd = q + (0 if wt is None else KT)
					for var in ("a", "b"):
						p = part_a(kadd) if var == "a" else E.part(keep_equal_cells(E, o, cadd))
						m = combine([p, gS] + extra); r = readout(D, m); cells = int(p[2].sum() + cadd.sum())
						L(step="point", flow=f, d=d, W=W, q=q, arm=arm, var=var, kept=p[1].tolist(), cells=cells, dcells=cells - E.cells,
							f1=r["f1"], fpr=r["fpr"], r25=r["r25"], fuz_S=r["fuz_S"], aucS=auc(m, "S"), aucT=auc(m, "T"),
							dF1=r["f1"] - rb["f1"], dFPR=r["fpr"] - rb["fpr"], dr25=r["r25"] - rb["r25"])
		L(step="draw_done", flow=f, d=d, t=time.time() - t0)
	del E
print("done", time.time() - t0, flush=True)
