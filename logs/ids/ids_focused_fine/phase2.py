"""PART A phase 2 (VAL only). argv[1] = points 'var:W:q,...' (knee + control points); argv[2] = knee 'var:W:q'.
(1) Controls at each point: R-anchor (random cut-E bits + >= 2 TTL anchor bits, clean draw) and R-wide (random bits,
    no anchor), same width/count, grafted, Rust-trained and scored exactly like the focused graft; 3 E x 5 draws.
(2) Drop rules for replaced E neurons (seeded random victim order, the sweep's order):
    plain_retrain   = victims removed, the E-kept genome retrained (Rust; the sweep's rule)
    lastcopy_v1     = random_lastcopy_v1: a victim with identical copies -> the LAST present copy is removed
    plain_keepcells = victims removed, survivors keep their ORIGINAL cells (no retrain; columns by original slot)
    By the probe, retraining renumbers occurrences, so plain_retrain == lastcopy_v1 exactly; they are both computed.
(3) Exact candidate: S (knee) + T k32 at 80b, under each drop rule.
(4) Split-half (20 VAL halves per genome): the knee's 5 draws alone; S+T80 at the knee; pick among all 49x2 S points."""
import sys, json, time
sys.path.insert(0, "/Users/lacg/wnn/logs/ids/ids_focused_fine")
import numpy as np
from lib_fine import *
from common import split_half
OUT = "/Users/lacg/wnn/logs/ids/ids_focused_fine"
PTS = [(v, int(W), int(q)) for v, W, q in (x.split(":") for x in sys.argv[1].split(","))]; KV, KW, KQ = sys.argv[2].split(":"); KW, KQ = int(KW), int(KQ)
log = open(f"{OUT}/phase2.jsonl", "a")
def L(**kw):
	s = json.dumps(kw, default=float); print(s, flush=True); log.write(s + "\n"); log.flush()
D = Data(); ev = D.evaluator(); t0 = time.time()
def s160(d): return draw_nested(np.random.default_rng(861000 + d), POOL_S, 2 * QMAX, wmax=160)
def ra160(d): return draw_nested(np.random.default_rng(880000 + d), ALLB, 2 * QMAX, wmax=160)
def rw160(d):
	rng = np.random.default_rng(890000 + d); return np.stack([rng.permutation(1104)[:160] for _ in range(2 * QMAX)])
SRC = {"focused": lambda d, W: (s_draw(d) if W <= WMAX else s160(d)), "R_anchor": lambda d, W: ra160(d), "R_wide": lambda d, W: rw160(d)}
Wset = sorted(set(W for _, W, _ in PTS)); qset = sorted(set(q for *_, q in PTS))
GR = {(a, W, d): Group(ev, SRC[a](d, W), QMAX, W, qset) for a in SRC for W in Wset for d in DRAWS}
GT = {d: Group(ev, t_draw(d), KT, 80, [KT]) for d in DRAWS}
L(step="groups", t=time.time() - t0)

def drop_seq(E, o, rule):
	"""Per cluster, the sequence of E slots actually removed when victims are taken in order o."""
	if rule != "lastcopy_v1": return o
	grp = {}
	for i, row in enumerate(E.C): grp.setdefault((0 if i < E.npc[0] else 1, tuple(row.tolist())), []).append(i)
	out = []
	for c in (0, 1):
		gone = set(); seq = []
		for v in o[c]:
			g = grp[(c, tuple(E.C[v].tolist()))]; last = max(p for p in g if p not in gone); gone.add(last); seq.append(last)
		out.append(np.array(seq))
	return out
def part_rule(E, keep, rule):
	if rule != "plain_keepcells": return E.part(keep)
	n0 = int((keep < E.npc[0]).sum())
	return (np.column_stack([E.W[:, keep[:n0]].sum(1, dtype=np.float64), E.W[:, keep[n0:]].sum(1, dtype=np.float64)]), np.array([n0, len(keep) - n0]),
		np.array([E.keys[keep[:n0]].sum(), E.keys[keep[n0:]].sum()]))
def cells_rule(E, keep, rule): return part_rule(E, keep, rule)[2] if rule == "plain_keepcells" else E.part_cells(keep)
def keep_for(E, seq, var, kadd, cadd, rule):
	if var == "a": return np.sort(np.r_[seq[0][kadd:], seq[1][kadd:]])
	full = [np.arange(E.npc[0]), E.npc[0] + np.arange(E.npc[1])]; tot = E.cluster_cells(); keep = []
	for c in (0, 1):
		j = 0
		while j < len(seq[c]) - 8:
			rest = [full[0], full[1]]; rest[c] = np.sort(np.setdiff1d(full[c], seq[c][:j]))
			if cells_rule(E, np.r_[rest[0], rest[1]], rule)[c] <= tot[c] - cadd[c]: break
			j += 1
		keep.append(np.setdiff1d(full[c], seq[c][:j]))
	return np.sort(np.r_[keep[0], keep[1]])
from sklearn.metrics import roc_auc_score
for f in E_FLOWS:
	E = EFull(ev, f); mb = combine([(np.column_stack([E.W[:, :E.npc[0]].sum(1, dtype=np.float64), E.W[:, E.npc[0]:].sum(1, dtype=np.float64)]), E.npc)]); rb = readout(D, mb)
	L(step="base", flow=f, f1=rb["f1"], fpr=rb["fpr"]); knee_c = {}; kneeT_c = {}
	for d in DRAWS:
		o = E.order(f, d)
		for rule in ("plain_retrain", "lastcopy_v1", "plain_keepcells"):
			seq = drop_seq(E, o, rule)
			for var, W, q in PTS:
				for a in SRC:
					for withT in (False, True):
						if withT and not (a == "focused" and (var, W, q) == (KV, KW, KQ)): continue
						G = GR[(a, W, d)]; parts = [(G.sum[q], [q, q])]; cadd = G.cells[q].copy(); kadd = q
						if withT: parts.append((GT[d].sum[KT], [KT, KT])); cadd = cadd + GT[d].cells[KT]; kadd += KT
						keep = keep_for(E, seq, var, kadd, cadd, rule); p = part_rule(E, keep, rule); m = combine([p] + parts); r = readout(D, m)
						L(step="point", flow=f, d=d, rule=rule, var=var, W=W, q=q, arm=a + ("+T80" if withT else ""), kept=p[1].tolist(), cells=int(p[2].sum() + cadd.sum()),
							f1=r["f1"], fpr=r["fpr"], r25=r["r25"], fuz_S=r["fuz_S"], dF1=r["f1"] - rb["f1"], dFPR=r["fpr"] - rb["fpr"], dr25=r["r25"] - rb["r25"])
						if rule == "plain_retrain" and a == "focused" and (var, W, q) == (KV, KW, KQ):
							(kneeT_c if withT else knee_c)[f"d{d}"] = m
	# split-half: knee alone, knee + T80, pick among all S points of the main grid (both variants)
	allc = {}
	for d in DRAWS:
		o = E.order(f, d); pa = {}
		for W in WS:
			G = Group(ev, s_draw(d), QMAX, W, QS)
			for q in QS:
				for var in ("a", "b"):
					if var == "a":
						if q not in pa: pa[q] = E.part(keep_equal_count(E, o, q))
						p = pa[q]
					else: p = E.part(keep_equal_cells(E, o, G.cells[q]))
					allc[f"{var}W{W}q{q}_d{d}"] = combine([p, (G.sum[q], [q, q])]).astype(np.float32)
			del G
	for name, C in (("knee_alone", knee_c), ("knee_plus_T80", kneeT_c), ("pick_all_S", allc)):
		sh = split_half(D, mb, {k: v.astype(np.float64) for k, v in C.items()})
		top = {} if name != "pick_all_S" else dict(zip(*np.unique([p.rsplit("_d", 1)[0] for p in sh[2]], return_counts=True)))
		L(step="split_half", flow=f, which=name, delta=sh[0], share_pos=sh[1], top={str(k): int(v) for k, v in top.items()})
	del E, allc; L(step="flow_done", flow=f, t=time.time() - t0)
print("done", flush=True)
