"""Aggregate the gate jsonl files into the doc tables + split-half honest estimates (VAL only)."""
import sys, json, collections
from common import *
D = Data()
def load(n):
	try: return [json.loads(l) for l in open(f"{OUT}/{n}.jsonl")]
	except FileNotFoundError: return []
def mm(p): return np.load(f"{OUT}/{p}.npy").astype(np.float64)
def row(name, recs, basef1, basefpr, extra=""):
	f1 = np.array([r["f1"] for r in recs]); d = f1 - np.array(basef1); fpr = np.array([r["fpr"] for r in recs])
	g = lambda k: np.mean([r[k] for r in recs])
	return (f"{name:<28} {f1.mean():7.3f} {d.mean():+7.3f} {int((d > 0).sum())}/{len(d)}  {fpr.mean():6.3f} {fpr.mean() - np.mean(basefpr):+6.3f}"
		f"  {g('fuz'):5.1f} {g('fuz_S'):5.1f} {g('fuz_notwin'):5.1f}  {g('r25'):5.2f}  {g('cells') / 1e6:5.2f}M {extra}")
HDR = f"{'variant':<28} {'F1':>7} {'dF1':>7} wins  {'FPR':>6} {'dFPR':>6}  {'Fuz':>5} {'FuzS':>5} {'FzNT':>5}  {'r@.25':>5}  cells"
def sh(bases, cand_fn, n=20):
	out = [split_half(D, mm(f"m_base_{b}"), cand_fn(b), n_splits=n, seed=i) for i, b in enumerate(bases)]
	return np.mean([o[0] for o in out]), np.mean([o[1] for o in out]), collections.Counter(p for o in out for p in o[2]).most_common(3)
which = sys.argv[1:] or ["A", "C", "I1", "I2"]
if "A" in which:
	A = load("gate_A")
	for grp, bases in (("E", [f"E{f}" for f in E_FLOWS]), ("rand", [f"r{s}" for s in RAND_SEEDS])):
		B = {r["base"]: r for r in A if r["variant"] == "base" and r["base"] in bases}
		if len(B) < len(bases): continue
		bf = [B[b]["f1"] for b in bases]; bp = [B[b]["fpr"] for b in bases]
		print(f"\n== A on {grp} ({len(bases)} bases) ==\n" + HDR)
		print(row("base", [B[b] for b in bases], bf, bp))
		for v in ("eq_rand", "eq_impact", "cut_rand", "cut_impact", "add"):
			for Wb in (128, 160, 256):
				for k in (8, 16, 32):
					rs = [next(r for r in A if r["base"] == b and r["variant"] == v and r.get("W") == Wb and r.get("k") == k) for b in bases]
					tag = f"bank_cells={np.mean([r['bank_cells'] for r in rs]) / 1e6:.2f}M kept={rs[0].get('kept', '')}"
					print(row(f"{v} W{Wb} k{k}", rs, bf, bp, tag))
		for v in ("eq_rand", "eq_impact"):
			d, pos, _ = sh(bases, lambda b: {"p": mm(f"m_A_{b}_W160_k32_{v.split('_')[1]}")})
			print(f"split-half (tau only) {v} W160 k32: {d:+.3f}  share>0 {pos:.2f}")
		d, pos, picks = sh(bases, lambda b: {f"W{Wb}k{k}{r}": mm(f"m_A_{b}_W{Wb}_k{k}_{r}") for Wb in (128, 160, 256) for k in (8, 16, 32) for r in ("rand", "impact")})
		print(f"split-half (pick among 18 equal-cell points): {d:+.3f}  share>0 {pos:.2f}  picks {picks}")
		d, pos, picks = sh(bases, lambda b: {f"W{Wb}k{k}": mm(f"m_A_{b}_W{Wb}_k{k}_add") for Wb in (128, 160, 256) for k in (8, 16, 32)})
		print(f"split-half (pick among 9 add points, MORE cells): {d:+.3f}  share>0 {pos:.2f}  picks {picks}")
if "C" in which:
	Cr = load("gate_C"); bases = [f"E{f}" for f in E_FLOWS]
	B = {r["flow"]: r for r in Cr if r["variant"] == "base"}
	if len(B) == 3:
		bf = [B[f]["f1"] for f in E_FLOWS]; bp = [B[f]["fpr"] for f in E_FLOWS]
		print("\n== C on E ==\n" + HDR); print(row("base", [B[f] for f in E_FLOWS], bf, bp))
		for v in ("C", "C2_0.1", "C2_0.25", "C_renorm", "C2_0.1_renorm", "C2_0.25_renorm"):
			rs = [next(r for r in Cr if r["flow"] == f and r["variant"] == v) for f in E_FLOWS]
			ex = "" if "renorm" in v else f"contested_read={np.mean([r['contested_read'] for r in rs]):.3f} TRUE_off={np.mean([r['prod_true_turned_off'] for r in rs]):.3f}"
			print(row(v, rs, bf, bp, ex))
		for v in ("C", "C2_0.1", "C2_0.25"):
			d, pos, _ = sh(bases, lambda b: {"p": mm(f"m_C_{b}_{v}")}); print(f"split-half (tau only) {v}: {d:+.3f} share>0 {pos:.2f}")
		d, pos, picks = sh(bases, lambda b: {v: mm(f"m_C_{b}_{v}") for v in ("C", "C2_0.1", "C2_0.25")})
		print(f"split-half (pick among C, C2 .1, C2 .25): {d:+.3f} share>0 {pos:.2f} picks {picks}")
if "I1" in which:
	I = load("gate_I1"); bases = [f"E{f}" for f in E_FLOWS]
	Ab = {f"E{r['flow']}": dict(r, cells=r["cells"]) for r in load("gate_C") if r["variant"] == "base"}
	bf = [Ab[b]["f1"] for b in bases]; bp = [Ab[b]["fpr"] for b in bases]
	for bname in ("first100", "rand100"):
		print(f"\n== I1 base={bname} (paired baseline = full E) ==\n" + HDR); print(row("E full", [Ab[b] for b in bases], bf, bp))
		rs = [next(r for r in I if r["flow"] == f and r["base"] == bname and r["variant"] == "base100") for f in E_FLOWS]; print(row("base100 alone", rs, bf, bp))
		for ks in (2, 8, 32):
			for w in (1, 2, 5, 10, 25):
				rs = [next(r for r in I if r["flow"] == f and r["base"] == bname and r["variant"] == f"k{ks}_w{w}") for f in E_FLOWS]
				print(row(f"k{ks} w{w}", rs, bf, bp, f"fire_att@fuzS={np.mean([r['fire_att_on_fuzS'] for r in rs]):.3f} fire_att@ben={np.mean([r['fire_att_on_benign'] for r in rs]):.3f}"))
			d, pos, picks = sh(bases, lambda b: {f"w{w}": mm(f"m_I1_{b}_{bname}_k{ks}_w{w}") for w in (1, 2, 5, 10, 25)})
			print(f"split-half k{ks} (pick w on half A; vs full E): {d:+.3f} share>0 {pos:.2f} picks {picks}")
		d, pos, picks = sh(bases, lambda b: {f"k{ks}w{w}": mm(f"m_I1_{b}_{bname}_k{ks}_w{w}") for ks in (2, 8, 32) for w in (1, 2, 5, 10, 25)})
		print(f"split-half (pick k and w; vs full E): {d:+.3f} share>0 {pos:.2f} picks {picks}")
if "I2" in which:
	I = load("gate_I2")
	ref = {r["seed"]: r for r in I if r["genome"] == "r250x80" and r["mode"] == "BINARY"}
	bf = [ref[s]["f1"] for s in RAND_SEEDS]; bp = [ref[s]["fpr"] for s in RAND_SEEDS]
	print("\n== I2 (paired baseline = random 250x80 BINARY, same seed) ==\n" + HDR)
	for gname, mode in (("r250x80", "BINARY"), ("r250x80", "QUAD"), ("r50x160", "BINARY"), ("r50x160", "QUAD"), ("r50x160", "QUAD_abstain"), ("r100x160", "QUAD_abstain")):
		rs = [next(r for r in I if r["seed"] == s and r["genome"] == gname and r["mode"] == mode) for s in RAND_SEEDS]
		mr = f" miss={np.mean([r['val_miss_rate'] for r in rs]):.4f} missFuzS={np.mean([r['val_miss_rate_fuzS'] for r in rs]):.4f}" if mode == "QUAD" else ""
		print(row(f"{gname} {mode}", rs, bf, bp, f"keys/neuron={np.mean([r['keys_per_neuron'] for r in rs]):.0f}{mr}"))
	for gname, mode in (("r50x160", "BINARY"), ("r50x160", "QUAD"), ("r50x160", "QUAD_abstain"), ("r100x160", "QUAD_abstain")):
		out = [split_half(D, mm(f"m_I2_r250x80_BINARY_s{s}"), {"p": mm(f"m_I2_{gname}_{mode}_s{s}")}, seed=s) for s in RAND_SEEDS]
		print(f"split-half (tau only) {gname} {mode} vs r250x80: {np.mean([o[0] for o in out]):+.3f} share>0 {np.mean([o[1] for o in out]):.2f}")
