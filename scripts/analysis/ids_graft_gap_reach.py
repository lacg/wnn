"""IDS graft gap, lever probes A-C (VAL only, tuning genomes 7591-7593): does the graft machinery reach the
remaining pockets?

Every genome is built by the PRODUCTION FocusedGraft (victims random_lastcopy_v1, focused draws seeded by
[seed, hash(E), s, c, j, W]) on full-TRAIN rfgain80 pools, trained in Rust on full TRAIN, scored on VAL
(val_as_report; TEST never enters a Rust cache), read at the F1-optimal VAL tau (margin_val_cal rule).
Reference = the flow's own pick (G); each probe is paired with G on the same E genome. Draw noise: the graft seed is
also varied (flow seed + 1000k, k = 1, 2), and G's own pick is redrawn with those seeds as the paired reference.

Probes:
  A  more / wider S (q beyond the CV range's 100 cap; W 160) and more / wider T (W 104-160, q 64-100)
  B  a third stratum U = (sttl 62, ct_state_ttl 1), positive Exploits, feature sets from IDS-86 p1b_U
  C  T pool re-derived with proto added to its feature sets (proto separates Fuzzers-T from normal-T, AUC .64)

	cd /Users/lacg/wnn && PYTHONPATH=src:scripts/analysis nice -n 10 wnn/bin/python scripts/analysis/ids_graft_gap_reach.py
"""
import time
from pathlib import Path

import numpy as np

import ids_graft_gap_common as C
import ids57_abi_equivalence as H

U_SETS = (("ct_srv_dst", "Dpkts", "sbytes", "Dintpkt", "tcprtt"), ("ct_srv_dst", "dmeansz", "Spkts", "Sintpkt", "dur"))
T_PROTO_SETS = (("sbytes", "ct_srv_dst", "ct_src_dport_ltm"), ("smeansz", "ct_srv_dst", "ct_src_dport_ltm"),
	("proto", "sbytes", "ct_srv_dst"))
SEEDS = (0, 1000, 2000)


def strata_map(extra: str | None):
	from wnn.ids.graft_strata_map import GraftStrataMap, GraftStratum
	base = GraftStrataMap.load("strata_v1", "unsw-nb15")
	S, T = base.strata
	if extra == "T_proto":
		T = GraftStratum("T", T.rule, T.positive, T.negative, T_PROTO_SETS)
	strata = (S, T)
	if extra == "U":
		strata += (GraftStratum("U", (("sttl", (62,)), ("ct_state_ttl", (1,))), "Exploits", "benign", U_SETS),)
	return GraftStrataMap(f"probe_{extra}", "unsw-nb15", base.anchor_features, strata, Path("probe"))


def grafter(dataset, smap, seed):
	from wnn.ids.separating_bit_selector import SeparatingBitSelector
	from wnn.ram.strategies.connectivity.focused_graft import FocusedGraft, GraftPool, GraftReplaceRule
	sel = SeparatingBitSelector(smap, dataset)
	graft = FocusedGraft(smap.names, smap.anchor_bits(dataset.encoder), dataset.X_train.total_bits, 2,
		GraftPool.FOCUSED, GraftReplaceRule.RANDOM_LASTCOPY_V1, seed)
	return graft, sel


def probes(pick):
	ws, wt = pick.widths; qs, qt = pick.qs
	wt = wt or 80
	out = {"G (pick)": ((ws, wt), (qs, qt), None)}
	for q in (128, 160):
		out[f"A S{ws}q{q} T{wt}q{qt}"] = ((ws, wt), (q, qt), None)
	out[f"A S160q{qs} T{wt}q{qt}"] = ((160, wt), (qs, qt), None)
	for w, q in ((80, 100), (104, 64), (128, 64), (160, 64), (128, 100)):
		out[f"A S{ws}q{qs} T{w}q{q}"] = ((ws, w), (qs, q), None)
	for w, q in ((80, 32), (80, 64), (120, 32)):
		out[f"B +U{w}q{q}"] = ((ws, wt, w), (qs, qt, q), "U")
	for w, q in ((80, max(qt, 32)), (128, 64)):
		out[f"C T_proto{w}q{q}"] = ((ws, w), (qs, q), "T_proto")
	return out


def main():
	from wnn.ram.genome_hash import genome_hash
	from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate
	t0 = time.time()
	log = C.log_records("reach")
	fac = C.factory()
	dataset = C.load_dataset(fac)
	vd = H.val_as_report(dataset)
	yb = np.asarray(dataset.y_val_binary)
	picks = np.load(f"{C.OUT}/val_margins.npz")
	maps = {k: strata_map(k) for k in (None, "U", "T_proto")}
	pools = {}
	for eflow, gflow, seed in C.PAIRS:
		eh, E = C.final_genome(eflow, "ga_neurons")
		gh, Gstored = C.final_genome(gflow, "graft")
		pk = picks[f"pick_{eflow}"]
		pick = GraftCandidate.of(tuple(pk[:2]), tuple(pk[2:]))
		ev = C.report_evaluator(fac, vd, C.settings(eflow))
		for k, smap in maps.items():
			if k not in pools:
				_, sel = grafter(dataset, smap, seed)
				pools[k] = sel.pools(np.arange(len(dataset.y_train_binary)))
				print(f"pools[{k}] sizes {[len(p) for p in pools[k]]}", flush=True)
		for dseed in SEEDS:
			grafts = {k: grafter(dataset, smap, seed + dseed)[0] for k, smap in maps.items()}
			for label, (w, q, k) in probes(pick).items():
				if k == "U":   # the U pool is small: cap W_U at |pool U| + anchors
					w = (*w[:2], min(w[2], len(pools["U"][2] | set(int(b) for b in grafts["U"].anchor_bits))))
				cand = GraftCandidate.of(w, q)
				g = grafts[k].graft(E, cand, pools[k])
				if dseed == 0 and label == "G (pick)" and genome_hash(g) != gh:
					raise SystemExit(f"{gflow}: the re-grafted pick {genome_hash(g)} is not the stored G {gh}")
				m = C.margins(ev, g)
				tau = C.f1_opt_tau(m, yb)
				f1, fpr = C.macro_f1(m >= tau, yb)
				log(flow=eflow, seed_off=dseed, probe=label, cand=cand.label(maps[k].names), f1=f1, fpr=fpr,
					cells_proxy=int(sum(g.bits_per_neuron)), n=list(g.neurons_per_cluster))
		del ev
	print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
	main()
