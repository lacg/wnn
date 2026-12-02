"""IDS graft gap, step 1 (VAL only, tuning genomes): per-row VAL margins of E and G, the G pick, and checks.

- E = 7591-7593 GA best_f1, G = 7645/7648/7651 graft best_f1 (stored genomes, retrained in Rust on full TRAIN).
- VAL is rebound to the report slot (`val_as_report`); TEST never enters a Rust cache.
- Check: the retrained VAL margin_val_cal F1 must equal the worker's logged [VAL] line for that genome.
- The pick (W_S, q_S, q_T) is identified by re-grafting E with the production FocusedGraft on full-TRAIN pools and
  matching the stored G hash.

	cd /Users/lacg/wnn && PYTHONPATH=src nice -n 10 wnn/bin/python scripts/analysis/ids_graft_gap_val.py
"""
import time

import numpy as np

import ids_graft_gap_common as C
import ids57_abi_equivalence as H

LOGGED_VAL_F1 = {7591: 95.7611, 7592: 95.5517, 7593: 95.7295, 7645: 95.7740, 7648: 95.7576, 7651: 95.8406}


def identify_pick(fac, dataset, gflow, E, g_hash):
	from wnn.ram.genome_hash import genome_hash
	from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate
	s = C.settings(gflow)
	graft, selector = fac.focused_graft(dataset, s)
	full = selector.pools(np.arange(len(dataset.y_train_binary)))
	anchors = set(int(b) for b in graft.anchor_bits)
	hashes = {n: selector.pool_hash(set(p) | anchors) for n, p in zip(("S", "T"), full)}
	off = E.cluster_neuron_offsets
	for ws in range(80, 168, 8):
		for qs in range(0, 132, 4):
			for qt in (0, 32, 64):
				cand = GraftCandidate.of((ws, 80), (qs, qt))
				if cand.total_q >= min(off[1] - off[0], off[2] - off[1]):
					continue
				if genome_hash(graft.graft(E, cand, full)) == g_hash:
					return cand, hashes, full
	return None, hashes, full


def main():
	t0 = time.time()
	fac = C.factory()
	dataset = C.load_dataset(fac)
	vd = H.val_as_report(dataset)
	yb = np.asarray(dataset.y_val_binary)
	out = {}
	for eflow, gflow, seed in C.PAIRS:
		eh, E = C.final_genome(eflow, "ga_neurons")
		gh, G = C.final_genome(gflow, "graft")
		s = C.settings(eflow)
		ev = C.report_evaluator(fac, vd, s)
		for tag, flow, g in (("E", eflow, E), ("G", gflow, G)):
			m = C.margins(ev, g)
			tau = C.f1_opt_tau(m, yb)
			f1, fpr = C.macro_f1(m >= tau, yb)
			ok = abs(round(f1, 4) - LOGGED_VAL_F1[flow]) < 6e-5
			print(f"[{tag} {flow}] VAL F1 {f1:.4f} FPR {fpr:.4f} tau {tau:+.5f}  logged {LOGGED_VAL_F1[flow]:.4f}  "
				f"{'OK' if ok else 'MISMATCH'}", flush=True)
			if not ok:
				raise SystemExit("VAL re-score does not reproduce the worker's logged VAL number")
			out[f"{tag}_{eflow}"] = m.astype(np.float32); out[f"tau_{tag}_{eflow}"] = tau
		del ev
		cand, hashes, _ = identify_pick(fac, dataset, gflow, E, gh)
		print(f"[pick {gflow}] source {eh} -> {gh}: {cand} pools {hashes}", flush=True)
		out[f"pick_{eflow}"] = np.array([*cand.widths, *cand.qs]) if cand else np.array([-1])
	np.savez(f"{C.OUT}/val_margins.npz", **out)
	print(f"saved {C.OUT}/val_margins.npz  elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
	main()
