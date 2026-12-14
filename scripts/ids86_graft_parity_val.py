"""IDS-86 pre-TEST check 2 — graft-path parity, VAL ONLY (docs/ids86_focused_graft_prereg.md §4 item 2).

TEST never enters a Rust cache: the dataset's report slot is rebound to VAL (ids57 `val_as_report`), so every
"report" number below is VAL (tuning grade, never a report number). No flow, no DB write, no checkpoint.

Candidate: the IDS-86b knee S W112 q32 + T W80 q32, on the 3 tuning genomes (GA best_f1 winners of E flows
7591/7592/7593, loaded through the production GraftSourceLoader = `ids_graft_source_flow`).

Part A — 86b's recorded numbers through the PRODUCTION in-cluster mixed-width path.
	For each genome and each 86b draw d (victim order seed 7100000+100*flow+d, lastcopy_v1; S rows of
	s_draw(d) at W112, T rows of t_draw(d) at W80 — exactly 86b's neurons), build ONE mixed-width genome
	(E-kept 80b + 32 S 112b + 32 T 80b per cluster) and score it with the report evaluator's
	evaluate_multiclass_at_thresholds (margin_val_cal). Must equal the phase2.yaml separate-group record
	(rule lastcopy_v1, var a, W112 q32, arm focused+T80).

Part B — the PRODUCTION graft (FocusedGraft victims + draws, full-TRAIN rfgain80 pools) vs the 86b
	separate-group method on the SAME neurons: E-kept, S group and T group each trained alone in Rust,
	per-neuron cell weights summed per cluster (lib_fine.combine), F1-optimal on VAL (common.readout).
	Per-row margin max |diff| and VAL F1/FPR must match within float tolerance.

	PYTHONPATH=src nice -n 10 python scripts/ids86_graft_parity_val.py | tee logs/ids/ids86/graft_parity_val_abi34.txt
"""
import hashlib
import os
import sys
import time
from wnn.io import research_yaml as ry

os.environ.setdefault("RAYON_NUM_THREADS", "4")
ROOT = "/Users/lacg/wnn"
sys.path.insert(0, f"{ROOT}/scripts")
sys.path.insert(0, f"{ROOT}/logs/ids/ids_focused_fine")
sys.path.insert(0, f"{ROOT}/logs/ids/ids_abstain_gates")
import numpy as np
import ids57_abi_equivalence as H
from ids86_graft_dry_run import CHECKPOINTS, DB_URI, ReadOnlyDashboard, calculator_config
from lib_fine import combine, genome, s_draw, t_draw
from common import readout, weights_of

FLOWS = (7591, 7592, 7593)
KNEE = {"ids_graft_strata_map": "strata_v1", "ids_graft_strata": ["S", "T"],
	"ids_graft_widths": [[112], [80]], "ids_graft_qs": [[0, 32], [0, 32]],
	"ids_graft_search": "grid", "ids_graft_select": "one_se", "ids_graft_fpr_margin": 0.00033}
POOL_PIN = {"S": "1180d782c0bca6f9", "T": "a6f74fe963453ab5"}
E_VAL_F1 = {7591: 95.761, 7592: 95.552, 7593: 95.729}          # check 1 (prereg §4)
DRY_RUN = {7591: ("9eb675edb1324084", "d316332cdd3d61be"),        # graft_dry_run_abi33_759x.txt (source, refit)
	7592: ("22a2b5e2590bd608", "e28405efd0d3fdc5"), 7593: ("2cd380f5a4adf25b", "06b6e227fa5d3398")}
PHASE2 = f"{ROOT}/logs/ids/ids_focused_fine/phase2.yaml"
DRAWS = range(5)
TOL_F1 = 1e-9   # percentage points
TOL_SCORE = 1e-6


class Mismatch(Exception):
	pass


def sha(a) -> str:
	return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def reference_rows() -> dict:
	out = {}
	for r in ry.load_records(PHASE2):
		if (r.get("step") == "point" and r["rule"] == "lastcopy_v1" and r["var"] == "a" and r["W"] == 112
				and r["q"] == 32 and r["arm"] == "focused+T80"):
			out[(r["flow"], r["d"])] = r
	return out


def val_cal(report, g) -> tuple[float, float]:
	"""Production path: one full-TRAIN training, margin_val_cal on the report slot (= VAL here)."""
	res = report.evaluate_multiclass_at_thresholds(g)
	m, v = res["modes"]["margin_val_cal"], res["val_partition"]["margin_val_cal"]
	if (m["macro_f1"], m["benign_fpr"]) != (v["macro_f1"], v["benign_fpr"]):
		raise Mismatch("report slot is not VAL (report and val_partition margin_val_cal differ)")
	return m["macro_f1"] * 100, m["benign_fpr"] * 100


def clusters(g) -> list[list[tuple]]:
	off, coff = g.cluster_neuron_offsets, g.connection_offsets
	return [[tuple(g.connections[coff[i]:coff[i + 1]]) for i in range(off[c], off[c + 1])] for c in range(g.num_clusters)]


def build(e_clusters, removed, added) -> object:
	"""Mixed-width genome: per cluster E minus `removed` positions (original order), then `added` rows."""
	from wnn.ram.strategies.connectivity.adaptive_cluster import ClusterGenome
	bits, npc, conns = [], [], []
	for c, cc in enumerate(e_clusters):
		rows = [r for i, r in enumerate(cc) if i not in removed[c]] + [tuple(int(x) for x in r) for r in added[c]]
		bits += [len(r) for r in rows]; conns += [x for r in rows for x in r]; npc.append(len(rows))
	return ClusterGenome(bits_per_neuron=bits, neurons_per_cluster=npc, connections=conns)


def lastcopy_removed(e_clusters, order, k) -> list[set]:
	"""86b's lastcopy_v1 drop sequence (phase2.drop_seq) cut at k victims per cluster."""
	out = []
	for c, cc in enumerate(e_clusters):
		grp = {}
		for i, r in enumerate(cc):
			grp.setdefault(r, []).append(i)
		gone = set()
		for v in order[c][:k]:
			gone.add(max(p for p in grp[cc[v]] if p not in gone))
		out.append(gone)
	return out


def group_sums(report, rows_per_cluster) -> tuple[np.ndarray, list[int]]:
	"""One Rust training of a homogeneous group; per-cluster sums of exported cell weights (86b method)."""
	npc = [len(r) for r in rows_per_cluster]
	w = len(rows_per_cluster[0][0])
	g = genome(npc, w, np.array([x for r in rows_per_cluster for x in r]))
	ex = report.export_neuron_outputs(g, partition="val", packed=True)
	W = weights_of(ex); del ex
	return np.column_stack([W[:, :npc[0]].sum(1, dtype=np.float64), W[:, npc[0]:].sum(1, dtype=np.float64)]), npc


def production_margin(report, g) -> np.ndarray:
	sc = np.asarray(report.export_neuron_outputs(g, partition="val", packed=True).scores, dtype=np.float64)
	return sc[:, 1] - sc[:, 0]


def load_flow(flow: int):
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.experiment import Experiment
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	dash = ReadOnlyDashboard(DB_URI)
	params = {**dash.get_flow(flow)["config"]["params"], **KNEE, "ids_graft_source_flow": flow}
	H.apply_production_env(params)
	source = GraftSourceLoader(dash, CHECKPOINTS, lambda m: None).load(flow, params)
	s = H.settings_for(params)
	factory = IdsEvaluatorFactory(log=lambda m: None)
	vd = H.val_as_report(factory.load(s))          # TEST dropped from the report slot before any Rust cache exists
	opt, report = H.build_pair(factory, vd, s)
	graft, selector = factory.focused_graft(vd, s)
	opt.set_focused_graft(graft, selector, s.graft)
	cfg = calculator_config(params)
	exp = Experiment(cfg, opt, lambda m: None)
	exp.graft_paired_hashes = source.paired_hashes
	calc = exp._fitness_calculator(cfg, exp._resolve_ce_anchor(cfg))
	src = [x for x in exp._graft_sources(source.population, source.metrics, calc) if any(t.value == "best_f1" for t in x[1])]
	return opt, report, graft, selector, src[0][0], np.asarray(vd.y_val_binary)


def part_a(flow, report, E, ref) -> list[dict]:
	ec = clusters(E); npc = [len(c) for c in ec]; off = [0, npc[0]]
	rows = []
	for d in DRAWS:
		rng = np.random.default_rng(7100000 + 100 * flow + d)
		order = [rng.permutation(npc[c]) for c in (0, 1)]        # in-cluster positions (86b: off[c] + perm)
		removed = lastcopy_removed(ec, order, 64)
		S, T = s_draw(d), t_draw(d)
		added = [[*S[c * 100:c * 100 + 32, :112], *T[c * 32:c * 32 + 32, :80]] for c in (0, 1)]
		g = build(ec, removed, added)
		f1, fpr = val_cal(report, g)
		r = ref[(flow, d)]
		rows.append({"d": d, "kept": [npc[c] - len(removed[c]) for c in (0, 1)], "ref_kept": r["kept"],
			"ref_f1": r["f1"], "ref_fpr": r["fpr"], "prod_f1": f1, "prod_fpr": fpr})
	return rows


def part_b(report, graft, selector, opt, E) -> dict:
	from wnn.ram.genome_hash import genome_hash
	from wnn.ram.strategies.connectivity.graft_candidate import GraftCandidate
	full = selector.pools(np.arange(opt.num_train_rows))
	anchors = set(int(b) for b in graft.anchor_bits)
	pools = {n: selector.pool_hash(set(p) | anchors) for n, p in zip(("S", "T"), full)}
	cand = GraftCandidate.of((112, 80), (32, 32))
	G = graft.graft(E, cand, full)
	victims = graft.victims(E, cand.total_q)
	h = int(genome_hash(E), 16)
	foc = [graft._focused(h, c, cand, full) for c in (0, 1)]
	ec = clusters(E)
	prod = val_cal(report, G)
	m_prod = production_margin(report, G)
	kept = [[r for i, r in enumerate(ec[c]) if i not in victims[c]] for c in (0, 1)]
	pk, npk = group_sums(report, kept)
	ps, nps = group_sums(report, [f[:32] for f in foc])
	pt, npt = group_sums(report, [f[32:] for f in foc])
	if any(len(r) != 112 for f in foc for r in f[:32]) or any(len(r) != 80 for f in foc for r in f[32:]):
		raise Mismatch("focused widths are not S112 / T80")
	m_ref = combine([(pk, npk), (ps, nps), (pt, npt)])
	r = _readout_all(m_ref)
	return {"pools": pools, "graft_hash": genome_hash(G), "victims": [sorted(int(i) for i in v) for v in victims],
		"npc": list(G.neurons_per_cluster), "widths": sorted(set(G.bits_per_neuron)),
		"focused_sha": sha(np.array([x for f in foc for r in f for x in r])),
		"prod_f1": prod[0], "prod_fpr": prod[1], "ref_f1": r["f1"], "ref_fpr": r["fpr"],
		"score_maxdiff": float(np.abs(m_prod - m_ref).max()), "margin_sha_prod": sha(m_prod.astype(np.float32)),
		"margin_sha_ref": sha(m_ref.astype(np.float32))}


_YB = {}


def _readout_all(m):
	"""common.readout (86b's F1-optimal-on-VAL rule) over every VAL row."""
	class _D:
		yb = _YB["yb"]
	return readout(_D, m, np.ones(len(m), bool))


def main() -> None:
	from wnn.ram.genome_hash import genome_hash
	t0 = time.time()
	wheel = H.wheel_record()
	print("IDS-86 pre-TEST check 2 — graft-path parity, VAL ONLY (TEST never in a Rust cache)")
	print(f"worker ABI {wheel['abi']}  wheel sha256 {wheel['wheel_binary_sha256'][:16]}  git {wheel['git_head'][:10]}"
		f"  harness {hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:16]}")
	print("candidate S W112 q32 + T W80 q32 (IDS-86b knee); all numbers VAL margin_val_cal, %; tuning grade only\n")
	ref = reference_rows()
	fails = []
	for flow in FLOWS:
		opt, report, graft, selector, E, yb = load_flow(flow)
		_YB["yb"] = yb
		eh = genome_hash(E)
		ef1, efpr = val_cal(report, E)
		print(f"=== flow {flow}  source best_f1 {eh} (dry-run {DRY_RUN[flow][0]})  E VAL F1 {ef1:.3f} FPR {efpr:.3f}"
			f" (check-1 {E_VAL_F1[flow]:.3f})")
		if eh != DRY_RUN[flow][0]: fails.append(f"{flow} source hash")
		if round(ef1, 3) != E_VAL_F1[flow]: fails.append(f"{flow} E VAL F1")
		print("  Part A: 86b draws through the production in-cluster path vs the 86b separate-group record")
		print("    d  kept(ours/ref)        ref F1     prod F1    dF1        ref FPR   prod FPR  dFPR")
		for r in part_a(flow, report, E, ref):
			df1, dfpr = r["prod_f1"] - r["ref_f1"], r["prod_fpr"] - r["ref_fpr"]
			print(f"    {r['d']}  {r['kept']}/{r['ref_kept']}  {r['ref_f1']:9.5f}  {r['prod_f1']:9.5f}  {df1:+.2e}  "
				f"{r['ref_fpr']:8.5f}  {r['prod_fpr']:8.5f}  {dfpr:+.2e}")
			if abs(df1) > TOL_F1 or abs(dfpr) > TOL_F1 or r["kept"] != r["ref_kept"]:
				fails.append(f"{flow} A d{r['d']}")
		b = part_b(report, graft, selector, opt, E)
		print("  Part B: production FocusedGraft (victims + draws) in-cluster vs the same neurons as separate groups")
		print(f"    pools {b['pools']} (pinned {POOL_PIN})")
		print(f"    grafted {b['graft_hash']} (dry-run refit {DRY_RUN[flow][1]})  npc {b['npc']}  widths {b['widths']}"
			f"  focused sha {b['focused_sha']}")
		print(f"    victims c0 ({len(b['victims'][0])}): {b['victims'][0]}")
		print(f"    victims c1 ({len(b['victims'][1])}): {b['victims'][1]}")
		print(f"    separate-group VAL F1 {b['ref_f1']:.5f} FPR {b['ref_fpr']:.5f} | production VAL F1 {b['prod_f1']:.5f}"
			f" FPR {b['prod_fpr']:.5f} | dF1 {b['prod_f1'] - b['ref_f1']:+.2e} dFPR {b['prod_fpr'] - b['ref_fpr']:+.2e}"
			f" | per-row margin max|diff| {b['score_maxdiff']:.2e} (sha prod {b['margin_sha_prod']} ref {b['margin_sha_ref']})")
		if b["pools"] != POOL_PIN: fails.append(f"{flow} pool hash")
		if b["graft_hash"] != DRY_RUN[flow][1]: fails.append(f"{flow} graft hash")
		if abs(b["prod_f1"] - b["ref_f1"]) > TOL_F1 or abs(b["prod_fpr"] - b["ref_fpr"]) > TOL_F1 \
				or b["score_maxdiff"] > TOL_SCORE:
			fails.append(f"{flow} B")
		print(f"    [{flow}] dF1 vs E (production draw, VAL): {b['prod_f1'] - ef1:+.3f}\n", flush=True)
		del opt, report
	print(f"VERDICT: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}   elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
	main()
