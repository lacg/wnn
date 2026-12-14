"""IDS swap-2 smoke (Luiz 29/11/2026: smoke ahead of the four restarted flows). Two SMALL flows on the E500 s1 recipe
(flow 7639, unswr random_3way, BINARY, vote, fixed 80 bits, Grid -> GA Neurons), identical except the cache flag:

  SMOKE2-...-cacheoff : max_neurons 100, max_neurons_per_cluster [100, 50], ids_neuron_cache false
  SMOKE2-...-cacheon  : the same + ids_neuron_cache true

What it proves on the real worker (ABI 31), end to end through IDSEvaluator:
  1. the per-cluster caps run (grid shapes [5,5]..[100,50]; no genome over its cluster cap);
  2. the vote cache changes NOTHING: per-iteration best_ce / best_f1 / best_fpr and every test_summaries cell of the
     two flows are bit-identical (same seed, same recipe);
  3. how much faster GA Neurons is with the cache on (per-generation elapsed_secs).
Smoke numbers are never results: tiny budget, report-only.

  --dry-run   build both bodies from the read-only DB and print the diff vs 7639 (no API call)
  --queue     POST both (cacheoff first), verify (Rule 2), PATCH queued; requires the installed worker wheel at ABI 31
  --compare   after both finished: the bit-identity + timing table"""
import argparse
import sqlite3
import sys
from pathlib import Path
from wnn.io import research_yaml as ry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import queue_ids56_vote_share_ab as Q  # noqa: E402  (DB, API, CTX, EXPS, call, check)
import queue_ids78_79_unswr as P  # noqa: E402  (post_once, verify)
from queue_ids60_unswt_ce20 import diff  # noqa: E402

SOURCE = 7639
NAME = "SMOKE2-unswr-desir-BINARY-2m-cap100x50-fixb80-encoff-cutE-ga8-r20421"
SMALL = {"max_neurons": 100, "max_neurons_per_cluster": [100, 50], "ga_generations": 8, "population_size": 20,
	"patience": 3}
WORKER_ABI = 31


def source(db) -> tuple[dict, str]:
	name, cfg, status = db.execute("select name, config_json, status from flows where id=?", (SOURCE,)).fetchone()
	cfg = ry.loads(cfg)
	p = cfg["params"]
	assert name.startswith("IDS79-unswr") and status == "completed" and p["seed"] == 20421, name
	assert p["min_bits"] == p["max_bits"] == 80 and p["bits_grid"] == [80] and p["memory_mode"] == "BINARY"
	assert p["ids_write_rule"] == "vote" and "neurons_grid" not in p, p
	return p, cfg["template"]


def body(db, cache: bool) -> dict:
	base, template = source(db)
	params = {**base, **SMALL, "ids_neuron_cache": cache}
	assert sorted(diff(base, params)) == sorted([*SMALL, "ids_neuron_cache"]), diff(base, params)
	tag = "cacheon" if cache else "cacheoff"
	desc = (f"IDS swap-2 SMOKE (report-only, never a result): clone of {SOURCE} (E500 s1 recipe) at a tiny budget "
		f"{SMALL} + ids_neuron_cache {str(cache).lower()}. Pair: the -cacheoff / -cacheon flows must be bit-identical "
		f"(scripts/queue_ids_smoke_swap2.py --compare). Worker ABI {WORKER_ABI}.")
	return {"name": f"{NAME}-{tag}", "description": desc,
		"config": {"template": template, "params": params}, "experiments": Q.EXPS}


def flows(db) -> list[tuple[int, str, str]]:
	return db.execute("select id, name, status from flows where name like ? order by id", (f"{NAME}-%",)).fetchall()


def compare(db) -> None:
	fl = {n.rsplit("-", 1)[1]: (i, s) for i, n, s in flows(db)}
	assert set(fl) == {"cacheoff", "cacheon"} and all(s == "completed" for _, s in fl.values()), fl
	rows = {}
	for tag, (fid, _) in fl.items():
		rows[tag] = {
			"iters": db.execute("""select e.phase_type, i.iteration_num, i.best_ce, i.best_f1, i.best_fpr, i.elapsed_secs
				from iterations i join experiments e on e.id = i.experiment_id where e.flow_id=?
				order by e.sequence_order, i.iteration_num""", (fid,)).fetchall(),
			"tests": db.execute("""select e.phase_type, t.test_point, t.genome_type, t.genome_hash, t.threshold_metadata
				from test_summaries t join experiments e on e.id = t.experiment_id where t.flow_id=?
				order by e.sequence_order, t.test_point, t.genome_type""", (fid,)).fetchall()}
	a, b = rows["cacheoff"], rows["cacheon"]
	same_iters = [r[:5] for r in a["iters"]] == [r[:5] for r in b["iters"]]
	same_tests = a["tests"] == b["tests"]
	print(f"iterations: {len(a['iters'])} vs {len(b['iters'])} -> {'BIT-IDENTICAL' if same_iters else 'DIFFER'}")
	print(f"test_summaries: {len(a['tests'])} vs {len(b['tests'])} -> {'BIT-IDENTICAL' if same_tests else 'DIFFER'}")
	for tag in ("cacheoff", "cacheon"):
		ga = [r[5] for r in rows[tag]["iters"] if r[0] == "ga_neurons" and r[5] is not None]
		print(f"{tag}: GA Neurons {len(ga)} gens, mean {sum(ga) / max(1, len(ga)):.1f} s/gen (gen 1 {ga[0] if ga else '-'} s)")


def main(mode: str) -> None:
	db = sqlite3.connect(Q.DB, uri=True)
	if mode == "compare":
		compare(db)
		return
	planned = [body(db, False), body(db, True)]
	if mode == "dry-run":
		for b in planned:
			print(b["name"], diff(source(db)[0], b["config"]["params"]))
		return
	import ram_accelerator
	if int(ram_accelerator.ABI_VERSION) != WORKER_ABI:
		raise SystemExit(f"installed worker ABI {ram_accelerator.ABI_VERSION} != {WORKER_ABI}: smoke needs the new wheel")
	for b in planned:
		Q.check(b["name"], b["config"]["params"])
	P.queue(db, planned)


if __name__ == "__main__":
	ap = argparse.ArgumentParser()
	g = ap.add_mutually_exclusive_group(required=True)
	g.add_argument("--dry-run", action="store_true")
	g.add_argument("--queue", action="store_true")
	g.add_argument("--compare", action="store_true")
	a = ap.parse_args()
	main("dry-run" if a.dry_run else "queue" if a.queue else "compare")
