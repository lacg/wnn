"""IDS-94 pre-TEST checks G-id, D and P (READ-ONLY, TRAIN 5-fold CV only; prereg §4.4).

The FULL in-flow graft procedure on a completed unswt E host's GA winners (every source the graft phase
grafts), VAL dropped, TEST replaced by two TRAIN rows, nothing written to the DB (the IDS-86/87/89 harness),
with the body that scripts/ids94_queue_flows.py posts:

	--arm G     the IDS-87b G body -> must reproduce the stored 7656 / 7659 / 7662 graft provenance exactly
	            (every source's pick + whole candidate table at float equality + refit pool hashes): check G-id
	--arm ABt / At  the IDS-94 bodies: picks per source, CV of the pick and of G's pick in the arm's own table,
	            and SUBSET IDENTITY vs the stored G table (At: every G row; ABt: G rows with q_T = 0): check D.
	            Quota availability per fold (ABt) and per-fold source sizes: check P.

	PYTHONPATH=src wnn/bin/python scripts/ids94_graft_dry_run.py --flow 7600 --arm G
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids86_graft_dry_run import CHECKPOINTS, DB_URI, ReadOnlyDashboard, production_env, report, train_only  # noqa: E402
from ids87_graft_dry_run import calculator_config  # noqa: E402
from ids94_queue_flows import FLOWN_G, arm_body, flow_row  # noqa: E402
from wnn.io import research_yaml as ry
from wnn.io.canonical_key import canonical_key_text

PINS = {"S": "1efdca4ec066a2ec", "T": "8d8b8faba01c8438", "U": "8f03f3d029351484"}


def stored_g(source: int) -> dict:
	import sqlite3
	with sqlite3.connect(DB_URI, uri=True) as c:
		raw = c.execute("select extra_metrics_json from experiments where flow_id=? and phase_type='graft'", (FLOWN_G[source],)).fetchone()[0]
	return json.loads(raw)["graft"]  # WNN-12 phase 2


def check_pools(prov: dict) -> bool:
	ok = True
	for n, p in prov["pools_all"].items():
		same = p["hash_with_anchors"] == PINS[n]
		print(f"  refit pool {n} {p['hash_with_anchors']} {'MATCH' if same else 'MISMATCH'}")
		ok &= same
	return ok


def g_identity(prov: dict, stored: dict) -> bool:
	ok = True
	for t, src in stored["sources"].items():
		mine = prov["sources"].get(t)
		same = mine is not None and mine["chosen"] == src["chosen"] and mine["table"] == src["table"]
		print(f"  {t:<13} stored {src['label']:<16} dry {mine['label'] if mine else '-':<16} {'IDENTICAL' if same else 'DIFFERS'}")
		ok &= same
	return ok


def subset_identity(prov: dict, stored: dict, arm: str) -> bool:
	"""The arm's fold-CV rows for G's candidates equal G's (At: all G rows the arm visited; ABt: q_T = 0)."""
	ok = True
	for t, src in stored["sources"].items():
		mine = {canonical_key_text(r["candidate"]): r for r in prov["sources"][t]["table"]}  # WNN-14: was json.dumps(r["candidate"], sort_keys=True)
		rows = [r for r in src["table"] if arm == "At" or r["candidate"]["qs"][1] == 0]
		hit = [(r, mine.get(canonical_key_text(r["candidate"]))) for r in rows]  # WNN-14: was json.dumps(r["candidate"], sort_keys=True)
		same = sum(1 for r, m in hit if m is not None and m["metrics"] == r["metrics"] and m["per_fold"] == r["per_fold"])
		seen = sum(1 for _, m in hit if m is not None)
		g_pick = next((m for r, m in hit if r["winner"]), None)
		pick = next(r for r in prov["sources"][t]["table"] if r["winner"])
		gcv = f"{g_pick['metrics']['f1'] * 100:.3f}" if g_pick else "not visited"
		print(f"  {t:<13} pick {prov['sources'][t]['label']:<22} CV F1 {pick['metrics']['f1'] * 100:.3f} FPR {pick['metrics']['fpr'] * 100:.3f} | "
			f"G pick {src['label']:<10} CV F1 in this table {gcv} | subset {same}/{seen} identical ({len(rows) - seen} G rows not visited)")
		ok &= same == seen
	return ok


def run(params: dict, source: int):
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	from wnn.ram.experiments.experiment import Experiment
	from wnn.ram.experiments.graft_source_loader import GraftSourceLoader
	from wnn.ram.strategies.connectivity.graft_strategy import GraftStrategy
	production_env(params)
	src = GraftSourceLoader(ReadOnlyDashboard(DB_URI), CHECKPOINTS, print).load(source, params)
	s = IdsEvaluatorSettings.from_params(params)
	factory = IdsEvaluatorFactory(log=print)
	dataset = train_only(factory.load(s))
	opt = factory._optimizer(dataset, s)
	graft, selector = factory.focused_graft(dataset, s)
	opt.set_focused_graft(graft, selector, s.graft)
	cfg = calculator_config(params)
	exp = Experiment(cfg, opt, print)
	exp.graft_paired_hashes = src.paired_hashes
	calc = exp._fitness_calculator(cfg, exp._resolve_ce_anchor(cfg))
	sources = exp._graft_sources(src.population, src.metrics, calc)
	return GraftStrategy(opt, calc, s.graft, print, lambda p, e: [], None, None).graft_sources(sources), s


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--flow", type=int, required=True, choices=sorted(FLOWN_G))
	ap.add_argument("--arm", required=True, choices=("G", "ABt", "At"))
	ap.add_argument("--out-dir", default="/Users/lacg/wnn/logs/ids/ids94")
	a = ap.parse_args()
	t0 = time.time()
	params = arm_body(a.arm, a.flow)["config"]["params"]
	result, s = run(params, a.flow)
	prov = ry.loads(ry.dumps(result.provenance))  # the stored form (lists, string keys)
	print(f"\n=== IDS-94 dry run: source {a.flow} arm {a.arm}, settings {s.graft.to_dict()} ===")
	report(result, time.time() - t0)
	out = ry.dump(prov, Path(a.out_dir) / f"dry_{a.arm}_{a.flow}.yaml")
	print(f"provenance -> {out}")
	quota = {k: v for k, v in prov.items() if "quota" in k}
	if quota:
		print(f"quota availability: {ry.dumps_line(quota)[:600]}")
	stored = stored_g(a.flow)
	print(f"\n--- checks vs stored G flow {FLOWN_G[a.flow]} ---")
	ok = check_pools(prov)
	if a.arm == "G":
		ok &= g_identity(prov, stored)
		print(f"CHECK G-id ({a.flow} vs {FLOWN_G[a.flow]}): {'PASS' if ok else 'FAIL'}")
	else:
		ok &= subset_identity(prov, stored, a.arm)
		print(f"CHECK D/P ({a.arm} on {a.flow}): {'PASS' if ok else 'FAIL'}")
	print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
	main()
