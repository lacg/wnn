#!/usr/bin/env python3
"""
Backfill best_genomes leaderboard from existing test_summaries.

Reads test_summaries with test_point='final', finds the genome each summary
names (by recomputed genome hash) in the experiment's checkpoint files, and
submits it to the best_genomes leaderboard via the dashboard API — one entry
per threshold mode, exactly the payload the worker sends at the end of an
experiment (experiment.py, "Submit to best genomes leaderboard").

Use it to recover uploads the worker lost (e.g. the 2 MiB body-limit 413s of
Nov 2026). Idempotent — the best_genomes UNIQUE constraint prevents duplicates
on re-run, and an existing genomes row is reused by (experiment_id, config_hash).

Usage:
	python scripts/backfill_best_genomes.py --experiment-ids 17154,17155 [--dry-run]
	python scripts/backfill_best_genomes.py            # every experiment (slow)
"""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from wnn.dashboard_api.dashboard_yaml import DashboardYaml
from wnn.io import research_yaml as ry

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METRIC_BY_GENOME_TYPE = {
	"best_ce": "ce",
	"best_acc": "accuracy",
	"best_f1": "f1_macro",
	"best_fpr": "fpr",
	"best_fitness": "fitness",
}


def main():
	args = _parse_args()
	from wnn.ram.experiments.dashboard_client import DashboardClient, DashboardClientConfig

	client = DashboardClient(DashboardClientConfig(
		base_url=args.dashboard_url,
		verify_ssl=not args.no_ssl_verify,
	))
	if not client.ping():
		print(f"Error: Cannot reach dashboard at {args.dashboard_url}")
		sys.exit(1)

	experiments = _load_experiments(client, args.experiment_ids)
	counts = {"submitted": 0, "skipped": 0, "failed": 0, "missing_genome": 0}
	categories_seen = set()
	for exp in experiments:
		_backfill_experiment(client, exp, args, counts, categories_seen)

	print("\nBackfill complete:")
	for k, v in counts.items():
		print(f"  {k:15s} {v}")
	if args.recalculate and not args.dry_run and categories_seen:
		_recalculate(client, categories_seen)


def _parse_args():
	parser = argparse.ArgumentParser(description="Backfill best genomes from existing experiments")
	parser.add_argument("--dashboard-url", default="https://localhost:3000")
	parser.add_argument("--no-ssl-verify", action="store_true")
	parser.add_argument("--dry-run", action="store_true", help="Print what would be submitted")
	parser.add_argument("--experiment-ids", default="", help="Comma-separated experiment ids (default: all)")
	parser.add_argument("--genome-types", default="", help="Comma-separated genome types (default: all)")
	# OFF by default: /api/best-genomes/recalculate DELETES every entry ranked past
	# max_entries (150) in the category. The worker never calls it; neither should a backfill.
	parser.add_argument("--recalculate", action="store_true", help="Re-rank (and PRUNE past 150) touched categories")
	return parser.parse_args()


def _load_experiments(client, experiment_ids: str) -> list[dict]:
	if not experiment_ids:
		return client._request("GET", "/api/experiments") or []
	ids = [int(x) for x in experiment_ids.split(",") if x.strip()]
	return [client._request("GET", f"/api/experiments/{i}") for i in ids]


def _backfill_experiment(client, exp: dict, args, counts: dict, categories_seen: set):
	exp_id = exp["id"]
	summaries = client._request("GET", f"/api/experiments/{exp_id}/summaries") or []
	finals = [s for s in summaries if s.get("test_point") == "final"]
	if args.genome_types:
		wanted = set(args.genome_types.split(","))
		finals = [s for s in finals if s.get("genome_type") in wanted]
	if not finals:
		return
	genomes_by_hash = _checkpoint_genomes(client, exp_id)
	stage = _stage_for(exp.get("name", ""))
	for summary in finals:
		genome = genomes_by_hash.get(summary.get("genome_hash", ""))
		if genome is None:
			print(f"  exp {exp_id} {summary['genome_type']}: genome {summary.get('genome_hash')} NOT in checkpoints")
			counts["missing_genome"] += 1
			continue
		payloads = _build_submissions(summary, genome, exp_id, stage)
		_submit(client, exp_id, summary, payloads, args.dry_run, counts, categories_seen)


def _stage_for(exp_name: str) -> str:
	if exp_name.startswith("S1:") or exp_name.startswith("S1 "):
		return "stage_1"
	if exp_name.startswith("S2:") or exp_name.startswith("S2 "):
		return "stage_2"
	return "stage_0"


def _checkpoint_genomes(client, exp_id: int) -> dict[str, dict]:
	"""Every genome found in the experiment's checkpoints, keyed by genome hash."""
	ckpts = client._request("GET", "/api/checkpoints", params={"experiment_id": exp_id}) or []
	found = {}
	for ckpt in ckpts:
		data = _read_checkpoint(ckpt.get("file_path", ""))
		for genome in _candidate_genomes(data):
			found.setdefault(genome_hash(genome), genome)
	return found


def _read_checkpoint(file_path: str) -> dict:
	path = Path(file_path)
	if not path.is_absolute():
		path = PROJECT_ROOT / path
	if not path.exists() or not path.name.endswith(".json.gz") and path.suffix != ".json":
		return {}
	opener = gzip.open if path.suffix == ".gz" else open
	with opener(path, "rt", encoding="utf-8") as f:
		return json.load(f)


def _candidate_genomes(data: dict):
	for key in ("best_ce_genome", "best_acc_genome", "best_f1_genome", "best_fpr_genome", "best_fitness_genome"):
		if isinstance(data.get(key), dict):
			yield data[key]
	phase = data.get("phase_result", {})
	if isinstance(phase.get("best_genome"), dict):
		yield phase["best_genome"]
	for g in phase.get("final_population", []):
		if isinstance(g, dict) and "bits_per_neuron" in g:
			yield g
	if isinstance(data.get("final", {}).get("genome"), dict):
		yield data["final"]["genome"]


def genome_hash(genome: dict) -> str:
	"""Same as Experiment._compute_genome_hash."""
	parts = [
		",".join(str(b) for b in genome["bits_per_neuron"]),
		",".join(str(n) for n in genome["neurons_per_cluster"]),
	]
	if genome.get("connections") is not None:
		parts.append(",".join(str(c) for c in genome["connections"]))
	return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def _build_submissions(summary: dict, genome: dict, exp_id: int, stage: str) -> list[dict]:
	"""Mirror the worker's per-threshold-mode leaderboard payload (incl. its quality gate)."""
	task_type = "ids" if summary.get("f1_macro") is not None else "lm"
	base = _base_genome_data(summary["genome_hash"], genome, task_type)
	common = {
		"task_type": task_type, "stage": stage,
		"metric": METRIC_BY_GENOME_TYPE.get(summary["genome_type"], "ce"),
		"genome_hash": summary["genome_hash"], "ce": summary.get("ce"),
		"flow_id": summary.get("flow_id"), "experiment_id": exp_id,
	}
	meta = summary.get("threshold_metadata") or {}
	if isinstance(meta, str):
		meta = ry.loads(meta)
	modes = {k: v for k, v in meta.items() if isinstance(v, dict) and "f1" in v}
	if not modes:
		modes = {"train_cal": {"acc": summary.get("accuracy"), "f1": summary.get("f1_macro"), "fpr": summary.get("fpr")}}
	subs = [{
		**common,
		"accuracy": m.get("acc", summary.get("accuracy")), "f1_macro": m.get("f1"), "fpr": m.get("fpr"),
		"genome_data": {**base, "threshold_mode": mode},
	} for mode, m in modes.items()]
	return [s for s in subs if task_type != "ids" or _passes_ids_gate(s)]


def _base_genome_data(ghash: str, genome: dict, task_type: str) -> dict:
	data = {
		"config_hash": ghash[:16],
		"tiers_json": ry.dumps({
			"bits_per_neuron": list(genome["bits_per_neuron"]),
			"neurons_per_cluster": list(genome["neurons_per_cluster"]),
			"threshold": float(genome.get("threshold", 0.5)),
		}),
		"total_clusters": len(genome["neurons_per_cluster"]),
		"total_neurons": sum(genome["neurons_per_cluster"]),
		"architecture_type": task_type,
	}
	if genome.get("connections") is not None:
		data["connections_json"] = ",".join(str(c) for c in genome["connections"])
	return data


def _passes_ids_gate(s: dict) -> bool:
	return (
		(s.get("f1_macro") is not None and s["f1_macro"] >= 0.87)
		or (s.get("accuracy") is not None and s["accuracy"] >= 0.87)
		or (s.get("fpr") is not None and s["fpr"] <= 0.12)
	)


def _submit(client, exp_id, summary, payloads, dry_run, counts, categories_seen):
	tag = f"exp {exp_id} {summary['genome_type']:12s} {summary['genome_hash']}"
	if not payloads:
		print(f"  {tag}: no mode passes the IDS quality gate — nothing to submit")
		counts["skipped"] += 1
		return
	size_mib = len(DashboardYaml.encode({"genomes": payloads})) / 2**20
	categories_seen.add((payloads[0]["task_type"], payloads[0]["stage"], payloads[0]["metric"]))
	if dry_run:
		print(f"  {tag}: would submit {len(payloads)} modes ({size_mib:.2f} MiB)")
		counts["submitted"] += 1
		return
	try:
		result = client.submit_best_genomes(payloads)
		acc, rej = result.get("accepted", []), result.get("rejected", [])
		print(f"  {tag}: {len(acc)} accepted, {len(rej)} rejected ({size_mib:.2f} MiB)")
		counts["submitted" if acc else "skipped"] += 1
	except Exception as e:
		print(f"  {tag}: ERROR {e}")
		counts["failed"] += 1


def _recalculate(client, categories_seen: set):
	print(f"\nRecalculating rankings for {len(categories_seen)} categories...")
	for task_type, stage, metric in sorted(categories_seen):
		try:
			result = client.recalculate_best_genomes(task_type, stage, metric)
			print(f"  {task_type}/{stage}/{metric}: {result.get('ranked', 0)} ranked")
		except Exception as e:
			print(f"  Error recalculating {task_type}/{stage}/{metric}: {e}")


if __name__ == "__main__":
	main()
