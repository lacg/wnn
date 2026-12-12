"""
Create a single-genome evaluation flow for CIC-IoT-2023 (full 46M dataset).

POSTs to the dashboard API to create a flow with one Grid Search experiment
containing exactly one (neurons, bits) point and no GA refinement. This is
the workhorse for the 46M Pareto sweep — call it once per (n, b, seed) combo.

Usage:
    python scripts/create_46M_eval_flow.py --neurons 200 --bits 4 --seed 42
    python scripts/create_46M_eval_flow.py --neurons 5 --bits 4 --seed 1 --name CV1

Optional --dataset flag lets you target the 1.3M subsample instead for
quick smoke tests:
    python scripts/create_46M_eval_flow.py --neurons 5 --bits 4 --seed 1 --dataset ciciot2023
"""

import argparse
import sys
import urllib.error
import urllib.request
from wnn.dashboard_api.dashboard_yaml import DashboardYaml
from wnn.io import research_yaml as ry


def build_flow_request(name: str, description: str, neurons: int, bits: int,
                       seed: int, dataset: str, thermometer_bits: int = 8) -> dict:
	"""Build the POST body for a TRULY single-genome 46M evaluation flow.

	Two critical settings to make this a real "1 genome" eval (not 55):
	1. Explicit single-element grids (neurons_grid=[N], bits_grid=[B])
	   bypass the worker's auto-grid expansion which turns min=max=200
	   into the bounds list [200, 200] and then expands to a 2x2 grid of
	   duplicates.
	2. population_size=1 prevents the grid_search phase from expanding
	   each cell into a 14-genome population for fitness ranking.

	The thermometer_bits parameter controls the input encoding width (8/16/32/64).
	Default is 8-bit for backward compatibility with the original sweep.

	Result: exactly 1 genome trained, 1 set of metrics reported.
	"""
	return {
		"name": name,
		"description": description,
		"config": {
			"template": "ids-binary-2-phase",
			"params": {
				# Dataset
				"ids_dataset": dataset,
				"ids_split": "random",
				"ids_n_bits": thermometer_bits,
				"ids_feature_selection": "top20",
				"ids_classification": "binary",

				# True single-point grid: explicit single-element lists
				# (these take precedence over min/max which would otherwise
				# auto-expand to a duplicated [N, N] / [B, B] grid)
				"neurons_grid": [neurons],
				"bits_grid": [bits],
				"min_neurons": neurons,
				"max_neurons": neurons,
				"min_bits": bits,
				"max_bits": bits,

				# Architecture
				"architecture_type": "ids",
				"ids_single_cluster": True,

				# Training
				"balance_classes": True,
				"neuron_sample_rate": 0.25,
				"context_size": 4,

				# K-fold within 80% train, 20% held-out for final report
				"ids_k_folds": 5,
				"ids_kfold_per_gen": 5,
				"ids_num_parts": 5,
				"ids_val_fraction": 0.25,

				# Balanced fitness weights (same as PUB50)
				"fitness_calculator": "harmonic_rank",
				"fitness_weight_ce": 0.1,
				"fitness_weight_f1": 0.35,
				"fitness_weight_fpr": 0.35,
				"fitness_weight_acc": 0.2,

				# Threshold sweep settings
				"threshold_start": 0,
				"threshold_step": 1,

				# Single-genome: pop_size=1 disables population expansion.
				# ga_generations=1 keeps GA infrastructure happy without iterating.
				"ga_generations": 1,
				"population_size": 1,
				"neighbors_per_iter": 1,
				"patience": 5,
				"fitness_percentile": 1.0,
				"cluster_crossover_ratio": 0.5,
				"assortative_mating_ratio": 0.85,
				"pool_shuffle_ratio": 0.8,
				"phase_order": "neurons_first",
				"adaptation_iterations": 1,
				"min_accuracy_floor": 0,

				# Reproducibility
				"seed": seed,
			},
		},
		# Only Grid Search — no GA Neurons phase. The single-point grid acts as a
		# direct train/eval of the requested (neurons, bits) configuration.
		"experiments": [
			{
				"name": "Grid Search (1 point)",
				"phase_type": "grid_search",
				"experiment_type": "grid_search",
			},
		],
	}


def post_flow(url: str, body: dict) -> dict:
	"""POST the flow to the dashboard API and return the response."""
	data = DashboardYaml.encode(body)
	req = urllib.request.Request(
		url,
		data=data,
		headers=DashboardYaml.HEADERS,
		method="POST",
	)
	# Dashboard uses a self-signed cert; disable verification for localhost.
	import ssl
	ctx = ssl.create_default_context()
	ctx.check_hostname = False
	ctx.verify_mode = ssl.CERT_NONE
	try:
		with urllib.request.urlopen(req, context=ctx) as resp:
			return ry.loads(resp.read().decode("utf-8"))
	except urllib.error.HTTPError as e:
		print(f"ERROR: HTTP {e.code} {e.reason}", file=sys.stderr)
		print(e.read().decode("utf-8"), file=sys.stderr)
		sys.exit(1)


def main():
	parser = argparse.ArgumentParser(description="Create a single-genome 46M eval flow")
	parser.add_argument("--neurons", type=int, required=True, help="Number of neurons")
	parser.add_argument("--bits", type=int, required=True, help="Bits per neuron address")
	parser.add_argument("--seed", type=int, default=42, help="Random seed (for reproducibility)")
	parser.add_argument("--dataset", default="ciciot2023_full",
		choices=["ciciot2023", "ciciot2023_full"],
		help="ciciot2023 = 1.3M subsample, ciciot2023_full = 46M (default)")
	parser.add_argument("--name", default=None,
		help="Custom flow name suffix (default: auto-generated)")
	parser.add_argument("--thermometer-bits", type=int, default=8,
		help="Thermometer encoding width per feature (default: 8)")
	parser.add_argument("--api-url", default="https://localhost:3000/api/flows",
		help="Dashboard API URL (default: https://localhost:3000/api/flows)")
	args = parser.parse_args()

	# Auto-generate name if not provided
	dataset_label = "46M" if args.dataset == "ciciot2023_full" else "1p3M"
	suffix = f"-{args.name}" if args.name else ""
	# Include thermometer width in name only if non-default
	thermo_label = f"-t{args.thermometer_bits}b" if args.thermometer_bits != 8 else ""
	name = f"EVAL46M-{dataset_label}-{args.neurons}n{args.bits}b{thermo_label}-s{args.seed}{suffix}"

	description = (
		f"Single-genome evaluation: {args.neurons}n × {args.bits}b on "
		f"{args.dataset} (seed={args.seed}, {args.thermometer_bits}b thermometer). "
		f"Grid Search with 1 point, no GA. "
		f"Memory footprint: {args.neurons * (1 << args.bits) * 2 // 8} bytes."
	)

	body = build_flow_request(
		name=name,
		description=description,
		neurons=args.neurons,
		bits=args.bits,
		seed=args.seed,
		dataset=args.dataset,
		thermometer_bits=args.thermometer_bits,
	)

	print(f"Creating flow: {name}")
	print(f"  Memory: {args.neurons * (1 << args.bits) * 2 // 8} bytes")
	print(f"  Dataset: {args.dataset}")
	print(f"  POST {args.api_url}")
	resp = post_flow(args.api_url, body)
	flow_id = resp.get("id", "?")
	print(f"\n✓ Created flow {flow_id}: {name}")
	print(f"  View at: https://localhost:3000/flows/{flow_id}")


if __name__ == "__main__":
	main()
