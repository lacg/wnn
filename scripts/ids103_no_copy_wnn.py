"""IDS-103: the no-copy score of stored WNN runs, after the fact. No flow and no database row is touched.

Per flow: the reported network (final best_f1 of the last phase) is retrained as the worker does and its TEST rows are
predicted at the STORED margin_val_cal threshold. On all rows these predictions must give the stored result exactly,
count for count; then they are scored on the rows with no copy in TRAIN. Two-cluster binary flows on a split with VAL
only. Per-row predictions are kept on the WD drive, so another row selection needs no retraining.
CPU by default (WNN_NO_METAL=1). CPU and Metal scores can differ in the last float32 digit (IDS-93); if that moves a row
across the threshold the flow is refused: rerun it with --gpu. The paper split is refused without --final-runs.

  RAYON_NUM_THREADS=4 nice -n 15 python scripts/ids103_no_copy_wnn.py 7669 7747 7772 --out docs/ids103/no_copy_wnn_random_3way.yaml
"""

import argparse
import gc
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from ids57_abi_equivalence import apply_production_env
from wnn.io import research_yaml as ry
from wnn.ids.no_copy_mask_store import NoCopyMaskStore
from wnn.ids.no_copy_score import main_and_no_copy
from wnn.ids.paper_split import PAPER_SPLIT, is_three_way

API_BASE = "https://localhost:3000"
CHECKPOINTS = Path("/Users/lacg/wnn/checkpoints")
PREDICTIONS = Path("/Volumes/20260401-WDBlack-SN850X-2TB/wnn/ids_no_copy/predictions")
MODE = "margin_val_cal"


class MainScoreDiffers(Exception):
	"""The retrained network does not give the stored result, so its no-copy score would not belong to it."""


def log(message: str) -> None:
	print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def check_scope(params: dict, final_runs: bool) -> None:
	split = params.get("ids_split", "standard")
	if split == PAPER_SPLIT and not final_runs:
		raise SystemExit(f"{PAPER_SPLIT} is for the final runs only; pass --final-runs once they are frozen")
	if not is_three_way(split) or params.get("ids_classification", "binary") != "binary" or params.get("ids_single_cluster", False):
		raise SystemExit("only two-cluster binary flows on a split with VAL (margin_val_cal threshold)")


def load_member(flow_id: int, final_runs: bool):
	"""The flow's reported network, its stored modes and its params (dashboard GETs and the checkpoint file)."""
	from wnn.ram.experiments.dashboard_client import DashboardClient, DashboardClientConfig
	from wnn.ram.experiments.ensemble_member_loader import EnsembleMemberLoader
	client = DashboardClient(DashboardClientConfig(base_url=API_BASE, verify_ssl=False), logger=lambda m: None)
	params = client.get_flow(flow_id)["config"]["params"]
	check_scope(params, final_runs)
	return EnsembleMemberLoader(client, CHECKPOINTS, log).load(flow_id, params)


def build_evaluator(params: dict) -> tuple:
	"""(dataset, the worker's test evaluator). The search's own parts (K-fold copies, graft, prior) are not built."""
	from wnn.ram.experiments.IdsEvaluatorFactory import IdsEvaluatorFactory
	from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings
	apply_production_env(params)
	settings = IdsEvaluatorSettings.from_params(params)
	factory = IdsEvaluatorFactory(log)
	dataset = factory.load(settings)
	return dataset, factory._test(dataset, settings, None)


def stored_threshold_predictions(member, evaluator) -> tuple:
	"""(TEST predictions of the retrained network at the stored threshold, TEST labels)."""
	from wnn.accel import require_accel
	scores, _train, _val, labels, _y_train, _y_val = evaluator.score_multiclass_sets(member.genome)
	tau = member.stored_modes[MODE]["tau"]
	predictions = require_accel().multiclass_margin_predictions(np.asarray(scores).ravel().tolist(), 2, tau, 0)
	return np.asarray(predictions, dtype=np.uint8), np.asarray(labels)


def check_main(member, main: dict) -> None:
	"""The whole-TEST score of these predictions is the stored result, exactly."""
	stored = member.stored_modes[MODE]
	want = {"f1": 100 * stored["macro_f1"], "fpr": 100 * stored["benign_fpr"], "acc": 100 * stored["acc"],
		"cm": [int(c) for row in stored["confusion"] for c in row]}
	bad = {k: (main[k], v) for k, v in want.items() if main[k] != v}
	if bad:
		raise MainScoreDiffers(f"flow {member.flow_id}: main score differs from the stored result {bad}; on the CPU, retry with --gpu")


def same_code_rows(dataset, keep: np.ndarray, labels: np.ndarray) -> dict:
	"""No-copy TEST rows whose ENCODED bits still equal a TRAIN row's (disclosure only; not part of the rule)."""
	as_rows = lambda x: np.ascontiguousarray(x).view(f"V{x.shape[1]}").ravel()
	train = np.unique(as_rows(dataset.X_train.as_packed_uint8()))
	test = as_rows(dataset.X_test.as_packed_uint8())
	at = np.minimum(np.searchsorted(train, test), len(train) - 1)
	hit = (train[at] == test) & keep
	return {"benign": int((hit & (labels == 0)).sum()), "attack": int((hit & (labels == 1)).sum())}


def score_flow(flow_id: int, final_runs: bool) -> dict:
	member = load_member(flow_id, final_runs)
	params = member.params
	dataset, evaluator = build_evaluator(params)
	mask = NoCopyMaskStore().get(params["ids_dataset"], params["ids_split"], list(dataset.feature_names))
	predictions, labels = stored_threshold_predictions(member, evaluator)
	scores = main_and_no_copy(predictions, labels, mask)
	check_main(member, scores["main"])
	PREDICTIONS.mkdir(parents=True, exist_ok=True)
	np.savez_compressed(PREDICTIONS / f"flow_{flow_id}_{member.genome_hash}.npz", predictions=predictions, labels=labels.astype(np.uint8))
	return {"model": "wnn", "flow": flow_id, "seed": member.seed, "dataset": params["ids_dataset"], "split": params["ids_split"],
		"phase": member.phase_type, "genome_hash": member.genome_hash, "mask": mask.info["key"], **scores,
		"no_copy_rows_with_a_train_code": same_code_rows(dataset, mask.keep, labels)}


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("flows", type=int, nargs="+")
	ap.add_argument("--out", type=Path, required=True, help="YAML stream; one record per flow is appended")
	ap.add_argument("--final-runs", action="store_true", help="allow the paper split")
	ap.add_argument("--gpu", action="store_true", help="train and score on Metal, as the worker does")
	a = ap.parse_args()
	if not a.gpu:
		os.environ["WNN_NO_METAL"] = "1"
	refused = []
	for flow_id in a.flows:
		try:
			record = score_flow(flow_id, a.final_runs)
			ry.append_record(a.out, record)
			log(ry.dumps_line(record))
		except MainScoreDiffers as e:
			log(f"REFUSED {e}")
			refused.append(flow_id)
		gc.collect()
	if refused:
		raise SystemExit(f"not scored: {refused}")


if __name__ == "__main__":
	main()
