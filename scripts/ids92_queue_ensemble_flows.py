"""IDS-92 ensemble flow bodies (prereg docs/ids92_seed_ensemble_prereg.md §2-§3, FROZEN d350ab68).

	E1      AB members 7675 7677 7679 7681 7683 (r20421-25)   primary (§5 reading)
	GW1     GW members 7669 7670 7671 7672 7673 (r20421-25)   information only (§9.2)

Body = the first member's params VERBATIM minus ids_graft_* (search-only), plus ensemble_member_flows and
ensemble_combine = mean_score; ONE experiment {"phase_type": "ensemble"} posted as experiment_type
grid_search until the dashboard is rebuilt with ExperimentType::Ensemble (docs/ids90_ensemble_deploy.md).

Dry run by default: every body is validated with the worker's own code, read-only:
	- KNOWN_PARAMS (every key registered),
	- EnsembleSettings.check_phase (the refusals the worker applies at ingestion),
	- EnsembleMemberLoader.select (members completed, one recipe over seeds, one member per seed,
	  final best_f1 row with margin_val_cal, genome found in its checkpoint) - the same call the worker makes.
--post: POST /api/flows, PATCH {"status": "queued"}, then COUNT(experiments) == 1, status queued and the
stored params == the body (read-only DB). Skips a name already posted (any status but cancelled).

	python scripts/ids92_queue_ensemble_flows.py                     # dry run, E1 + GW1
	python scripts/ids92_queue_ensemble_flows.py --post              # after the deploy (worker has the phase)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ids91_queue_e500_graft_flows import flow_row, post_and_queue  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

API_BASE = "https://localhost:3000"
CHECKPOINTS = Path("/Users/lacg/wnn/checkpoints")
GRAFT_PREFIX = "ids_graft_"
SETS = {
	"E1": ("AB", (7675, 7677, 7679, 7681, 7683)),
	"GW1": ("GW", (7669, 7670, 7671, 7672, 7673)),
}
ENSEMBLE_EXP = {"name": "Ensemble (fixed-rule, every subset)", "phase_type": "ensemble", "experiment_type": "grid_search"}


def set_body(tag: str) -> dict:
	arm, members = SETS[tag]
	_, _, template, params = flow_row(members[0])
	p = {k: v for k, v in params.items() if not k.startswith(GRAFT_PREFIX)}
	p["ensemble_member_flows"] = list(members)
	p["ensemble_combine"] = "mean_score"
	name = f"IDS92-{tag}-{arm}x{len(members)}-unswr-r20421-25-ens{'-'.join(str(m) for m in members)}"
	return {"name": name, "config": {"template": template, "params": p}, "experiments": [ENSEMBLE_EXP]}


def validate(b: dict) -> str:
	from wnn.ram.experiments.dashboard_client import DashboardClient, DashboardClientConfig
	from wnn.ram.experiments.ensemble_member_loader import EnsembleMemberLoader
	from wnn.ram.experiments.ensemble_settings import EnsembleSettings
	from wnn.ram.experiments.params import KNOWN_PARAMS
	params = b["config"]["params"]
	unknown = sorted(k for k in params if k not in KNOWN_PARAMS)
	if unknown:
		raise ValueError(f"UNKNOWN PARAMS {unknown}")
	s = EnsembleSettings.check_phase(params, [e["phase_type"] for e in b["experiments"]])
	client = DashboardClient(DashboardClientConfig(base_url=API_BASE, verify_ssl=False), logger=lambda m: None)
	members = EnsembleMemberLoader(client, CHECKPOINTS, lambda m: None).select(s, params)
	desc = ", ".join(f"{m.flow_id}/s{m.seed}/{m.phase_type}/{m.genome_hash[:10]}" for m in members)
	return f"OK  {b['name']}: experiments=1 members [{desc}] combine={s.combine} (KNOWN_PARAMS, check_phase, member loader)"


def main() -> None:
	ap = argparse.ArgumentParser()
	ap.add_argument("--post", action="store_true")
	ap.add_argument("--quiet", action="store_true", help="validation lines only, no bodies")
	a = ap.parse_args()
	bodies = [set_body(t) for t in SETS]
	results = [validate(b) for b in bodies]  # every body validated before anything is posted
	for b, v in zip(bodies, results):
		if not a.quiet:
			print(ry.dumps(b))
		print(v)
		if a.post:
			post_and_queue(b)
	print(f"\n{len(bodies)} bodies, {len(results)} validated, {'POSTED + queued' if a.post else 'DRY RUN (nothing posted)'}")


if __name__ == "__main__":
	main()
