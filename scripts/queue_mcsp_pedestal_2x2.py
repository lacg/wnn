"""Queue the MCSP pedestal cohort — docs/MCST_PEDESTAL_2X2_SPEC.md.

FOUR arms x 5 seeds = 20 runs — the full 2x2.

A1B1 was briefly dropped on the reading that A1's bits (4-12) fall below
SPARSE_THRESHOLD=12 and would therefore be stored densely, where the coverage
flag cannot act. That was WRONG: the threshold governs the CLASSIC GroupMemory
path, while the live path is the marker path (Option B), whose GenomeExport sets
dense_exports=[] and marks EVERY group sparse regardless of bits — and
PATH2_FALLBACK has never fired in the worker log. A b=4 group is still read
through the sparse binary search, so ids_coverage_aware acts and the cell is
real. Corrected 28/08/2026.

  A0B0  logratio 34-50, cov=off  -> control; reproduces MCST tiered3 (6005-6009)
  A0B1  logratio 34-50, cov=ON   -> route B alone, in the sparse regime where it acts
  A1B0  constfill 4-14, cov=off  -> route A alone, density instead of read-side
  A1B1  constfill 4-14, cov=ON   -> BOTH routes; the interaction term

WHAT IS BEING TESTED: in QUAD an UNTOUCHED cell commits to WEAK_FALSE=0.25 while
a LEARNED rejection commits to FALSE=0.0, and the score is a mean over the
class's own neurons — so ignorance outranks knowledge and the emptiest class
wins argmax by abstention. UNSW Worms (97 train rows) absorbs 508x its fair
share of every misclassification; over-absorption vs train support is rho=-0.930
over ten classes. A attacks it at TRAIN time (size the space so it gets
populated), B at READ time (a miss stops voting).

PRE-REGISTERED PRIMARY READ-OUT — the MECHANISM, not the headline:
  1. Worms over-absorption per cell (A0B0 baseline ~460-530x)
  2. rho(train support, over-absorption) across the 10 classes (A0B0 ~ -0.93)
Secondary: macro-F1, benign FPR, accuracy, and the per-class recall table
(MANDATORY — QSR lesson: an aggregate win with recall losses is NOT "detects
better"). Expect B to trade macro-F1 for benign FPR: the n=1 BINARY probe
(6010 vs 6005) drained the sink 415x->10.1x but cost -2.28pp macro-F1 with
Worms TP 17->6, while gaining -5.82pp FPR. Expect A1 to risk accuracy outright:
it puts Exploits/Generic at 12 bits vs 44/45. If it does, THAT IS THE FINDING.
FALSIFIED IF: A1B0 leaves Worms over-absorption above ~100x — that would mean
evidence density is not what drives the sink.

CONFOUND: ids_coverage_aware drives GA fitness as well as decode (Luiz 28/08),
so deltas are "treatment + search trajectory", never the treatment alone.

SMOKE PROTOCOL: all three arms are new code paths (the logratio param, the
coverage flag, and the 4-14 band), so ONE seed of EACH arm is queued and the
other 12 are left pending.
"""
import sqlite3
import sys
import time

import requests
import urllib3
from wnn.dashboard_api.dashboard_yaml import DashboardYaml
from wnn.io import research_yaml as ry

urllib3.disable_warnings()

DASHBOARD = "https://localhost:3000"
DB_PATH = "/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db"
SOURCE = "MCST-unswt-quad-16b-hier-s20401-tiered3"
SEEDS = [20401, 20402, 20403, 20404, 20405]
SMOKE_SEED = 20401
HIER_EXPERIMENTS = [
	{"name": "S0: Grid Search (neurons x bits)", "experiment_type": "grid_search", "phase_type": "grid_search"},
	{"name": "S0: GA Neurons", "experiment_type": "ga", "phase_type": "ga_neurons"},
	{"name": "S1: Grid Search (neurons x bits)", "experiment_type": "grid_search", "phase_type": "grid_search"},
	{"name": "S1: GA Neurons", "experiment_type": "ga", "phase_type": "ga_neurons"},
]

ONLY_ARMS = {"a2b0", "a2b1"}   # set to None to queue every arm
ARMS = {
	"a0b0": {"ids_tier_bits_rule": "logratio", "ids_tier_bits_min": 34, "ids_tier_bits_max": 50,
	         "min_bits": 34, "max_bits": 50, "ids_coverage_aware": False},
	"a0b1": {"ids_tier_bits_rule": "logratio", "ids_tier_bits_min": 34, "ids_tier_bits_max": 50,
	         "min_bits": 34, "max_bits": 50, "ids_coverage_aware": True},
	"a1b0": {"ids_tier_bits_rule": "constant_fill", "ids_tier_bits_min": 4, "ids_tier_bits_max": 14,
	         "min_bits": 4, "max_bits": 14, "ids_coverage_aware": False},
	"a1b1": {"ids_tier_bits_rule": "constant_fill", "ids_tier_bits_min": 4, "ids_tier_bits_max": 14,
	         "min_bits": 4, "max_bits": 14, "ids_coverage_aware": True},
	# a2 = the RE-PICKED band (28/08/2026). a1's floor of 4 gave Worms 16
	# addresses for ~24 effective rows — 78% covered, so it stopped abstaining
	# and started firing on everything instead, and route B had no pedestal left
	# to act on. The floor moves to 7: Worms gets 128 buckets at 17% coverage,
	# the one regime where the pedestal EXISTS and there is still something to
	# discriminate with. Ceiling stays 14; Generic sits at 12 either way.
	"a2b0": {"ids_tier_bits_rule": "constant_fill", "ids_tier_bits_min": 7, "ids_tier_bits_max": 14,
	         "min_bits": 7, "max_bits": 14, "ids_coverage_aware": False},
	"a2b1": {"ids_tier_bits_rule": "constant_fill", "ids_tier_bits_min": 7, "ids_tier_bits_max": 14,
	         "min_bits": 7, "max_bits": 14, "ids_coverage_aware": True},
}
BLURB = {
	"a0b0": "CONTROL — reproduces MCST tiered3 sizing (legacy logratio rule, band 34-50), default scorer.",
	"a0b1": "ROUTE B — coverage-aware scorer in the sparse regime: a miss scores 0.0, not the 0.25 pedestal.",
	"a1b0": "ROUTE A — constant-fill sizing (band 4-14): give each class a space it can populate, so there are no untouched cells to score.",
	"a1b1": "BOTH ROUTES — constant-fill sizing AND the coverage-aware scorer. The interaction cell: sub-additive means the two are draining the same pedestal.",
	"a2b0": "ROUTE A, RE-PICKED BAND 7-14 — a1's floor of 4 over-generalised (Worms 16 addresses, 78% covered). Floor 7 keeps the pedestal in play at 17% coverage.",
	"a2b1": "BOTH ROUTES on the re-picked band 7-14 — the only cell where the pedestal exists AND there is enough address space to discriminate, so route B can actually act.",
}


def main() -> int:
	con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
	row = con.execute("SELECT config_json FROM flows WHERE name=?", (SOURCE,)).fetchone()
	existing = {r[0] for r in con.execute("SELECT name FROM flows WHERE name LIKE 'MCSP-%'")}
	con.close()
	if not row:
		print(f"REFUSED: source flow {SOURCE} not found")
		return 4
	cfg = ry.loads(row[0])

	plan = []
	for arm, overrides in ARMS.items():
		if ONLY_ARMS and arm not in ONLY_ARMS:
			continue
		for seed in SEEDS:
			p = dict(cfg["params"])
			p.update(overrides)
			p["seed"] = seed
			plan.append((arm, seed, f"MCSP-{arm}-unswt-16b-hier-s{seed}", p))

	if "--dry-run" in sys.argv:
		for arm, seed, name, p in plan:
			d = {k: p[k] for k in ARMS[arm]}
			print(f"  would create {name}  {d}")
		print(f"DRY RUN — {len(plan)} flows, nothing created.")
		return 0

	created = []
	for arm, seed, name, p in plan:
		if name in existing:
			print(f"  = exists {name}")
			continue
		body = {
			"name": name,
			"description": (f"MCSP pedestal cohort ({arm}). {BLURB[arm]} "
			                "Primary read-out is Worms over-absorption and rho(support, "
			                "over-absorption), NOT macro-F1. "
			                "See docs/MCST_PEDESTAL_2X2_SPEC.md."),
			"config": {"template": cfg.get("template", "ids-binary-2-phase"), "params": p},
			"experiments": HIER_EXPERIMENTS,
		}
		r = requests.post(f"{DASHBOARD}/api/flows", data=DashboardYaml.encode(body), headers=DashboardYaml.HEADERS, verify=False, timeout=60)
		if r.status_code not in (200, 201):
			print(f"  x FAILED {name} ({r.status_code}) {r.text[:200]}")
			return 2
		created.append((DashboardYaml.decode(r.content)["id"], arm, seed, name))
		print(f"  + {DashboardYaml.decode(r.content)['id']:>5}  {name}")
		time.sleep(0.2)

	for fid, arm, seed, name in created:
		if seed == SMOKE_SEED:
			requests.post(f"{DASHBOARD}/api/flows/{fid}/restart", data=DashboardYaml.encode({}), headers=DashboardYaml.HEADERS, verify=False, timeout=60)
			print(f"  -> queued SMOKE {fid} {name}  ({arm})")
		else:
			print(f"  . left pending {fid} {name}")

	con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
	bad = 0
	for fid, arm, seed, name in created:
		st, = con.execute("SELECT status FROM flows WHERE id=?", (fid,)).fetchone()
		ne, = con.execute("SELECT COUNT(*) FROM experiments WHERE flow_id=?", (fid,)).fetchone()
		q = ry.loads(con.execute("SELECT config_json FROM flows WHERE id=?", (fid,)).fetchone()[0])["params"]
		want = "queued" if seed == SMOKE_SEED else "pending"
		ok = ne == 4 and st in (want, "running") and all(q.get(k) == v for k, v in ARMS[arm].items())
		if not ok:
			print(f"  ! VERIFY FAILED {name}: status={st} exps={ne} "
			      f"params={ {k: q.get(k) for k in ARMS[arm]} }")
			bad += 1
	con.close()
	print(f"ALL {len(created)} VERIFIED" if not bad else f"{bad} FAILED verification")
	return 1 if bad else 0


if __name__ == "__main__":
	sys.exit(main())
