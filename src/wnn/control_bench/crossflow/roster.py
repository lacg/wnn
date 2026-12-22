"""CTRL-172: the controller ids of a spec as table rows — arm, seed, role and the standard tables' labels
(control_bench.tables.constants, so a row reads the same as in the all-in / track tables).

  ref    mpcofB88: THE comparator and the P1 yardstick (the reference row on top)
  wnn    a seeded WNN registry id (<arm>_s<N>, not an MLP head): the P1 arm
  head   a seeded policy head (mlp*): MLP (mlptrc5) and SF-PPO (mlptrsfr), seed-paired with the WNN in P2
  rival  every other unseeded controller (mpcofA, pid, lqi; report-only outside anchors like Mellinger)
"""
import re

from wnn.control_bench.tables import constants as C

REF = "mpcofB88"
SEED_RE = re.compile(r"^(.*)_s(\d+)$")
RIVAL_LABEL = {"mpcofA": "est-fed", "pid": "PID", "lqi": "LQI", "mellinger": "Mellinger (theirs, outside anchor)",
	"mlpdwcpb1": "DWC 2×1024 LUT-6 (DAgger, pilot)", "mlpdwcpb2": "DWC 2×1024 LUT-6 (SAC, pilot)"}


def arm_seed(k: str) -> tuple:
	"""(arm, seed or None)."""
	m = SEED_RE.match(k)
	return (m.group(1), int(m.group(2))) if m else (k, None)


def role(k: str) -> str:
	arm, seed = arm_seed(k)
	if k == REF:
		return "ref"
	if seed is None:
		return "rival"
	return "head" if arm.startswith("mlp") else "wnn"


def label(arm: str) -> str:
	"""The standard tables' row label of an arm (the id itself when the tables have none)."""
	if arm == REF:
		return C.TUNED_LABEL
	table = dict(C.TRACK_ARM_LABEL) | dict(C.TRACK_MLP_ARMS)
	return table.get(arm, RIVAL_LABEL.get(arm, arm))


def arms(controllers: list) -> dict:
	"""role -> {arm: [(seed, id), ..]} in spec order (seeds sorted)."""
	out = {"ref": {}, "wnn": {}, "head": {}, "rival": {}}
	for k in controllers:
		arm, seed = arm_seed(k)
		out[role(k)].setdefault(arm, []).append((seed, k))
	for by_arm in out.values():
		for arm in by_arm:
			by_arm[arm].sort(key=lambda p: -1 if p[0] is None else p[0])
	return out
