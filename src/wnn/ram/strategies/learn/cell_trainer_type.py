"""CellTrainerType: how a genome's RAM cells are written (WNN-15, docs/wnn15_learning_rule_plugs_design.md §5).

A learning rule = an evidence source x a commit policy over the substrate's cells. SUPERVISED is
today's trainer (label evidence, the mode's own commit: QUAD OI counter / BINARY set or vote).
REWARD_REFINE is SUPERVISED followed by the ram_core::learn reward-write rule (arm R) over the
same train rows as a cost-aware refinement pass (IDS flow param ids_cell_trainer).
"""

from enum import Enum


class CellTrainerType(str, Enum):
	SUPERVISED = "supervised"
	REWARD_REFINE = "reward_refine"
