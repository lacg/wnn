"""Learning rules as plugs (WNN-15, docs/wnn15_learning_rule_plugs_design.md §5): the trainer
type and the typed configs of the ram_core::learn rules. Rust owns the loops; Python orchestrates."""

from wnn.ram.strategies.learn.cell_trainer_type import CellTrainerType
from wnn.ram.strategies.learn.reward_refine_config import RewardRefineConfig

__all__ = ["CellTrainerType", "RewardRefineConfig"]
