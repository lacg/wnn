"""WNN-15 a2 / CTRL-147 arm G: GA-Memory v2's knobs (docs/ctrl147_teacher_free_wnn_design.md §3, rulings D2-D7).

Two arms, one GA (ram_core::learn::MemoryGa, held in Rust as ram_controller.MemoryGaPopulation):
  G-Q  QUAD_WEIGHTED + --output-decode antagonist: a mutation is ONE 4-state lattice step (±1, clamped 0..3).
  G-B  BINARY (1-bit cells; the antagonist decode is forced): a mutation is the 1-bit flip.
The rest is shared: an all-unwritten genome + 49 sparse visit-weighted perturbations; elitism (5), tournament-2
parents, uniform crossover p 0.5, k = 64 mutated cells per offspring drawn in proportion to the elites' last-capture
visits, adapted by the 1/5 rule; every `grow_every` generations the elites fly fresh TRAIN draws with the student-
driven recorder and the universe grows (behaviour-neutral); fitness = the mean SimpleFlight return per episode (D6) on
the paired run's CRN search pool (`num_eval_folds` pools x `eval_episodes`, every generation, the house CRN rule), on
the Metal rollout scorer. The declared budget is 400 generations (D4); the deployed memory is the best genome of the
FINAL generation by its TRAIN-pool fitness (no VAL, no checkpoint picking).
"""

from __future__ import annotations

from dataclasses import dataclass

ARMS = {"gq": "QUAD_WEIGHTED", "gb": "BINARY"}
DECLARED_GENERATIONS = 400      # ruling D4
GATE_GENERATIONS = 60           # design §3 feasibility gate budget


@dataclass(frozen=True)
class MemoryGAConfig:
	arm: str = "gq"
	generations: int = DECLARED_GENERATIONS
	population: int = 50
	elites: int = 5
	tournament: int = 2
	crossover_p: float = 0.5
	k_init: float = 64.0
	k_min: float = 1.0
	k_max: float = 4096.0
	one_fifth: bool = True
	seed_random: int = 8
	grow_every: int = 20
	capture_episodes: int = 8
	max_cells: int = 2_000_000
	keep_rounds: int = 3
	eval_episodes: int = 7          # per CRN pool; x 5 pools = 35 episodes per genome per generation (design: ~32)
	refly_episodes: int = 7         # diagnostic: the best genome re-flown on FRESH TRAIN draws, per pool
	device: str = "gpu"             # the search scorer: "gpu" (score_controllers_metal) | "cpu" (its rayon twin)
	threads: int = 2
	seed: int = 0

	def __post_init__(self):
		if self.arm not in ARMS:
			raise ValueError(f"GA-Memory v2: arm {self.arm!r} — one of {sorted(ARMS)}")
		if int(self.generations) < 1 or int(self.grow_every) < 1 or int(self.eval_episodes) < 1:
			raise ValueError("GA-Memory v2: generations, grow_every and eval_episodes must be >= 1")
		if self.device not in ("gpu", "cpu"):
			raise ValueError(f"GA-Memory v2: device {self.device!r} — 'gpu' or 'cpu'")

	@property
	def memory_mode(self) -> str:
		return ARMS[self.arm]


__all__ = ["MemoryGAConfig", "ARMS", "DECLARED_GENERATIONS", "GATE_GENERATIONS"]
