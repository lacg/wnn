"""CTRL-170 route 1: the rollout-policy-improvement trainer's knobs (docs/ctrl170_teacher_free_design.md Rank 1;
declared values: docs/ctrl170_prereg.md; controller ABI 103, ram_controller.rollout_improvement_round).

"The student is its own teacher": per round, `points` student-visited states (a uniform decision of a greedy TRAIN
flight); at each, one bank is held at u_b + delta*k (k in -1, 0, +1) for `hold` decisions and every branch flies on
greedily for `horizon` decisions on common random numbers (the simulator is snapshotted); the best branch, when it
beats k = 0 by more than `dead_band` in each of `draws` independent futures (and they agree), is the label, written at
the branch state's addresses through the DAgger output writer (QUAD: the nudge; BINARY: a CTRL-46 vote round at
`vote_share`). No teacher is built. Two arms, one trainer:
  RPI-Q  QUAD_WEIGHTED + --output-decode antagonist (the nudge writer; vote_share must be None);
  RPI-B  BINARY (the antagonist decode is forced) with the vote writer at vote_share 0.1 (the design's `vote:0.1`).
The deployed memory is the FINAL one at the declared budget (the CTRL-110 rule); the run flies the HOLD regime
(control_bench/teacher_free/run_setup.HOLD_ARMS).

THE HOLD SWITCH (Luiz 20/12, prereg §4 P1): W = 10 / H = 50 as designed, with ONE train-side switch — after round
`switch_after` (2), if the label acceptance over rounds 1..switch_after (labels / branched, pooled) is below
`switch_acceptance` (5 %), every later round holds the bank for the whole horizon (W = H = 50: one action jump, no
release; the smoothness-term kink, prereg §5.2). The rounds already written stay; the budget stays `rounds`. TRAIN-only
(it reads the rounds' own branch statistics), so it never touches VAL. switch_acceptance 0 disables it.
"""

from __future__ import annotations

from dataclasses import dataclass

ARMS = {"rpiq": "QUAD_WEIGHTED", "rpib": "BINARY"}
DECLARED_ROUNDS = 20    # design §3 P1: 20 rounds x 2000 branch points


@dataclass(frozen=True)
class RolloutImprovementConfig:
	arm: str = "rpiq"
	rounds: int = DECLARED_ROUNDS
	points: int = 2000
	delta: float = 0.0625            # raw decode units: 1/16 of a bank's span (design §3 P1)
	hold: int = 10                   # W decisions
	horizon: int = 50                # H decisions
	draws: int = 2                   # K_draw: a label needs both CRN futures to agree
	dead_band: float = 0.0           # eps_R (return units)
	write_all_banks: bool = False    # declared: only the branched bank (prereg §2)
	vote_share: float | None = None  # BINARY: the CTRL-46 vote round; None = the mode's nudge
	episode_s: float = 5.0
	tilt_deg: float | None = None    # None = the paired training config's full tilt
	threads: int = 2
	eval_episodes: int = 32
	seed: int = 0
	switch_after: int = 2            # the HOLD SWITCH (module doc)
	switch_acceptance: float = 0.05

	def __post_init__(self):
		if self.arm not in ARMS:
			raise ValueError(f"rollout improvement: arm {self.arm!r} — one of {sorted(ARMS)}")
		if min(int(self.rounds), int(self.points), int(self.hold), int(self.eval_episodes)) < 1 or int(self.horizon) < int(self.hold):
			raise ValueError("rollout improvement: rounds, points, hold, eval_episodes >= 1 and horizon >= hold")
		if int(self.draws) not in (1, 2) or not 0.0 < float(self.delta) <= 0.5 or float(self.dead_band) < 0.0:
			raise ValueError("rollout improvement: draws in (1, 2), delta in (0, 0.5], dead_band >= 0")
		if int(self.switch_after) < 1 or not 0.0 <= float(self.switch_acceptance) < 1.0:
			raise ValueError("rollout improvement: switch_after >= 1 and switch_acceptance in [0, 1)")
		if (self.vote_share is not None) and ARMS[self.arm] == "QUAD_WEIGHTED":
			raise ValueError("rollout improvement: QUAD has no vote writer (its nudge lattice tallies) — vote_share must be None")

	@classmethod
	def for_arm(cls, arm: str, **over) -> "RolloutImprovementConfig":
		"""The arm's defaults: RPI-B writes through the vote round at 0.1."""
		base = dict(arm=arm, vote_share=0.1) if ARMS.get(arm) == "BINARY" else dict(arm=arm)
		return cls(**{**base, **over})

	@property
	def memory_mode(self) -> str:
		return ARMS[self.arm]

	def switches_hold(self, history: list, hold: int) -> bool:
		"""The HOLD SWITCH: True exactly once, right after round switch_after, when the pooled acceptance of rounds
		1..switch_after is below switch_acceptance and the hold is still shorter than the horizon."""
		if len(history) != int(self.switch_after) or hold >= int(self.horizon):
			return False
		branched = sum(int(r["branched"]) for r in history)
		return sum(int(r["labels"]) for r in history) < float(self.switch_acceptance) * max(branched, 1)

	def episode_steps(self, dt: float) -> int:
		return int(round(float(self.episode_s) / float(dt)))


__all__ = ["RolloutImprovementConfig", "ARMS", "DECLARED_ROUNDS"]
