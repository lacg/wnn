"""CTRL-170 route 1: the rollout-policy-improvement trainer — Python orchestrates, Rust branches, compares and writes.

One round = ram_controller.rollout_improvement_round (controller/rollout_improvement.rs): branch points on fresh TRAIN
draws, CRN branches, self-rollout labels, the DAgger output writer — all under the teacher-free regime (no teacher is
built). This class only calls the rounds and logs, per round, the P1 observables (docs/ctrl170_prereg.md §4): the label
acceptance rate, the label sign agreement across the two CRN draws, the cells changed, the round's own greedy return on
its fresh draws, and the greedy learning curve on the FIXED TRAIN draws (reward_write_trainer.greedy_point, shared with
the reward-write arms); and it applies the declared HOLD SWITCH (RolloutImprovementConfig.switches_hold), recording the
hold every round flew. The deployed memory is the controller after the last round (the CTRL-110 final-checkpoint rule).
"""

from __future__ import annotations

import time

from .reward_write_trainer import greedy_point
from .rollout_improvement_config import RolloutImprovementConfig


class RolloutImprovementTrainer:
	def __init__(self, controller, packed_cfg, config: RolloutImprovementConfig, log=print):
		self.c, self.cfg, self.config, self.log = controller, packed_cfg, config, log
		self.steps = config.episode_steps(float(packed_cfg.dt))
		self.history: list = []
		self.curve: list = []
		self.hold = int(config.hold)   # the HOLD SWITCH may lengthen it once (config.switches_hold)
		self.switched_at = None

	def greedy(self, label: int) -> dict:
		row = greedy_point(self.c, self.cfg, self.config, self.steps, label)
		self.curve.append(row)
		return row

	def step(self, r: int) -> dict:
		from wnn.control import _accel as ra
		k = self.config
		t0 = time.time()
		st = ra.rollout_improvement_round(
			self.c, self.cfg, int(r), int(k.seed), points=int(k.points), delta=float(k.delta), hold=self.hold,
			horizon=int(k.horizon), draws=int(k.draws), dead_band=float(k.dead_band), episode_steps=self.steps,
			tilt_deg=k.tilt_deg, threads=int(k.threads), write_all_banks=bool(k.write_all_banks), vote_share=k.vote_share)
		row = dict(round=r + 1, hold=self.hold, secs=time.time() - t0, **dict(st))
		self.history.append(row)
		return row

	def train(self) -> list:
		g0 = self.greedy(0)
		self.log(f"[rpi] untrained greedy: return {g0['greedy_return']:.2f} | {g0['greedy_decisions']:.0f} dec/ep | "
		         f"lost {100 * g0['greedy_lost']:.0f}%")
		for r in range(int(self.config.rounds)):
			row = self.step(r)
			g = self.greedy(r + 1)
			row.update(g)
			self.maybe_switch()
			self.log(f"[rpi] round {r + 1}: labels {row['labels']}/{row['branched']} (acceptance {100 * row['acceptance']:.1f}%) | "
			         f"CRN sign agreement {row['agreement']:.3f} ({row['agree']}/{row['improved_first']}) | mean gain {row['mean_gain']:.3f} | "
			         f"cells changed {row['cells_changed']} | round greedy {row['round_return']:.2f} | fixed-draw greedy "
			         f"{g['greedy_return']:.2f} lost {100 * g['greedy_lost']:.0f}% | {row['decisions_flown'] / max(row['secs'], 1e-9):.0f} dec/s | "
			         f"{row['secs']:.1f} s")
		return self.history

	def maybe_switch(self) -> None:
		k = self.config
		if k.switches_hold(self.history, self.hold):
			labels, branched = (sum(int(r[f]) for r in self.history) for f in ("labels", "branched"))
			self.log(f"[rpi] HOLD SWITCH after round {len(self.history)}: acceptance {labels}/{branched} = "
			         f"{100 * labels / max(branched, 1):.2f}% < {100 * k.switch_acceptance:g}% -> hold {self.hold} -> {k.horizon} "
			         f"decisions (W = H) for rounds {len(self.history) + 1}..{k.rounds}")
			self.hold, self.switched_at = int(k.horizon), len(self.history)


__all__ = ["RolloutImprovementTrainer"]
