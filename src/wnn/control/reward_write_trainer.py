"""CTRL-147 arm R: the reward-write trainer — Python orchestrates, Rust flies, tallies and writes.

One iteration = ram_controller.reward_write_iteration (controller/reward_writes.rs): 32 ICs x 2 antithetic coin twins
flown with the exploration decode under TEACHER_NONE, SimpleFlight's code reward, twin advantages normalised by the
batch SD, an order-independent integer tally, ONE commit under the hysteresis kappa (QUAD: a one-step nudge; BINARY:
the 1-bit overwrite). This class only schedules eps, calls the iteration, and logs the learning curve: every
`eval_every` iterations (and before the first) a GREEDY flight of the current memory on a FIXED set of TRAIN draws
(common random numbers across the run) — mean SimpleFlight return, decisions per episode, the loss rate.

Arm R2 (config.accumulate; docs/ctrl147_r2_prereg.md): each iteration is ram_controller.reward_write_iteration_accumulate
over ONE RewardEvidenceLedger held for the whole run (the evidence persists across iterations in Rust; Python only
passes the handle). Every diag_every iterations (and at the last) the split-half diagnostic is computed and logged.

The deployed memory is the controller as it stands after the last iteration (the CTRL-110 final-checkpoint rule).
"""

from __future__ import annotations

import time

from .reward_write_config import RewardWriteConfig


class RewardWriteTrainer:
	def __init__(self, controller, packed_cfg, config: RewardWriteConfig, log=print):
		self.c, self.cfg, self.config, self.log = controller, packed_cfg, config, log
		self.steps = config.episode_steps(float(packed_cfg.dt))
		self.history: list = []
		self.curve: list = []
		self.ledger = self._ra().RewardEvidenceLedger() if config.accumulate else None

	def _ra(self):
		from wnn.control import _accel as ra
		return ra

	def greedy(self, label: int) -> dict:
		"""The greedy learning-curve point on the fixed TRAIN draws (seed = the run seed: CRN across the run)."""
		k = self.config
		rets, decs, lost = self._ra().reward_write_greedy_eval(
			self.c, self.cfg, int(k.eval_episodes), int(k.seed) * 1000 + 7, episode_steps=self.steps,
			tilt_deg=k.tilt_deg, threads=int(k.threads))
		n = max(len(rets), 1)
		row = dict(it=label, greedy_return=sum(rets) / n, greedy_decisions=sum(decs) / n, greedy_lost=sum(lost) / n)
		self.curve.append(row)
		return row

	def step(self, it: int) -> dict:
		k = self.config
		eps = k.eps_at(it)
		t0 = time.time()
		st = self._accumulate(it, eps) if k.accumulate else self._ra().reward_write_iteration(
			self.c, self.cfg, int(it), int(k.seed), n_ics=int(k.n_ics), eps=float(eps), gamma=float(k.gamma),
			kappa=int(k.kappa), w_scale=float(k.w_scale), w_max=int(k.w_max), episode_steps=self.steps,
			tilt_deg=k.tilt_deg, threads=int(k.threads), write_cap=float(k.write_cap))
		row = dict(it=it + 1, eps=eps, secs=time.time() - t0, **dict(st))
		self.history.append(row)
		return row

	def _accumulate(self, it: int, eps: float):
		"""Arm R2's iteration: the same flights and credit, the evidence carried in self.ledger."""
		k = self.config
		diag = (it + 1) % int(k.diag_every) == 0 or it == int(k.iterations) - 1
		return self._ra().reward_write_iteration_accumulate(
			self.c, self.cfg, self.ledger, int(it), int(k.seed), n_ics=int(k.n_ics), eps=float(eps), gamma=float(k.gamma),
			w_scale=float(k.w_scale), w_max=int(k.w_max), episode_steps=self.steps, tilt_deg=k.tilt_deg,
			threads=int(k.threads), write_cap=float(k.write_cap), z_commit=float(k.z_commit), min_iters=int(k.min_iters),
			diag_z=float(k.diag_z), diag=bool(diag))

	@staticmethod
	def split_line(row: dict) -> str:
		"""The R2 diagnostic in one phrase (empty when the row carries none)."""
		if "split_tests" not in row:
			return ""
		return (f" | ledger {row['ledger_cells']} max|z| {row['max_z']:.2f} | split-half agree {row['split_agreement']:.3f} "
		        f"held-out z {row['split_heldout_z']:.2f} ({row['split_tests']} tests) signal {'YES' if row['split_signal'] else 'no'}")

	def train(self) -> list:
		k = self.config
		g0 = self.greedy(0)
		self.log(f"[rw] untrained greedy: return {g0['greedy_return']:.2f} | {g0['greedy_decisions']:.0f} dec/ep | "
		         f"lost {100 * g0['greedy_lost']:.0f}%")
		for it in range(int(k.iterations)):
			row = self.step(it)
			last = it == int(k.iterations) - 1
			if (it + 1) % int(k.eval_every) == 0 or last:
				g = self.greedy(it + 1)
				row.update(g)
				self.log(f"[rw] it {it + 1}: explore return {row['mean_return']:.2f} lost {100 * row['lost_frac']:.0f}% | "
				         f"greedy {g['greedy_return']:.2f} lost {100 * g['greedy_lost']:.0f}% | eps {row['eps']:.3f} | "
				         f"A sd {row['adv_sd']:.2f} | keys {row['keys']} committed {row['committed']} changed {row['changed']} (cap {row['cap']}, withheld {row['capped']}) | "
				         f"{row['secs']:.1f} s/it{self.split_line(row)}")
			elif "split_tests" in row:
				self.log(f"[rw] it {it + 1}: changed {row['changed']}{self.split_line(row)}")
		return self.history


__all__ = ["RewardWriteTrainer"]
