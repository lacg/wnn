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

Arm R3 (config.perturb; CTRL-170, docs/ctrl170_prereg.md): the same ledger handle, each iteration is
ram_controller.reward_write_iteration_bank (greedy cells + the antithetic bank coin); the diagnostic rows also log the
per-bank E - I asymmetry of the written cells (ram_controller.output_bank_asymmetry) — QUAD only: a BINARY memory
exports only its TRUE cells, so the written-cell mean is 1.0 in both halves and the asymmetry is +0.000 by construction.
R3 reads no eps: its rows log eps as n/a (history: eps None). The evidence rows log `saturated` (passing cells already at
their commit value, R3-Q fix, controller ABI 112) beside committed / changed.

The deployed memory is the controller as it stands after the last iteration (the CTRL-110 final-checkpoint rule).
"""

from __future__ import annotations

import time

from .reward_write_config import RewardWriteConfig


def greedy_point(controller, packed_cfg, config, steps: int, label: int) -> dict:
	"""One greedy learning-curve point of a teacher-free trainer (arms R / R2 / R3 and route 1): the deterministic read
	flown on `config.eval_episodes` FIXED TRAIN draws (seed = run seed * 1000 + 7: common random numbers across the run)."""
	from wnn.control import _accel as ra
	rets, decs, lost = ra.reward_write_greedy_eval(
		controller, packed_cfg, int(config.eval_episodes), int(config.seed) * 1000 + 7, episode_steps=steps,
		tilt_deg=config.tilt_deg, threads=int(config.threads))
	n = max(len(rets), 1)
	return dict(it=label, greedy_return=sum(rets) / n, greedy_decisions=sum(decs) / n, greedy_lost=sum(lost) / n)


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
		row = greedy_point(self.c, self.cfg, self.config, self.steps, label)
		self.curve.append(row)
		return row

	def step(self, it: int) -> dict:
		k = self.config
		eps = k.eps_at(it) if k.reads_eps else None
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
		if k.perturb:
			st = dict(self._ra().reward_write_iteration_bank(
				self.c, self.cfg, self.ledger, int(it), int(k.seed), n_ics=int(k.n_ics), bank_delta=float(k.bank_delta),
				gamma=float(k.gamma), w_scale=float(k.w_scale), w_max=int(k.w_max), episode_steps=self.steps,
				tilt_deg=k.tilt_deg, threads=int(k.threads), write_cap=float(k.write_cap), z_commit=float(k.z_commit),
				min_iters=int(k.min_iters), diag_z=float(k.diag_z), diag=bool(diag), step_evidence=str(k.step_evidence)))
			if diag and k.memory_mode != "BINARY":
				st["bank_asym"] = list(self._ra().output_bank_asymmetry(self.c))
			return st
		return self._ra().reward_write_iteration_accumulate(
			self.c, self.cfg, self.ledger, int(it), int(k.seed), n_ics=int(k.n_ics), eps=float(eps), gamma=float(k.gamma),
			w_scale=float(k.w_scale), w_max=int(k.w_max), episode_steps=self.steps, tilt_deg=k.tilt_deg,
			threads=int(k.threads), write_cap=float(k.write_cap), z_commit=float(k.z_commit), min_iters=int(k.min_iters),
			diag_z=float(k.diag_z), diag=bool(diag))

	@staticmethod
	def eps_text(row: dict) -> str:
		"""The row's eps, or n/a for a rule that reads none (R3)."""
		return "n/a" if row.get("eps") is None else f"{row['eps']:.3f}"

	@staticmethod
	def commit_text(row: dict) -> str:
		"""committed / saturated (evidence rules) / changed and the cap, in one phrase."""
		sat = f" saturated {row['saturated']}" if "saturated" in row else ""
		return f"committed {row['committed']}{sat} changed {row['changed']} (cap {row['cap']}, withheld {row['capped']})"

	@staticmethod
	def split_line(row: dict) -> str:
		"""The R2 diagnostic in one phrase (empty when the row carries none)."""
		if "split_tests" not in row:
			return ""
		asym = (" | E-I asym " + " ".join(f"{a:+.3f}" for a in row["bank_asym"])) if "bank_asym" in row else ""
		return (f" | ledger {row['ledger_cells']} max|z| {row['max_z']:.2f} | split-half agree {row['split_agreement']:.3f} "
		        f"held-out z {row['split_heldout_z']:.2f} ({row['split_tests']} tests) signal {'YES' if row['split_signal'] else 'no'}{asym}")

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
				         f"greedy {g['greedy_return']:.2f} lost {100 * g['greedy_lost']:.0f}% | eps {self.eps_text(row)} | "
				         f"A sd {row['adv_sd']:.2f} | keys {row['keys']} {self.commit_text(row)} | "
				         f"{row['secs']:.1f} s/it{self.split_line(row)}")
			elif "split_tests" in row:
				self.log(f"[rw] it {it + 1}: changed {row['changed']}{self.split_line(row)}")
		return self.history


__all__ = ["RewardWriteTrainer", "greedy_point"]
