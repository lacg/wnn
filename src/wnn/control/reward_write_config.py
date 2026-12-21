"""CTRL-147 arm R: the reward-write trainer's knobs (docs/ctrl147_teacher_free_wnn_design.md §4, rulings D4-D6).

Two arms, one trainer (controller/reward_writes.rs):
  R-Q  QUAD_WEIGHTED + --output-decode antagonist: the 2-bit pRAM read (a cell fires with p = its weight) with an
       epsilon FLOOR p in [eps, 1 - eps] so saturated cells keep exploring; the commit nudges ONE lattice step.
  R-B  BINARY (1-bit cells; the antagonist decode is forced): an epsilon-FLIP on read, eps annealed 0.25 -> 0.05
       (eps0 = 0.25 gives the same decode sigma as QUAD at init); the commit OVERWRITES the cell to sign(net).
The rest is shared: 32 ICs x 2 antithetic coin twins per iteration (the twin is the baseline, D5), gamma = PPO's 0.99,
integer vote weight w = clamp(round(4 |A|), 0, 8), hysteresis kappa, a write cap (D8: at most 1 % of the
cells visited in an iteration change; largest |tally| first), SimpleFlight's code reward (D6), episodes of the
PPO rival's length (5 s). The declared budget is 2000 iterations (D4), the VAL feasibility gate 300; the deployed
memory is the FINAL one at the declared budget (no checkpoint picking, the CTRL-110 rule).

Arm R2 (R2-Q / R2-B, docs/ctrl147_r2_prereg.md; controller ABI 93): the same flights, reward, twins and credit, but
the evidence ACCUMULATES (ram_controller.reward_write_iteration_accumulate + one RewardEvidenceLedger per run): the
centred eligibility sum S = sum +-w (fired - p) and Q = sum of squared per-episode evidence persist per cell across
iterations (no decay; reset only when a commit changes the cell); commit when |S| / sqrt(Q) >= z_commit (3) after
>= min_iters (100) visited iterations; D8 cap ranked by |z|; kappa is not read. The split-half diagnostic (select on
one pair half at |z| >= diag_z, read the other) is logged every diag_every iterations. Declared budget 20,000
iterations, which is also its VAL gate budget (the evidence needs it; there is no short R2 gate).

Arm R3 (R3-Q / R3-B, CTRL-170, docs/ctrl170_teacher_free_design.md Rank 2, docs/ctrl170_prereg.md; controller ABI 103):
R2's ledger, z commit, cap and split-half diagnostic, but a different NOISE SOURCE — the output cells are read greedily
and each BANK's raw decode gets an antithetic +-bank_delta coin per decision (ram_controller.reward_write_iteration_bank;
4 noise sources per decision instead of 256 cell coins); a cell is credited with its bank's direction through the
antagonist target, so the E and I cells of a bank move coherently. eps is not read (logged n/a). Declared budget 5,000
iterations (design §3 P2), also its VAL gate budget; flown in the HOLD regime (run_setup.HOLD_ARMS).
R3-Q fix (21/12/2026, controller ABI 112, docs/ctrl170_prereg.md erratum E1): on QUAD the eligibility credits every cell
that can still move its bank's way (the boolean window credited saturated cells only); step_evidence = what a QUAD change
does to the cell's accumulator: "reset" (the declared R2 rule, default) or "keep" (an intermediate lattice step keeps it).
"""

from __future__ import annotations

from dataclasses import dataclass

ARMS = {"rq": "QUAD_WEIGHTED", "rb": "BINARY", "r2q": "QUAD_WEIGHTED", "r2b": "BINARY", "r3q": "QUAD_WEIGHTED", "r3b": "BINARY"}
PERTURB_ARMS = ("r3q", "r3b")      # arm R3 (CTRL-170, docs/ctrl170_prereg.md): bank perturbation
ACCUMULATE_ARMS = ("r2q", "r2b") + PERTURB_ARMS   # the evidence-ledger arms (R2, R3)
DECLARED_ITERATIONS = 2000      # ruling D4
GATE_ITERATIONS = 300           # design §4 feasibility gate budget
R2_DECLARED_ITERATIONS = 20000  # R2 prereg §3: the declared budget AND the VAL gate budget
R3_DECLARED_ITERATIONS = 5000   # CTRL-170 prereg: the declared budget AND the VAL gate budget (design §3 P2)
STEP_EVIDENCE = ("reset", "keep")   # R3-Q fix: ram_core::learn::StepEvidence wire names


def gate_iterations(arm: str) -> int:
	"""The VAL gate budget of an arm: R 300 (design §4), R2 its declared 20,000 (prereg §3), R3 its declared 5,000."""
	if arm in PERTURB_ARMS:
		return R3_DECLARED_ITERATIONS
	return R2_DECLARED_ITERATIONS if arm in ACCUMULATE_ARMS else GATE_ITERATIONS


@dataclass(frozen=True)
class RewardWriteConfig:
	arm: str = "rq"
	iterations: int = DECLARED_ITERATIONS
	n_ics: int = 32
	eps_start: float = 0.05
	eps_end: float = 0.05
	gamma: float = 0.99
	kappa: int = 8
	write_cap: float = 0.01        # D8 (pre-approved 12/12): <= 1 % of the cells visited per iteration may change
	w_scale: float = 4.0
	w_max: int = 8
	episode_s: float = 5.0
	tilt_deg: float | None = None   # None = the paired training config's full tilt (the PPO rival's default)
	threads: int = 2
	eval_every: int = 25
	eval_episodes: int = 32
	seed: int = 0
	# arm R2 (prereg §2): evidence accumulation; off = arm R bit-identical
	accumulate: bool = False
	z_commit: float = 3.0
	min_iters: int = 100
	diag_z: float = 2.0
	diag_every: int = 100
	# arm R3 (CTRL-170): the antithetic bank coin; off = arm R / R2 bit-identical
	perturb: bool = False
	bank_delta: float = 0.0625      # raw decode units (1/16 of a bank's span = 4 of 64 levels; design §3)
	step_evidence: str = "reset"    # R3-Q fix: "reset" (declared) | "keep" (a QUAD intermediate step keeps its evidence)

	def __post_init__(self):
		if self.arm not in ARMS:
			raise ValueError(f"reward writes: arm {self.arm!r} — one of {sorted(ARMS)}")
		if int(self.iterations) < 1 or int(self.n_ics) < 1 or int(self.eval_every) < 1:
			raise ValueError("reward writes: iterations, n_ics and eval_every must be >= 1")
		if not 0.0 < float(self.write_cap) <= 1.0:
			raise ValueError(f"reward writes: write_cap {self.write_cap} must be in (0, 1]")
		for e in (self.eps_start, self.eps_end):
			if not 0.0 <= float(e) <= 0.5:
				raise ValueError(f"reward writes: eps {e} must be in [0, 0.5]")
		if bool(self.accumulate) != (self.arm in ACCUMULATE_ARMS):
			raise ValueError(f"reward writes: accumulate={self.accumulate} contradicts arm {self.arm!r} (R2 arms: {ACCUMULATE_ARMS})")
		if bool(self.perturb) != (self.arm in PERTURB_ARMS):
			raise ValueError(f"reward writes: perturb={self.perturb} contradicts arm {self.arm!r} (R3 arms: {PERTURB_ARMS})")
		if not 0.0 < float(self.bank_delta) <= 0.5:
			raise ValueError(f"reward writes: bank_delta {self.bank_delta} must be in (0, 0.5]")
		if self.step_evidence not in STEP_EVIDENCE:
			raise ValueError(f"reward writes: step_evidence {self.step_evidence!r} — one of {STEP_EVIDENCE}")
		if float(self.z_commit) <= 0.0 or float(self.diag_z) <= 0.0 or int(self.min_iters) < 1 or int(self.diag_every) < 1:
			raise ValueError("reward writes: z_commit, diag_z > 0 and min_iters, diag_every >= 1")

	@classmethod
	def for_arm(cls, arm: str, **over) -> "RewardWriteConfig":
		"""The arm's defaults: R-Q / R2-Q a constant 0.05 floor, R-B / R2-B the 0.25 -> 0.05 flip anneal; R2 accumulates."""
		base = dict(arm=arm, eps_start=0.25, eps_end=0.05) if ARMS.get(arm) == "BINARY" else dict(arm=arm)
		if arm in ACCUMULATE_ARMS:
			base.update(accumulate=True, iterations=R2_DECLARED_ITERATIONS, eval_every=100)
		if arm in PERTURB_ARMS:
			base.update(perturb=True, iterations=R3_DECLARED_ITERATIONS)
		return cls(**{**base, **over})

	@property
	def memory_mode(self) -> str:
		return ARMS[self.arm]

	@property
	def reads_eps(self) -> bool:
		"""Whether the rule reads eps (arms R / R2); R3 reads none (its noise is the bank coin), so its logs show n/a."""
		return not self.perturb

	def eps_at(self, it: int) -> float:
		"""Linear anneal eps_start -> eps_end over the declared iterations."""
		n = max(int(self.iterations) - 1, 1)
		f = min(max(it / n, 0.0), 1.0)
		return float(self.eps_start + (self.eps_end - self.eps_start) * f)

	def episode_steps(self, dt: float) -> int:
		return int(round(float(self.episode_s) / float(dt)))


__all__ = ["RewardWriteConfig", "ARMS", "ACCUMULATE_ARMS", "PERTURB_ARMS", "R3_DECLARED_ITERATIONS", "DECLARED_ITERATIONS", "GATE_ITERATIONS", "R2_DECLARED_ITERATIONS",
           "STEP_EVIDENCE", "gate_iterations"]
