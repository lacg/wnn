"""CTRL-84 (ABI 71): the MLP baseline's gradient step — the DAgger fit callback.

Rust (ram_controller.dagger_train_mlp) owns the DAgger loop: rollouts with the MLP flying
(Rust forward), teacher labels, gate, record, eval, best-checkpoint. After each round it calls
this object with the round's NEW records; the fitter appends them to the AGGREGATED dataset
(DAgger's data aggregation, kept across rounds AND folds) and fits the network on all of it,
then hands the head back. Only the gradient step lives here (PyTorch, MPS by default) — no
rollout, scorer or label logic.

Standardisation (z = (x - shift) * scale, the Rust forward's input map) is REFIT at every fit on
the AGGREGATED training records only (never VAL/TEST). It used to be frozen at the first fit, i.e.
on fold 0 round 0, where the student is the zero-weight hold policy and every record is a crash
state: features 11/12/14 got std ~48/36/200 and were compressed ~100x once the policy flew. The
refit is FUNCTION-PRESERVING: before training continues, the change is folded exactly into the
first layer (refold_first_layer), so the network computes the same output at the switch and only
the optimiser's coordinates move. Statistic: robust (median, IQR), see
robust_norm. A feature constant on the records (e.g. the tgt_* inputs the WNN drops) gets scale 0
— the head cannot read it, as the WNN cannot.

Best checkpoint (mirrors the WNN's restore_cells, dagger_train.rs): the fitter snapshots its whole
state after every round's fit (records kept, weights, optimiser, standardisation). At a fold's end
end_fold restores the snapshot of the round the Rust best-checkpoint rule kept (first strict max
of the round fitness, from -inf; none kept -> nothing restored), so records gathered AFTER the best
round are dropped, exactly as the WNN drops cell writes made after its best checkpoint, and the
next fold continues from that state (the WNN's fold chaining: fold k+1 starts from fold k's
restored cells).

Loss: mean squared error between the LINEAR output and the raw-decode target (the value whose
thermometer the WNN writes); deploy clamps the output to [0, 1] (mlp_head.rs).

CTRL-110 (controller ABI 84), the SimpleFlight rival:
  * kind "elu+ln" builds Linear -> ELU -> LayerNorm per hidden layer (the Rust head's order and
    layout: gamma, beta after each hidden layer's biases), any depth up to 4 (SimpleFlight: 3 x 256);
  * the ACTION-CHANGE penalty (SimpleFlight Factor 3, r_smooth from ||u_t - u_{t-1}||, Chen et al. 2025
    §IV-C), moved from the RL reward into the imitation loss:
        L = MSE(y_hat, y) + smooth_lambda * mean_pairs ||y_hat_t - y_hat_{t+1}||^2
    over PAIRS of consecutive decision records of ONE rollout (the `seg` ids dagger_train_mlp hands
    over; records of a rollout arrive consecutive and in order). Both terms are on the head's linear
    output in its native [0, 1] raw-decode units (per bank), so smooth_lambda is the relative weight
    of the smoothness term, as SimpleFlight's lambda is after both of its rewards are normalised to
    [0, 1]. Each optimiser step draws a minibatch of records AND an equal-size minibatch of pairs.
    DEVIATION (stated, not hidden): SimpleFlight's u is the absolute CTBR command; the paired head's
    output is the delta law's per-bank raw decode (the delta), so this penalises jumps in the
    commanded increment, not in the setpoint itself (a setpoint-space penalty would need the decode
    in torch — a Python re-implementation of Rust logic, which the project forbids).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from .mlp_payload import MlpPayload

# Quantiles of the robust scale (the interquartile range) and its Gaussian width
# ((q75 - q25) / 1.349 = sigma for a normal feature, so a clean feature gets the usual 1/std).
ROBUST_Q = (25.0, 75.0)
ROBUST_WIDTH = 1.349
CONST_EPS = 1e-9


def robust_norm(x: np.ndarray, old_shift: np.ndarray, old_scale: np.ndarray) -> tuple:
	"""(shift, scale) of the records x [n, d]: shift = median, scale = 1 / (IQR / 1.349).

	Why robust, not mean/std: the aggregate always keeps the early-round crash states (fold 0's
	first rounds, err ~30 deg) whose magnitudes are 1-2 orders above the flying states, so the std
	is set by them and compresses the flying range — the frozen-stats defect again, diluted.
	Measured (smoke 28/11, l2bnm s1, 2 folds, 66k kept records, ~30 % from crash rounds): on the
	integrators roll_i / pitch_i / yaw_err_i the std is 15.4 / 12.5 / 72.7, a central-90 % range
	still 10.4 / 9.5 / 45.9, the IQR width 1.9 / 2.0 / 16.8, against a flying-state std of
	2.8 / 2.7 / 10.1. The IQR tolerates 25 % contamination per tail and equals the std on a clean
	Gaussian, so it is the one that tracks the operating point. Crash states then sit at large |z|,
	which is where they belong (far from the operating point). Fallbacks: a feature whose IQR
	range is 0 but that still varies (a mostly-constant flag) uses the std; a constant feature
	keeps its previous standardisation (scale 0 if it never varied), so a refit can never make a
	readable input unreadable."""
	x64 = x.astype(np.float64, copy=False)
	lo, med, hi = np.percentile(x64, (ROBUST_Q[0], 50.0, ROBUST_Q[1]), axis=0)
	sd = x64.std(axis=0)
	width = np.where(hi - lo > CONST_EPS, (hi - lo) / ROBUST_WIDTH, sd)
	const = sd <= CONST_EPS
	shift = np.where(const, old_shift, med)
	scale = np.where(const, old_scale, 1.0 / np.maximum(width, 1e-30))
	return shift.astype(np.float32), scale.astype(np.float32)


def refold_first_layer(w1: np.ndarray, b1: np.ndarray, shift_old, scale_old, shift_new, scale_new) -> tuple:
	"""(W1', b1') with W1' z' + b1' == W1 z + b1 for every x, z = (x - mu) * s, z' = (x - mu') * s'.

	Per input j:  W1'_ij s'_j = W1_ij s_j            -> W1' = W1 * diag(s / s')   (0 where s = 0)
	constant:     b1' - sum_j W1'_ij s'_j mu'_j = b1 - sum_j W1_ij s_j mu_j
	              -> b1' = b1 + W1 (s * (mu' - mu))
	s' = 0 with s != 0 is impossible (robust_norm keeps a constant feature's old stats). float64."""
	s0, s1 = scale_old.astype(np.float64), scale_new.astype(np.float64)
	if np.any((s1 == 0) & (s0 != 0)):
		raise ValueError("refold_first_layer: a readable input would become unreadable (s_new = 0, s_old != 0)")
	ratio = np.divide(s0, s1, out=np.zeros_like(s0), where=s1 != 0)
	w = w1.astype(np.float64)
	b = b1.astype(np.float64) + w @ (s0 * (shift_new.astype(np.float64) - shift_old.astype(np.float64)))
	return (w * ratio[None, :]).astype(np.float32), b.astype(np.float32)


@dataclass
class MlpFitConfig:
	hidden: tuple = (64, 64)
	activation: str = "relu"      # the head KIND: "relu" | "elu", optionally "+ln" (CTRL-110)
	lr: float = 1e-3
	epochs: int = 4               # passes over the aggregated dataset per DAgger round
	weight_decay: float = 0.0
	batch_size: int = 1024
	seed: int = 0
	device: str = "auto"          # "auto" = mps if available else cpu
	obs: str = "feat"             # CTRL-110: the head's observation spec (controller/mlp_obs.rs)
	smooth_lambda: float = 0.0    # CTRL-110: the action-change penalty weight (0 = the CTRL-84 loss)


class MlpFitter:
	def __init__(self, cfg: MlpFitConfig, in_dim: int, out_dim: int, neutral: float):
		import torch
		self.torch = torch
		self.cfg = cfg
		self.in_dim, self.out_dim = int(in_dim), int(out_dim)
		self.device = self._device(cfg.device)
		torch.manual_seed(int(cfg.seed))
		self.model = self._build(neutral).to(self.device)
		self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
		self.shift = np.zeros(self.in_dim, dtype=np.float32)
		# Scale 0 = "unread" until the first fit (the untrained head is constant anyway): robust_norm
		# keeps a constant feature's previous scale, so a never-varying input stays at 0.
		self.scale = np.zeros(self.in_dim, dtype=np.float32)
		self._snaps: dict = {}        # round -> state after that round's fit (this fold only)
		self._feats: list = []
		self._targets: list = []
		self._seg: list = []          # CTRL-110: per-record global rollout id (smoothness pairs)
		self._seg_next = 0
		self.n_records = 0
		self.n_fits = 0
		self.fit_log: list = []

	def _device(self, want: str):
		t = self.torch
		if want == "auto":
			return t.device("mps" if t.backends.mps.is_available() else "cpu")
		return t.device(want)

	def _build(self, neutral: float):
		"""The Rust head's layout (mlp_torch.build_head_mlp): torch's default init for the hidden layers, a
		zero-weight output layer with bias = the decode NEUTRAL (the untrained head = the empty WNN's hold policy).
		CTRL-110: ELU and the per-hidden-layer LayerNorm (Linear -> act -> LayerNorm, mlp_head.rs)."""
		from .mlp_torch import build_head_mlp
		return build_head_mlp(self.torch, self.in_dim, self.cfg.hidden, self.out_dim, self.cfg.activation, neutral)

	def _param_tensors(self):
		"""The parameters in the Rust head's flat order (mlp_torch.head_param_tensors)."""
		from .mlp_torch import head_param_tensors
		return head_param_tensors(self.torch, self.model)

	def payload(self, meta: dict | None = None) -> MlpPayload:
		chunks = [t.detach().float().cpu().numpy().ravel() for t in self._param_tensors()]
		return MlpPayload(in_dim=self.in_dim, hidden=tuple(self.cfg.hidden), activation=self.cfg.activation,
		                  shift=self.shift, scale=self.scale, params=np.concatenate(chunks), out_dim=self.out_dim,
		                  meta=dict(meta or {}), obs=self.cfg.obs)

	def load_payload(self, p: MlpPayload) -> None:
		"""Warm-start the network from a head (the one the best-checkpoint rule kept)."""
		if p.shape_key() != self.payload().shape_key():
			raise ValueError(f"load_payload: shape {p.shape_key()} != fitter {self.payload().shape_key()}")
		off = 0
		with self.torch.no_grad():
			for t in self._param_tensors():
				k = t.numel()
				t.copy_(self.torch.from_numpy(p.params[off:off + k].copy()).view_as(t))
				off += k
		self.shift, self.scale = p.shift.copy(), p.scale.copy()

	def _refit_norm(self, x: np.ndarray) -> None:
		"""Refit shift/scale on the aggregated TRAINING records and fold the change into layer 1.
		An untrained head (no fit yet: zero output layer = the constant neutral policy) just takes
		the stats — refolding torch's default init would rescale it out of standardised space."""
		shift, scale = robust_norm(x, self.shift, self.scale)
		if self.n_fits > 0:
			self._refold(shift, scale)
		self.shift, self.scale = shift, scale

	def _first_linear(self):
		return next(m for m in self.model if isinstance(m, self.torch.nn.Linear))

	def _refold(self, shift: np.ndarray, scale: np.ndarray) -> None:
		"""Exact in the forward; Adam's moments are left in the old coordinates (no exact map exists
		once mu moves: dL/dW1' = delta z'^T is not a rescaling of delta z^T)."""
		lin = self._first_linear()
		w = lin.weight.detach().float().cpu().numpy()
		b = lin.bias.detach().float().cpu().numpy()
		w2, b2 = refold_first_layer(w, b, self.shift, self.scale, shift, scale)
		with self.torch.no_grad():
			lin.weight.copy_(self.torch.from_numpy(w2).to(lin.weight.device))
			lin.bias.copy_(self.torch.from_numpy(b2).to(lin.bias.device))

	def __call__(self, feats, targets, n: int, in_dim: int, out_dim: int, round_idx: int, seg=None):
		"""dagger_train_mlp's fit callback: aggregate, refit stats, fit, snapshot, return the head.
		`seg` (controller ABI 84): each record's rollout id; required when smooth_lambda > 0."""
		if (in_dim, out_dim) != (self.in_dim, self.out_dim):
			raise ValueError(f"fit callback dims ({in_dim}, {out_dim}) != fitter ({self.in_dim}, {self.out_dim})")
		if seg is None and float(self.cfg.smooth_lambda) > 0.0 and n > 0:
			raise ValueError("fit callback: smooth_lambda > 0 needs the per-record rollout ids (controller ABI >= 84)")
		self._append(feats, targets, n, seg)
		if self.n_records == 0:
			self._snapshot(round_idx)
			return None
		x, y = self._feats[0], self._targets[0]
		self._refit_norm(x)
		loss = self._fit(x, y, self._seg[0] if self._seg else None)
		self.n_fits += 1
		self.fit_log.append(dict(round=int(round_idx), n=int(self.n_records), loss=float(loss)))
		self._snapshot(round_idx)
		return self.payload().rust_tuple()

	def _append(self, feats, targets, n: int, seg=None) -> None:
		"""Aggregate the round's new records (kept as ONE array each, record order = arrival).
		CTRL-110: `seg` is relabelled to GLOBAL rollout ids (every maximal run of equal ids in this
		round's records = one rollout gets a fresh id), so pairs never straddle rounds or folds."""
		if n > 0:
			self._feats.append(np.asarray(feats, dtype=np.float32).reshape(n, self.in_dim).copy())
			self._targets.append(np.asarray(targets, dtype=np.float32).reshape(n, self.out_dim).copy())
			if seg is not None:
				s = np.asarray(seg).reshape(n)
				run = np.concatenate([[0], np.cumsum(s[1:] != s[:-1])]).astype(np.int64)
				self._seg.append(run + self._seg_next)
				self._seg_next = int(run[-1]) + self._seg_next + 1
			self.n_records += n
		if len(self._feats) > 1:
			self._feats, self._targets = [np.concatenate(self._feats)], [np.concatenate(self._targets)]
		if len(self._seg) > 1:
			self._seg = [np.concatenate(self._seg)]

	def _snapshot(self, round_idx: int) -> None:
		model = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
		self._snaps[int(round_idx)] = dict(n=self.n_records, model=model, opt=copy.deepcopy(self.opt.state_dict()),
		                                   shift=self.shift.copy(), scale=self.scale.copy(), seg_next=self._seg_next)

	@staticmethod
	def best_round(iter_fitness, keep_best: bool):
		"""The Rust rule (mlp_dagger.rs = dagger_train.rs): first strict max from -inf; None if off/none."""
		best, best_fit = None, float("-inf")
		for i, f in enumerate(iter_fitness):
			if keep_best and f > best_fit:
				best, best_fit = i, f
		return best

	def end_fold(self, iter_fitness, keep_best: bool):
		"""Restore the state of the round the best-checkpoint rule kept (drops later records). -> round."""
		best = self.best_round(iter_fitness, keep_best)
		if best is not None:
			self._restore(self._snaps[best])
		self._snaps = {}
		return best

	def _restore(self, snap: dict) -> None:
		n = snap["n"]
		if self._feats:
			self._feats, self._targets = [self._feats[0][:n]], [self._targets[0][:n]]
		if self._seg:
			self._seg = [self._seg[0][:n]]
		self._seg_next = snap.get("seg_next", self._seg_next)
		self.n_records = n
		self.model.load_state_dict(snap["model"])
		self.opt.load_state_dict(snap["opt"])
		self.shift, self.scale = snap["shift"].copy(), snap["scale"].copy()

	@staticmethod
	def smooth_pairs(seg) -> np.ndarray:
		"""CTRL-110: indices i with records i and i+1 consecutive decisions of ONE rollout."""
		if seg is None or len(seg) < 2:
			return np.zeros(0, dtype=np.int64)
		s = np.asarray(seg)
		return np.nonzero(s[1:] == s[:-1])[0].astype(np.int64)

	def _fit(self, x: np.ndarray, y: np.ndarray, seg=None) -> float:
		t = self.torch
		z = (x - self.shift) * self.scale
		X = t.from_numpy(z.astype(np.float32)).to(self.device)
		Y = t.from_numpy(y.astype(np.float32)).to(self.device)
		g = t.Generator().manual_seed(int(self.cfg.seed) * 100003 + self.n_fits)
		bs = int(self.cfg.batch_size)
		lam = float(self.cfg.smooth_lambda)
		pairs = t.from_numpy(self.smooth_pairs(seg)).to(self.device) if lam > 0.0 else None
		smooth = pairs is not None and pairs.numel() > 0
		self.model.train()
		last = float("nan")
		for _ in range(int(self.cfg.epochs)):
			perm = t.randperm(X.shape[0], generator=g).to(self.device)
			pperm = t.randperm(pairs.numel(), generator=g).to(self.device) if smooth else None
			tot = t.zeros((), device=self.device)
			for b, i in enumerate(range(0, X.shape[0], bs)):
				idx = perm[i:i + bs]
				self.opt.zero_grad(set_to_none=True)
				loss = t.nn.functional.mse_loss(self.model(X[idx]), Y[idx])
				if smooth:
					j = pairs[pperm[(b * bs + t.arange(idx.numel(), device=self.device)) % pairs.numel()]]
					d = self.model(X[j + 1]) - self.model(X[j])
					loss = loss + lam * (d * d).sum(dim=1).mean()
				loss.backward()
				self.opt.step()
				tot = tot + loss.detach() * idx.numel()
			last = float(tot) / max(X.shape[0], 1)
		return last
