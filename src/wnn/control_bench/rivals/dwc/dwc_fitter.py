"""CTRL-168 B1: the DWC's DAgger fit callback — the MlpFitter contract (mlp_fitter.py) with the DWC as the network.

Same call: __call__(feats, targets, n, in_dim, out_dim, round_idx, seg=None) appends the round's NEW records to the
AGGREGATED dataset (DAgger data aggregation across rounds AND folds), fits on all of it, snapshots, returns the head;
end_fold(iter_fitness, keep_best) restores the round the Rust best-checkpoint rule kept (MlpFitter.best_round, reused).
Differences, all the DWC's own (paper) mechanics: the input normaliser is the paper's RUNNING mean / variance updated
with each round's new records, or (CTRL-181, arch.norm "robust") the MLP's median / IQR refit on all of them (not the MLP's robust refit + refold: a thermometer cannot be refolded); the loss is MSE
of the head's affine output y on the raw-decode target (deployed clamped to [0, 1], as the MLP's linear output).
It returns the DWC wire tuple (DwcPayload.rust_tuple) that dagger_train_mlp installs as the next round's head
(controller ABI 108)."""

from __future__ import annotations

import copy

import numpy as np
import torch

from wnn.control.mlp_fitter import MlpFitter

from .disk_snapshots import DiskSnapshots
from .dwc_config import DwcConfig
from .dwc_fit_config import DwcFitConfig
from .dwc_payload import DwcPayload
from .dwc_policy import DwcPolicy


class DwcFitter:
	def __init__(self, arch: DwcConfig, fit: DwcFitConfig, in_dim: int, out_dim: int, obs: str):
		self.arch, self.fit_cfg, self.obs = arch, fit, str(obs)
		self.in_dim, self.out_dim = int(in_dim), int(out_dim)
		self.device = torch.device(fit.device)
		self.model = DwcPolicy(arch, in_dim, out_dim).to(self.device)
		self.opt = torch.optim.Adam(self.model.parameters(), lr=fit.lr, eps=fit.adam_eps, **({"fused": True} if fit.fused else {}))
		self._disk = DiskSnapshots(fit.snapshot_dir) if fit.snapshot_dir else None
		self._feats, self._targets = [], []
		self._snaps: dict = {}
		self.n_records = self.n_fits = 0
		self.fit_log: list = []

	def __call__(self, feats, targets, n: int, in_dim: int, out_dim: int, round_idx: int, seg=None):
		if (in_dim, out_dim) != (self.in_dim, self.out_dim):
			raise ValueError(f"DwcFitter: dims ({in_dim}, {out_dim}) != fitter ({self.in_dim}, {self.out_dim})")
		if n > 0:
			x = np.asarray(feats, dtype=np.float32).reshape(n, self.in_dim)
			self._append(x, np.asarray(targets, dtype=np.float32).reshape(n, self.out_dim))
			if self.arch.norm == "robust":
				self.model.norm.refit(self._feats[0])
			else:
				self.model.norm.update(torch.from_numpy(x).to(self.device))
		if self.n_records > 0:
			loss = self._fit()
			self.n_fits += 1
			self.fit_log.append(dict(round=int(round_idx), n=int(self.n_records), loss=float(loss)))
		self._snapshot(round_idx)
		return self.payload().rust_tuple() if self.n_fits else None

	def _append(self, x: np.ndarray, y: np.ndarray) -> None:
		self._feats = [np.concatenate(self._feats + [x])]
		self._targets = [np.concatenate(self._targets + [y])]
		self.n_records = self._feats[0].shape[0]

	def _fit(self) -> float:
		X = torch.from_numpy(self._feats[0]).to(self.device)
		Y = torch.from_numpy(self._targets[0]).to(self.device)
		g = torch.Generator().manual_seed(int(self.fit_cfg.seed) * 100003 + self.n_fits)
		bs = int(self.fit_cfg.batch_size)
		self.model.train()
		last = float("nan")
		for _ in range(int(self.fit_cfg.epochs)):
			perm = torch.randperm(X.shape[0], generator=g).to(self.device)
			tot = torch.zeros((), device=self.device)
			for i in range(0, X.shape[0], bs):
				idx = perm[i:i + bs]
				loss = torch.nn.functional.mse_loss(self.model(X[idx]), Y[idx])
				self.opt.zero_grad(set_to_none=True)
				loss.backward()
				self._step()
				tot = tot + loss.detach() * idx.numel()
			last = float(tot) / X.shape[0]
		return last

	def _step(self) -> None:
		"""One Adam step. The fused kernel writes the weights without bumping their version counter, which the interconnect's
		argmax cache keys on (learnable_mapping.py): bump it here, or the wiring would stay at its random start."""
		self.opt.step()
		if self.fit_cfg.fused:
			for p in self.model.parameters():
				torch.autograd.graph.increment_version(p)

	def _snapshot(self, round_idx: int) -> None:
		if self._disk is not None:
			self.opt.zero_grad(set_to_none=True)   # the gradients and the allocator's cache are as large as the weights
			if self.device.type == "mps":
				torch.mps.empty_cache()
			self._disk.save(round_idx, self.model, self.opt)
			self._snaps[int(round_idx)] = dict(n=self.n_records)
			return
		self._snaps[int(round_idx)] = dict(n=self.n_records, model=copy.deepcopy(self.model.state_dict()),
		                                   opt=copy.deepcopy(self.opt.state_dict()))

	def end_fold(self, iter_fitness, keep_best: bool):
		best = MlpFitter.best_round(iter_fitness, keep_best)
		if best is not None:
			s = self._snaps[best]
			self._feats, self._targets = [self._feats[0][:s["n"]]], [self._targets[0][:s["n"]]]
			self.n_records = s["n"]
			self._restore(best, s)
		self._snaps = {}
		if self._disk is not None:
			self._disk.clear()
		return best

	def _restore(self, best: int, s: dict) -> None:
		if self._disk is not None:
			self._disk.restore(best, self.model, self.opt)
			return
		self.model.load_state_dict(s["model"])
		self.opt.load_state_dict(s["opt"])

	def payload(self, meta: dict | None = None) -> DwcPayload:
		self.model.eval()
		return self.model.payload(self.obs, meta)
