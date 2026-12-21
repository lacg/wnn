"""CTRL-168 B1: DAgger-train a DWC head under the paired run's own training config — MlpDaggerTrainer
(wnn/control/mlp_dagger.py) with the DWC as the student: ONE controller carrying the head (controller ABI 108:
set_dwc_head), trained fold after fold by ram_controller.dagger_train_mlp with the SAME packed config (teacher, rounds,
episodes, tilt curriculum, gate, weather, plant) and the SAME fold seeds, the DwcFitter aggregating every round's records
across folds. Each fold ends on the head the Rust best-checkpoint rule kept; the fitter restores the same round
(end_fold) and the two are checked bit-identical before the next fold continues from it."""

from __future__ import annotations

from .dwc_config import DwcConfig
from .dwc_fit_config import DwcFitConfig
from .dwc_fitter import DwcFitter
from .dwc_payload import DwcPayload


class DwcDaggerTrainer:
	def __init__(self, evaluator, arch: DwcConfig, fit: DwcFitConfig, num_rounds: int | None, episodes_per_round: int | None):
		self.ev, self.arch, self.fit = evaluator, arch, fit
		self.num_rounds, self.episodes_per_round = num_rounds, episodes_per_round

	def _cfg(self):
		cfg = self.ev.packed_train_config()
		if self.num_rounds is not None:
			cfg.num_rounds = int(self.num_rounds)        # smoke shrink only
		if self.episodes_per_round is not None:
			cfg.episodes_per_round = int(self.episodes_per_round)
		return cfg

	def _controller(self):
		"""A train controller of the paired spec carrying the INITIAL (untrained) DWC; its fitter."""
		from wnn.control.evaluator import random_connectivity
		spec = self.ev.spec
		sc, oc = random_connectivity(spec, seed=0)   # never read: the head replaces the lookup
		c = self.ev.new_train_controller(spec, sc, oc)
		nf, nm = int(c.mlp_obs_dim("feat")), int(spec.num_motors)
		fitter = DwcFitter(self.arch, self.fit, nf, nm, "feat")
		fitter.payload().attach(c)
		return c, fitter

	def train(self, fold_seeds: list, log=print) -> tuple:
		"""Returns (payload, per-fold stats dicts, fitter)."""
		from wnn.control import _accel as ra
		c, fitter = self._controller()
		cfg = self._cfg()
		rg = self.ev.rg_config
		target = list(rg.target_rpy) if getattr(rg, "target_rpy", None) is not None else [0.0, 0.0, 0.0]
		stats = []
		for k, seed in enumerate(fold_seeds):
			ts = ra.dagger_train_mlp(c, cfg, fitter, target, int(seed))
			best = fitter.end_fold(list(ts.iter_fitness), bool(cfg.keep_best_checkpoint))
			self._check_kept(fitter, c, k, best)
			st = dict(fold=k, seed=int(seed), iter_fitness=list(ts.iter_fitness), iter_mean_err_deg=list(ts.iter_mean_err_deg),
			          iter_stable_rate=list(ts.iter_stable_rate), iter_records=list(ts.iter_cells_written),
			          best_round=best, records_total=fitter.n_records)
			stats.append(st)
			loss = fitter.fit_log[-1]["loss"] if fitter.fit_log else float("nan")
			log(f"[dwc-b1] fold {k + 1}/{len(fold_seeds)} seed {seed}: rounds {cfg.num_rounds} x {cfg.episodes_per_round} eps | "
			    f"round eval err {['%.2f' % e for e in st['iter_mean_err_deg']]} | best round {best} | records {fitter.n_records} | "
			    f"last fit loss {loss:.3e}")
		meta = dict(arch=vars(self.arch) | {"sizes": list(self.arch.sizes)}, fit=vars(self.fit), folds=[int(s) for s in fold_seeds],
		            rounds=int(cfg.num_rounds), episodes_per_round=int(cfg.episodes_per_round), records=fitter.n_records)
		return fitter.payload(meta), stats, fitter

	@staticmethod
	def _check_kept(fitter: DwcFitter, controller, fold: int, best) -> None:
		"""The fitter's restored state must BE the head Rust kept (every deployed table)."""
		kept = DwcPayload.from_rust(fitter.out_dim, controller.dwc_head_export(), "feat")
		if not fitter.payload().same_head(kept):
			raise RuntimeError(f"[dwc-b1] fold {fold}: fitter state at best round {best} != the DWC head Rust kept")
