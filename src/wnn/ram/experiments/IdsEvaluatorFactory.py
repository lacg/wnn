"""IdsEvaluatorFactory: build a flow's IDS evaluators — the ONE construction path.

Extracted from worker._create_ids_evaluators / _create_hierarchical_ids_evaluators
(IDS-37 stage 7) so the worker and the FPGA exporter build bit-identical
evaluators from a flow's real params (dataset, split, encoding, feature
selection, neuron_sample_rate, memory_mode, OI, class weights, run seed).

Flat classification -> (optimizer_eval, test_eval): the optimizer K-folds the 80%
train; the test evaluator trains on the full 80% and reports on the held-out
partition (it shares the optimizer's Rust cache — same rows). Hierarchical ->
(s0_opt, s0_test, s1_opt, s1_test, s1_route).
"""

from __future__ import annotations

from typing import Callable

from wnn.ram.experiments.IdsEvaluatorSettings import IdsEvaluatorSettings


class IdsEvaluatorFactory:

	def __init__(self, log: Callable[[str], None]):
		self._log = log

	def create(self, params: dict) -> tuple:
		s = IdsEvaluatorSettings.from_params(params)
		dataset = self.load(s)
		if s.fold_rotation and s.classification == "hierarchical":
			raise NotImplementedError("ids_fold_rotation=true is plumbed for flat classification only (not hierarchical)")
		if s.neuron_cache and s.classification == "hierarchical":
			raise NotImplementedError("ids_neuron_cache=true is plumbed for flat classification only (not hierarchical)")
		evaluators = self._hierarchical(dataset, s) if s.classification == "hierarchical" else self.flat(dataset, s)
		self._attach_receptive_fields(self.receptive_fields(dataset, s), evaluators)
		self._attach_connectivity_prior(self.connectivity_prior(dataset, s), evaluators)
		self._attach_focused_graft(dataset, s, evaluators)
		return evaluators

	# ------------------------------------------------------------------ focused graft

	def focused_graft(self, dataset, s: IdsEvaluatorSettings) -> tuple:
		"""IDS-86: (FocusedGraft, SeparatingBitSelector) over the dataset's encoded bits, or
		(None, None) with the graft off (nothing built, no RNG draw)."""
		g = s.graft
		if g is None:
			return None, None
		from wnn.ids.graft_strata_map import GraftStrataMap
		from wnn.ids.separating_bit_selector import SeparatingBitRule, SeparatingBitSelector
		from wnn.ram.strategies.connectivity.focused_graft import FocusedGraft, GraftPool, GraftReplaceRule
		strata_map = GraftStrataMap.load(g.strata_map, s.dataset_name, g.strata)
		selector = SeparatingBitSelector(strata_map, dataset, SeparatingBitRule(g.bit_rule))
		graft = FocusedGraft(strata_map.names, strata_map.anchor_bits(dataset.encoder), dataset.X_train.total_bits,
			g.anchor_bits, GraftPool(g.pool), GraftReplaceRule(g.replace_rule), g.seed,
			strata_map.quota_groups(dataset.encoder, g.feature_quota))
		self._log(f"[GRAFT] {strata_map.provenance()} rule={g.bit_rule} search={g.search} select={g.select} "
			f"fpr_margin={g.fpr_margin} {graft.provenance()}")
		return graft, selector

	def _attach_focused_graft(self, dataset, s: IdsEvaluatorSettings, evaluators: tuple) -> None:
		"""The OPTIMIZER evaluator carries the graft (it owns the K-fold partition)."""
		graft, selector = self.focused_graft(dataset, s)
		if graft is not None:
			evaluators[0].set_focused_graft(graft, selector, s.graft)

	# ------------------------------------------------------------------ receptive fields

	def receptive_fields(self, dataset, s: IdsEvaluatorSettings):
		"""ids_receptive_fields="family" -> the flow's ReceptiveFields over the
		dataset's ACTUAL encoded bits (dedupe on/off, flag bits); "off" -> None."""
		if s.receptive_fields == "off":
			return None
		from wnn.ids.feature_families import FAMILY_MAP_VERSION, bit_families, family_file, host_bits
		from wnn.ram.strategies.connectivity.receptive_fields import ReceptiveFields
		hosting = host_bits(s.max_bits, s.rf_cross)
		bit_family, names, merges = bit_families(dataset.encoder, dataset.X_train.total_bits, s.dataset_name, hosting)
		rf = ReceptiveFields(bit_family=tuple(bit_family), family_names=tuple(names), cross=s.rf_cross,
			version=FAMILY_MAP_VERSION, source=family_file(s.dataset_name).name, merges=tuple(merges),
			host_bits=hosting)
		self._log(rf.provenance())
		return rf

	@staticmethod
	def _attach_receptive_fields(rf, evaluators: tuple) -> None:
		"""Every evaluator of the flow carries it: the optimizers drive the GA/TS/
		genesis search; the test / route evaluators only score (never project)."""
		if rf is None:
			return
		for evaluator in evaluators:
			evaluator.set_receptive_fields(rf)

	# ------------------------------------------------------------------ connectivity prior

	def connectivity_prior(self, dataset, s: IdsEvaluatorSettings):
		"""ids_connectivity_prior (ABI 35, IDS-97) -> the flow's ConnectivityPrior over the
		dataset's encoded bits (train-only RF importance, seeded by the flow seed, cached
		on disk); "off" -> None (nothing fitted, no RNG draw)."""
		if s.connectivity_prior == "off":
			return None
		if s.streaming:
			raise NotImplementedError("ids_connectivity_prior needs the in-memory TRAIN matrix (the RF fit); "
				"ids_streaming=True is not plumbed (IDS-97: raise before flying a streaming prior arm)")
		from wnn.ids.connectivity_prior_fit import fit_train_importance, prior_weights
		from wnn.ram.strategies.connectivity.connectivity_prior import ConnectivityPrior
		fit = fit_train_importance(dataset, s.seed, self._log)
		source = f"{'cache' if fit.cache_hit else 'fit'}:{fit.cache_file.name}"
		prior = ConnectivityPrior(mode=s.connectivity_prior, weights=tuple(prior_weights(fit.importance,
			s.connectivity_prior, s.seed).tolist()), seed=s.seed, n_train_rows=fit.n_train_rows, source=source)
		self._log(prior.provenance())
		if s.receptive_fields != "off":
			self._log("  [PRIOR] note: with ids_receptive_fields='family' the family projection re-draws its "
				"out-of-family repairs UNIFORMLY inside the family (the prior shapes the first draw only)")
		return prior

	@staticmethod
	def _attach_connectivity_prior(prior, evaluators: tuple) -> None:
		"""Every evaluator carries it (the optimizers drive the search; the others only score)."""
		if prior is None:
			return
		for evaluator in evaluators:
			evaluator.set_connectivity_prior(prior)

	# ------------------------------------------------------------------ dataset

	def load(self, s: IdsEvaluatorSettings):
		"""The flow's dataset (split, encoding, feature selection, storage)."""
		self._check_streaming(s)
		raw = " RAW" if s.is_raw_data else ""
		streaming = " (streaming)" if s.streaming else ""
		self._log(f"Loading {s.dataset_name}{raw}{streaming} dataset (classification={s.classification}, split={s.split}, "
			f"feature_selection={s.feature_selection}, invalid_encoding={s.invalid_encoding}, encoded_storage={s.encoded_storage}, "
			f"encoding_dedupe={'on' if s.encoding_dedupe else 'off'}, feature_ranking={s.feature_ranking}, "
			f"cut_method={s.cut_method})...")
		from wnn.ids import load_ids_dataset
		dataset = load_ids_dataset(
			s.dataset_name, n_bits=s.n_bits, split=s.split, feature_selection=s.feature_selection,
			rest_bits=s.rest_bits, raw=s.ids_raw, invalid_encoding=s.invalid_encoding,
			auto_max_bits=s.auto_max_bits, encoded_storage=s.encoded_storage,
			storage_dir=s.encoded_storage_dir, streaming=s.streaming,
			streaming_chunk_size=s.streaming_chunk_size, encoding_dedupe=s.encoding_dedupe,
			feature_ranking=s.feature_ranking, cut_method=s.cut_method, cut_seed=s.seed,
			**self._retain_kwargs(s),
		)
		self._attach_prefetch(dataset, s)
		return dataset

	@staticmethod
	def _retain_kwargs(s: IdsEvaluatorSettings) -> dict:
		"""retain_train_columns only when the graft asks (off = today's call, verbatim)."""
		cols = s.retain_train_columns
		return {"retain_train_columns": cols} if cols else {}

	@staticmethod
	def _check_streaming(s: IdsEvaluatorSettings) -> None:
		"""Streaming v1 constraints (K-fold is auto-handled by IDSEvaluator since F7)."""
		if not s.streaming:
			return
		if not s.dataset_name.startswith("ciciot2023"):
			raise NotImplementedError(
				f"ids_streaming=True only supports ciciot2023* datasets in v1 (got dataset_name={s.dataset_name!r}). "
				f"cicids2017 and unsw-nb15 streaming variants are tracked as follow-up work.")
		if s.encoded_storage != "memory":
			raise NotImplementedError(
				f"ids_streaming=True is incompatible with encoded_storage={s.encoded_storage!r}; "
				f"streaming and memmap are alternative ways to bound memory.")
		if s.encoding_dedupe:
			raise NotImplementedError(
				"ids_streaming=True is incompatible with ids_encoding_dedupe='on' (the deduped encoder "
				"needs exact train counts; the streaming encoder fits by t-digest).")
		if s.cut_method != "quantile":
			raise NotImplementedError(
				f"ids_streaming=True is incompatible with ids_cut_method={s.cut_method!r} (supervised cuts "
				"are fitted on the full train rows + labels; the streaming encoder fits by t-digest).")

	@staticmethod
	def _attach_prefetch(dataset, s: IdsEvaluatorSettings) -> None:
		"""Phase F10: memmap page-cache warm mode, read by IDSEvaluator."""
		try:
			dataset.memmap_prefetch_mode = s.memmap_prefetch
		except AttributeError:
			pass  # frozen dataclass — IDSEvaluator falls back to its default

	# ------------------------------------------------------------------ flat

	def flat(self, dataset, s: IdsEvaluatorSettings) -> tuple:
		"""(optimizer_eval, test_eval) for flat (binary / multi) classification."""
		binary = s.classification == "binary"
		y_train = dataset.y_train_binary if binary else dataset.y_train_multi
		y_test = dataset.y_test_binary if binary else dataset.y_test_multi
		classes = 2 if binary else len(dataset.category_names)
		self._log(f"  Train: {len(y_train):,} examples, Test: {len(y_test):,} examples, "
			f"Classes: {classes}, Features: {dataset.X_train.shape[1]}")
		self._log("Using 80/20 split: K-fold on 80% train, 20% val for reporting only")
		optimizer = self._optimizer(dataset, s)
		test = self._test(dataset, s, getattr(optimizer, "_cache", None))
		self._set_fitness_weights(s, optimizer, test)
		return optimizer, test

	def _optimizer(self, dataset, s: IdsEvaluatorSettings):
		kfold = f", k_folds={s.k_folds}" if s.k_folds > 1 else ""
		kfpg = f", kfold_per_gen={s.kfold_per_gen}" if s.kfold_per_gen > 1 else ""
		self._log(f"Creating optimizer IDSEvaluator ({len(dataset.X_train):,} train / "
			f"{len(dataset.X_test):,} eval, {s.num_parts} parts{kfold}{kfpg})...")
		sc = ", single-cluster" if s.single_cluster else ""
		self._log(f"  neuron_sample_rate={s.neuron_sample_rate}, balance_classes={s.balance_classes}{sc}")
		us = ", undersample" if s.undersample_majority else ""
		self._log(f"  undersample_majority={s.undersample_majority}{us}")
		if s.calib_sample > 0:
			self._log(f"  ids_calib_sample={s.calib_sample:,}: search thresholds calibrate on a fixed stratified "
				"train subsample (test-evaluation thresholds use every row)")
		if s.search_threshold != "train_calib":
			self._log(f"  ids_search_threshold={s.search_threshold}: each genome x fold search threshold is the "
				"F1-optimal one on that fold's held-out scores (two-cluster: the margin_val_cal-rule benign-margin "
				"tau of that fold's held-out margins; test-evaluation thresholds unchanged)")
		if s.fold_rotation:
			self._log("  ids_fold_rotation=true: the K-fold partition of the TRAIN rows is re-drawn every GA "
				"generation (generation 0 = the fixed folds); carried elites + incumbent are re-scored on it")
		if s.reward_refine is not None:
			self._log(f"  ids_cell_trainer=reward_refine {s.reward_refine.key()}: every genome's supervised memory is "
				"refined by the reward-write rule on its own train rows (K-fold: the 4 train folds)")
		if s.neuron_cache:
			self._log(f"  ids_neuron_cache=true (cap {s.neuron_cache_gb:g} GB): the K-fold fitness trains only "
				"uncached neurons and scores genomes from cached held-out bits (bit-identical results)")
		return self._evaluator(dataset, s, s.num_parts, s.k_folds, s.kfold_per_gen, None, s.calib_sample,
			s.fold_rotation, s.neuron_cache, s.search_threshold)

	def _test(self, dataset, s: IdsEvaluatorSettings, shared_cache):
		"""Full 80% train -> held-out report. Reuses the optimizer's Rust cache (M2:
		same dataset, ~19 GB saved); None in streaming mode -> builds its own."""
		balance = ", balanced" if s.balance_classes else ""
		share = ", shared cache" if shared_cache is not None else ""
		self._log(f"Creating test IDSEvaluator ({len(dataset.X_train):,} train / "
			f"{len(dataset.X_test):,} eval, 1 part{balance}{share})...")
		return self._evaluator(dataset, s, 1, 1, 1, shared_cache)

	@staticmethod
	def _evaluator(dataset, s: IdsEvaluatorSettings, num_parts: int, k_folds: int, kfold_per_gen: int, reuse_cache,
			calib_sample: int = 0, fold_rotation: bool = False, neuron_cache: bool = False,
			search_threshold: str = "train_calib"):
		"""One flat IDSEvaluator with the flow's training settings (k_folds=1,
		kfold_per_gen=1, reuse_cache=None for the test evaluator; the GA-fitness fold
		rule ids_offspring_folds rides along). `calib_sample` (ids_calib_sample) is
		the OPTIMIZER's only: the test evaluator shares its cache but never sets it,
		and its full-train test-evaluation calls ignore it in Rust anyway. `fold_rotation`
		(ids_fold_rotation) is the OPTIMIZER's only, like calib_sample: the test
		evaluator never touches folds. `neuron_cache` (ids_neuron_cache) is the
		OPTIMIZER's only too: it serves the K-fold fitness calls, and the test
		evaluator (which shares the Rust cache) makes none. `search_threshold`
		(ids_search_threshold) is the OPTIMIZER's only, like calib_sample: it is set on the
		shared Rust cache and read only by the K-fold fitness calls."""
		from wnn.ram.architecture.ids_evaluator import IDSEvaluator
		return IDSEvaluator(
			dataset=dataset, classification=s.classification, num_parts=num_parts,
			empty_value=s.empty_value, memory_mode=s.memory_mode, seed=s.seed, run_seed=s.run_seed,
			coverage_aware=s.coverage_aware, write_rule=s.write_rule, vote_share=s.vote_share,
			num_negatives=s.num_negatives,
			two_cluster_fitness_f1=s.two_cluster_fitness_f1, offspring_folds=s.offspring_folds,
			neuron_sample_rate=s.neuron_sample_rate, k_folds=k_folds, kfold_per_gen=kfold_per_gen,
			balance_classes=s.balance_classes, single_cluster=s.single_cluster,
			undersample_majority=s.undersample_majority, flip_labels=s.flip_labels,
			class_weight_multiplier=s.class_weight_multiplier, reuse_cache=reuse_cache,
			calib_sample=calib_sample, search_threshold=search_threshold, fold_rotation=fold_rotation,
			neuron_cache=neuron_cache, neuron_cache_gb=s.neuron_cache_gb,
			reward_refine=s.reward_refine,
		)

	def _set_fitness_weights(self, s: IdsEvaluatorSettings, *evaluators) -> None:
		"""Single-cluster threshold sweep maximizes the flow's fitness, not F1."""
		w_ce, w_f1, w_fpr, w_acc = s.fitness_weights
		if not (s.single_cluster and (w_f1 > 0 or w_fpr > 0 or w_acc > 0)):
			return
		self._log(f"  Fitness threshold: CE={w_ce}, F1={w_f1}, FPR={w_fpr}, Acc={w_acc}")
		for evaluator in evaluators:
			evaluator.set_fitness_weights(w_ce, w_f1, w_fpr, w_acc)

	# ------------------------------------------------------------------ hierarchical

	def _hierarchical(self, dataset, s: IdsEvaluatorSettings) -> tuple:
		"""S0 binary gate (all flows) + S1 attack-type classifier (attack flows),
		plus S1-route: same S1 training, the WHOLE test partition (S0-routed rows)."""
		from wnn.ids import create_attack_only_dataset
		self._log("── S0: Binary (Normal vs Attack) ──")
		self._log(f"  Train: {len(dataset.y_train_binary):,}, Test: {len(dataset.y_test_binary):,}, Classes: 2")
		s0_opt, s0_test = self._stage_pair(dataset, s, "binary", "S0")
		self._log("── S1: Attack Classification (9 types) ──")
		s1_opt, s1_test = self._stage_pair(create_attack_only_dataset(dataset), s, "multi", "S1")
		s1_route = self._s1_route(dataset, s)
		return s0_opt, s0_test, s1_opt, s1_test, s1_route

	def _stage_pair(self, dataset, s: IdsEvaluatorSettings, classification: str, label: str) -> tuple:
		from wnn.ids import split_train_validation
		train_val, test_ds = split_train_validation(dataset, val_fraction=s.val_fraction, seed=s.seed)
		kfold = f", k_folds={s.k_folds}" if s.k_folds > 1 else ""
		self._log(f"  {label} optimizer: {len(train_val.X_train):,} train / {len(train_val.X_test):,} eval, {s.num_parts} parts{kfold}")
		opt = self._stage_evaluator(train_val, s, classification, s.num_parts, s.k_folds,
			self._stage_kfold_per_gen(s))
		classes = f", Classes: {len(dataset.category_names)}" if classification == "multi" else ""
		self._log(f"  {label} test: {len(test_ds.X_train):,} train / {len(test_ds.X_test):,} eval{classes}")
		return opt, self._stage_evaluator(test_ds, s, classification, 1, 1, 1)

	def _s1_route(self, dataset, s: IdsEvaluatorSettings):
		"""Same attack-only TRAIN, full test partition: its own eval metrics are
		meaningless (benign rows included) and must never be reported."""
		from wnn.ids import create_attack_only_dataset, split_train_validation
		route = create_attack_only_dataset(dataset, keep_full_test=True)
		_, route_ds = split_train_validation(route, val_fraction=s.val_fraction, seed=s.seed)
		self._log(f"  S1 route: {len(route_ds.X_train):,} train / {len(route_ds.X_test):,} eval "
			f"(full test partition, for S0-routed scoring)")
		return self._stage_evaluator(route_ds, s, "multi", 1, 1, 1)

	@staticmethod
	def _stage_kfold_per_gen(s: IdsEvaluatorSettings) -> int:
		"""Folds per generation of a hierarchical stage optimizer: the flow's
		(== k_folds, every fold) under the strict ids_offspring_folds='all'; the
		historical single fold under 'phase' (stages never got kfold_per_gen
		before 16/10/2026, so they ran IDSEvaluator's default of 1)."""
		return s.kfold_per_gen if s.offspring_folds == "all" else 1

	@staticmethod
	def _stage_evaluator(dataset, s: IdsEvaluatorSettings, classification: str, num_parts: int, k_folds: int,
			kfold_per_gen: int):
		"""Hierarchical stages take only the shared training settings (no
		single-cluster / undersample / class-weight knobs — as before) plus
		the GA-fitness fold rule (ids_offspring_folds)."""
		from wnn.ram.architecture.ids_evaluator import IDSEvaluator
		return IDSEvaluator(
			dataset=dataset, classification=classification, num_parts=num_parts,
			empty_value=s.empty_value, memory_mode=s.memory_mode, seed=s.seed, run_seed=s.run_seed,
			coverage_aware=s.coverage_aware, write_rule=s.write_rule, vote_share=s.vote_share,
			num_negatives=s.num_negatives,
			neuron_sample_rate=s.neuron_sample_rate, k_folds=k_folds, balance_classes=s.balance_classes,
			kfold_per_gen=kfold_per_gen, offspring_folds=s.offspring_folds,
		)
