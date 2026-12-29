"""
Resolve IDS flow params to the values the worker ACTUALLY trains/scores with.

Single source for the resolutions that were inlined (and duplicated) in
worker._create_ids_evaluators / _create_hierarchical_ids_evaluators. The
test-cache key (test_cache_key.py) uses the SAME resolvers, so the
key always describes the configuration that really ran — absent, explicit and
unrecognised memory_mode strings that all train as QUAD_WEIGHTED share a key;
anything that trains differently never does.
"""

from types import MappingProxyType
from typing import Optional

# memory_mode string -> EvalSettings.memory_mode code (IDSCacheWrapper.set_memory_mode).
IDS_MEMORY_MODE_CODES = MappingProxyType({
	"TERNARY": 0, "QUAD_BINARY": 1, "QUAD_WEIGHTED": 2, "BINARY": 3, "QSR": 4, "PLN": 5,
})
DEFAULT_MEMORY_MODE = "QUAD_WEIGHTED"
# Modes the LM evaluators (BitwiseEvaluator / MultiStageEvaluator) implement.
LM_MEMORY_MODES = frozenset({"TERNARY", "QUAD_BINARY", "QUAD_WEIGHTED", "BINARY"})

# Datasets that are raw by construction: their invalid-encoding default is single_bit.
RAW_BY_CONSTRUCTION_DATASETS = frozenset({
	"ciciot2023_canonical", "ciciot2023_neto_full", "ciciot2023_neto_subsample",
})


def resolve_memory_mode(params: dict, allowed: "frozenset[str] | None" = None) -> str:
	"""Canonical memory-mode name. Absent or None -> QUAD_WEIGHTED.

	An unrecognised name (a typo, wrong case) RAISES. The historical
	`map.get(mode_str, 2)` fallback silently trained QUAD under the flow's own
	label; no flow in the DB ever relied on it (16/10/2026 check). `allowed`
	narrows the set for paths that implement only some modes (LM evaluators)."""
	mode = params.get("memory_mode")
	if mode is None:
		return DEFAULT_MEMORY_MODE
	valid = IDS_MEMORY_MODE_CODES.keys() if allowed is None else allowed
	if mode not in valid:
		raise ValueError(f"memory_mode={mode!r} is not one of {sorted(valid)}")
	return mode


# ids_write_rule values (IDSCacheWrapper.set_write_rule). "lattice" = each
# mode's own writer (BINARY Set, TERNARY/PLN TRUE-wins lattice); "vote" = the
# majority-vote writer, which exists only for those three modes.
WRITE_RULES = frozenset({"lattice", "vote"})
DEFAULT_WRITE_RULE = "lattice"
VOTE_MODES = frozenset({"BINARY", "TERNARY", "PLN"})


def resolve_write_rule(params: dict) -> str:
	"""Canonical ids_write_rule. Absent/None -> "lattice" (bit-identical to every
	flow queued before ABI 19). Unknown values and "vote" on a mode without a
	vote writer (the QUAD family tallies through its own OI counters) raise —
	a typo or a silently ignored selector would mislabel an A/B arm."""
	rule = params.get("ids_write_rule") or DEFAULT_WRITE_RULE
	if rule not in WRITE_RULES:
		raise ValueError(f"ids_write_rule={rule!r}: expected one of {sorted(WRITE_RULES)}")
	mode = resolve_memory_mode(params)
	if rule == "vote":
		require_vote_mode(mode, "ids_write_rule")
	return rule


def require_vote_mode(mode: str, label: str) -> None:
	"""THE vote-writer mode gate, shared by the IDS flow param (ids_write_rule) and
	the controller CLI (phased_ga --write-rule vote, CTRL-46): only the direct-write
	modes have a vote writer; the 4-state family tallies through its own lattice."""
	if mode not in VOTE_MODES:
		raise ValueError(
			f"{label}='vote' needs memory_mode in {sorted(VOTE_MODES)}; got {mode} "
			"(the 4-state modes already train through vote-tallying OI counters)"
		)


# ids_vote_share (IDS-56, worker ABI 28): the MIN-SHARE theta of the vote writer.
# An own-class visit weighs (1 - theta), any other visit theta (times the usual
# class weight); a cell commits TRUE iff the weighted tally is > 0. theta = 0.5
# is the plain majority vote (bit-identical to "vote" without the param). The
# accelerator holds theta as an exact integer ratio on a 1/100 grid, so off-grid
# values are rejected here rather than silently rounded there.
VOTE_SHARE_GRID = 100
VOTE_SHARE_MAJORITY = 0.5


def resolve_vote_share(params: dict) -> Optional[float]:
	"""Canonical ids_vote_share theta, or None (absent/None = the plain vote,
	or no vote at all). Raises when set without ids_write_rule='vote', when not
	a real number, outside (0, 0.5], or off the 1/100 grid — a mislabelled A/B
	arm is worse than a refused flow."""
	theta = params.get("ids_vote_share")
	if theta is None:
		return None
	if resolve_write_rule(params) != "vote":
		raise ValueError(f"ids_vote_share={theta!r} is only valid with ids_write_rule='vote'")
	return validate_vote_share(theta, "ids_vote_share")


def validate_vote_share(theta, label: str) -> float:
	"""THE min-share theta validation, shared by the IDS flow param (ids_vote_share)
	and the controller CLI (phased_ga --vote-share, CTRL-46): a real number in
	(0, 0.5] on the 1/100 grid (ram_core VoteShare::from_theta refuses the same set),
	returned snapped to the grid."""
	if isinstance(theta, bool) or not isinstance(theta, (int, float)):
		raise ValueError(f"{label}={theta!r}: expected a number in (0, 0.5]")
	theta = float(theta)
	if not (0.0 < theta <= VOTE_SHARE_MAJORITY):
		raise ValueError(f"{label}={theta!r}: expected a number in (0, 0.5]")
	steps = theta * VOTE_SHARE_GRID
	if abs(steps - round(steps)) > 1e-6:
		raise ValueError(f"{label}={theta!r}: must be a multiple of 1/{VOTE_SHARE_GRID}")
	return round(steps) / VOTE_SHARE_GRID


# ids_two_cluster_fitness_f1 values (IDSCacheWrapper.set_two_cluster_fitness_f1):
# which F1 a binary TWO-cluster search reports to the GA fitness calculators and
# the patience tracker. "macro" = the 2-class macro F1 (today, bit-identical);
# "attack" = the attack class's F1.
TWO_CLUSTER_FITNESS_F1 = frozenset({"macro", "attack"})
DEFAULT_TWO_CLUSTER_FITNESS_F1 = "macro"


def resolve_two_cluster_fitness_f1(params: dict) -> str:
	"""Canonical ids_two_cluster_fitness_f1. Absent/None -> "macro". Unknown
	values raise; so does any non-default value on a flow that is not binary
	two-cluster (ids_classification='binary', ids_single_cluster=false) — there
	the selector would silently do nothing and mislabel the arm."""
	value = params.get("ids_two_cluster_fitness_f1") or DEFAULT_TWO_CLUSTER_FITNESS_F1
	if value not in TWO_CLUSTER_FITNESS_F1:
		raise ValueError(
			f"ids_two_cluster_fitness_f1={value!r}: expected one of {sorted(TWO_CLUSTER_FITNESS_F1)}"
		)
	two_cluster_binary = (
		params.get("ids_classification", "binary") == "binary"
		and not bool(params.get("ids_single_cluster", False))
	)
	if value != DEFAULT_TWO_CLUSTER_FITNESS_F1 and not two_cluster_binary:
		raise ValueError(
			f"ids_two_cluster_fitness_f1={value!r} applies to binary two-cluster flows only "
			"(ids_classification='binary', ids_single_cluster=false); got "
			f"ids_classification={params.get('ids_classification', 'binary')!r}, "
			f"ids_single_cluster={bool(params.get('ids_single_cluster', False))}"
		)
	return value


def resolve_calib_sample(params: dict) -> int:
	"""Canonical ids_calib_sample: rows the single-cluster search threshold is
	calibrated on (IDSCacheWrapper.set_calib_sample). Absent/None -> 0 (every
	row, bit-identical). Negative or non-integer values raise; so does a
	non-zero value on a flow that is not binary single-cluster
	(ids_classification='binary', ids_single_cluster=true) — the search
	threshold sweep only exists there, so the arm would be mislabelled."""
	value = params.get("ids_calib_sample")
	if value is None:
		return 0
	if isinstance(value, bool) or not isinstance(value, int) or value < 0:
		raise ValueError(f"ids_calib_sample={value!r}: expected a non-negative integer row count")
	single_cluster_binary = (
		params.get("ids_classification", "binary") == "binary"
		and bool(params.get("ids_single_cluster", False))
	)
	if value > 0 and not single_cluster_binary:
		raise ValueError(
			f"ids_calib_sample={value} applies to binary single-cluster flows only "
			"(ids_classification='binary', ids_single_cluster=true); got "
			f"ids_classification={params.get('ids_classification', 'binary')!r}, "
			f"ids_single_cluster={bool(params.get('ids_single_cluster', False))}"
		)
	return value


# ids_search_threshold values (IDS-98 fix 2; single-cluster worker ABI 37, binary
# two-cluster ABI 38): where the binary K-fold GA fitness puts each genome's decision
# threshold. "train_calib" = today's path, bit-identical: single-cluster, swept on the
# K-1 train folds / ids_calib_sample rows (fitness-weighted when the flow sets fitness
# weights); two-cluster, the argmax of the attack vs normal memories (benign-margin
# tau = 0). "heldout_f1opt" = single-cluster, the F1-optimal threshold (F1 only) on that
# fold's held-out scores, ce/acc/f1/fpr all computed there; two-cluster, tau chosen by the
# report's margin_val_cal rule (the 2-class macro-F1 optimum of the benign-margin sweep)
# on that fold's held-out margins, acc/f1 (ids_two_cluster_fitness_f1)/fpr at tau, CE
# unchanged (tau-free). The GA can no longer earn fitness by moving the operating point.
# The held-out fold is part of the 80 % train partition: no val and no test row is touched.
SEARCH_THRESHOLDS = ("train_calib", "heldout_f1opt")
DEFAULT_SEARCH_THRESHOLD = "train_calib"


def resolve_search_threshold(params: dict) -> str:
	"""Canonical ids_search_threshold. Absent/None -> "train_calib" (bit-identical).
	Unknown values raise; so does "heldout_f1opt" outside its scope — a binary flow
	(ids_classification="binary": single-cluster, or two-cluster since worker ABI 38; a
	K >= 3 multi-class argmax has no single threshold) whose GA fitness is the full
	in-memory K-fold CV (ids_k_folds > 1, ids_offspring_folds="all", no streaming), and
	without ids_calib_sample (train-calibration rows, inert under the held-out rule).
	Genesis / adaptation phases follow the rule (worker ABI 39, IDS-100: their fitness is the
	same K-fold CV on train). Rust refuses the out-of-scope calls again."""
	value = params.get("ids_search_threshold")
	if value is None:
		return DEFAULT_SEARCH_THRESHOLD
	if value not in SEARCH_THRESHOLDS:
		raise ValueError(f"ids_search_threshold={value!r}: expected one of {list(SEARCH_THRESHOLDS)}")
	if value == DEFAULT_SEARCH_THRESHOLD:
		return value
	out_of_scope = [reason for reason, hit in (
		("it needs a binary flow (ids_classification='binary'; single- or two-cluster)",
			params.get("ids_classification", "binary") != "binary"),
		("it needs the K-fold fitness (ids_k_folds > 1)", params.get("ids_k_folds", 5) <= 1),
		("it needs ids_offspring_folds='all' (the legacy 'phase' rule scores neighbours on the eval set)",
			params.get("ids_k_folds", 5) > 1 and resolve_offspring_folds(params) != "all"),
		("ids_streaming is not plumbed (needs the in-memory IDS cache)", bool(params.get("ids_streaming", False))),
		("ids_calib_sample has no effect under it (no train-row calibration)", bool(params.get("ids_calib_sample"))),
	) if hit]
	if out_of_scope:
		raise ValueError(f"ids_search_threshold={value!r} is refused: " + "; ".join(out_of_scope))
	return value


def require_genesis_phase(params: dict, phase_name: str, adaptation: bool) -> None:
	"""Refuse, at flow ingestion, a genesis / adaptation phase the K-fold genesis fitness
	(worker ABI 39, IDS-100) cannot serve: it is the K-fold CV mean on the 80 % train partition
	(train on K-1 folds, score the held-out fold), so it needs ids_k_folds > 1 and the in-memory
	IDS cache. A no-op for every other phase. (Before ABI 39 the genesis evaluation scored the
	eval / TEST set — test-in-selection; there is no non-K-fold genesis path any more.)"""
	if not adaptation:
		return
	if params.get("ids_k_folds", 5) <= 1:
		raise ValueError(f"experiment {phase_name!r} is a genesis / adaptation phase: it needs the K-fold fitness "
			"(ids_k_folds > 1) — its score is the K-fold CV mean on train, never the eval (test) set")
	if params.get("ids_streaming", False):
		raise ValueError(f"experiment {phase_name!r} is a genesis / adaptation phase: ids_streaming is not plumbed "
			"(the genesis fitness needs the in-memory IDS cache)")


# ids_offspring_folds values (IDSEvaluator offspring_folds). "all" = every GA/TS
# genome's fitness is the K-fold CV mean (train on K-1 folds, score the held-out
# one, rotate, average) — the paper's protocol (sp2027 main.tex). "phase" = the
# pre-16/10/2026 behaviour, bit-identical: Rust offspring, IDS-26 immigrants and
# TS neighbours scored on ONE fold fixed for the whole phase while grid/init/
# re-eval genomes carried the mean; hierarchical stages ran single-fold.
OFFSPRING_FOLDS = frozenset({"all", "phase"})
DEFAULT_OFFSPRING_FOLDS = "all"


def resolve_offspring_folds(params: dict) -> str:
	"""Canonical ids_offspring_folds. Absent/None -> "all" (strict). Unknown
	values raise; so does "all" with an explicit ids_kfold_per_gen below
	ids_k_folds — the GA fitness would then not be the full CV mean, and
	silently widening an explicit setting would mislabel the run."""
	value = params.get("ids_offspring_folds") or DEFAULT_OFFSPRING_FOLDS
	if value not in OFFSPRING_FOLDS:
		raise ValueError(f"ids_offspring_folds={value!r}: expected one of {sorted(OFFSPRING_FOLDS)}")
	k_folds = params.get("ids_k_folds", 5)
	per_gen = params.get("ids_kfold_per_gen")
	if value == "all" and k_folds > 1 and per_gen is not None and per_gen != k_folds:
		raise ValueError(
			f"ids_offspring_folds='all' scores every genome as the {k_folds}-fold CV mean, "
			f"but ids_kfold_per_gen={per_gen}; set ids_kfold_per_gen={k_folds} (or "
			"ids_offspring_folds='phase' for the legacy single-fold search)"
		)
	return value


def resolve_fold_rotation(params: dict) -> bool:
	"""ids_fold_rotation (IDS-76, worker ABI 30): re-draw the K-fold partition of
	the TRAIN rows every GA generation. Absent/None/False -> False (today's fixed
	folds, bit-identical). Only a real bool is accepted: a string "false" would be
	truthy and silently flip the protocol. True needs the strict K-fold CV search
	(ids_k_folds > 1, ids_offspring_folds="all"); the evaluator refuses the rest
	(streaming, hierarchical)."""
	value = params.get("ids_fold_rotation")
	if value is None:
		return False
	if not isinstance(value, bool):
		raise ValueError(f"ids_fold_rotation={value!r}: expected true or false")
	if value and (params.get("ids_k_folds", 5) <= 1 or resolve_offspring_folds(params) != "all"):
		raise ValueError(
			"ids_fold_rotation=true re-draws the K-fold CV partition each generation; it needs "
			"ids_k_folds > 1 and ids_offspring_folds='all'")
	return value


DEFAULT_NEURON_CACHE_GB = 4.0


def resolve_neuron_cache(params: dict) -> bool:
	"""ids_neuron_cache (worker ABI 31): the K-fold fitness scores genomes from
	cached per-neuron held-out bits and trains only uncached neurons — same
	results. Absent/None/False -> False (today's path). Only a real bool is
	accepted. True outside the proven scope RAISES here, at flow ingestion, before
	any training: the flow-level conditions AND every way a genome's bit widths
	could come to differ or be dense (_neuron_cache_width_refusals; bits-searching
	phases are refused per experiment by require_neuron_cache_phase). The Rust
	cache refuses the same conditions again, as a ValueError."""
	value = params.get("ids_neuron_cache")
	if value is None:
		return False
	if not isinstance(value, bool):
		raise ValueError(f"ids_neuron_cache={value!r}: expected true or false")
	if value:
		_require_neuron_cache_scope(params)
	return value


def _require_neuron_cache_scope(params: dict) -> None:
	"""Every flow-level condition ids_neuron_cache=true is refused under."""
	out_of_scope = [reason for reason, hit in (
		("memory_mode must be BINARY", resolve_memory_mode(params) != "BINARY"),
		("ids_write_rule must be 'vote'", resolve_write_rule(params) != "vote"),
		("ids_single_cluster is out of scope (needs 2+ clusters)", bool(params.get("ids_single_cluster", False))),
		("hierarchical classification is not plumbed", params.get("ids_classification", "binary") == "hierarchical"),
		("ids_coverage_aware is out of scope", bool(params.get("ids_coverage_aware", False))),
		("ids_fold_rotation is out of scope", resolve_fold_rotation(params)),
		("ids_receptive_fields is out of scope", resolve_receptive_fields(params) != "off"),
		("ids_streaming is out of scope (needs the in-memory IDS cache)", bool(params.get("ids_streaming", False))),
		("ids_k_folds must be > 1 (the cache serves the K-fold fitness)", params.get("ids_k_folds", 5) <= 1),
		("neuron_sample_rate must be in (0, 1)", not 0.0 < float(params.get("neuron_sample_rate", 0.25)) < 1.0),
	) if hit] + _neuron_cache_width_refusals(params)
	if out_of_scope:
		raise ValueError("ids_neuron_cache=true is refused: " + "; ".join(out_of_scope))


# The IDS flow default for min_bits (worker._apply_ids_config reads the same).
IDS_DEFAULT_MIN_BITS = 4
# Rust adaptive SPARSE_THRESHOLD: a width at or below it is a DENSE group, which
# the neuron vote cache refuses.
NEURON_CACHE_DENSE_BITS = 12


def _neuron_cache_width_refusals(params: dict) -> list[str]:
	"""Why this flow's genomes could mix bit widths or hold a dense width — the
	cache serves ONE sparse width per genome, and the GA crosses genomes, so the
	whole flow must be one width: min_bits == max_bits > 12 and a bits_grid of
	just that width. Only then are ga_joint_mutation and a blending
	ga_crossover_bits harmless (every parent and bound is the same width — e.g.
	the fixed-80-bit flows run blend_cluster); otherwise they are named too."""
	min_bits = params.get("min_bits", IDS_DEFAULT_MIN_BITS)
	max_bits = params.get("max_bits", IDS_DEFAULT_MAX_BITS)
	grid = list(params.get("bits_grid") or [])
	reasons = []
	if min_bits != max_bits:
		reasons.append(f"min_bits={min_bits} != max_bits={max_bits} (genomes could mix bit widths; set them equal)")
	if grid and set(grid) != {max_bits}:
		reasons.append(f"bits_grid={grid} must be the single width [max_bits={max_bits}]")
	if reasons:
		reasons += _neuron_cache_width_mixers(params)
	for name in ("stage_min_bits", "stage_max_bits", "stage_bits_grid"):
		if params.get(name):
			reasons.append(f"{name}={params[name]!r} (per-stage bit widths) is out of scope")
	dense = sorted({b for b in [min_bits, max_bits, *grid] if b <= NEURON_CACHE_DENSE_BITS})
	if dense:
		reasons.append(f"min_bits / max_bits / bits_grid hold the dense width(s) {dense} "
			f"(must be > {NEURON_CACHE_DENSE_BITS})")
	return reasons


def _neuron_cache_width_mixers(params: dict) -> list[str]:
	"""The GA knobs that change a child's bit widths (named only when the flow's
	widths can differ at all)."""
	reasons = []
	if params.get("ga_joint_mutation"):
		reasons.append("ga_joint_mutation=true mutates bit widths")
	rule = params.get("ga_crossover_bits") or "inherit"
	if rule != "inherit":
		reasons.append(f"ga_crossover_bits={rule!r} blends the parents' bit widths")
	return reasons


def require_neuron_cache_phase(params: dict, phase_name: str, optimize_bits: bool, adaptation: bool) -> None:
	"""Refuse, at flow ingestion, an experiment the neuron vote cache cannot
	serve: a bits-optimizing phase (it breeds genomes of other widths) and a
	genesis / adaptation phase (it rewires and re-sizes neurons in place). A
	no-op unless ids_neuron_cache=true."""
	if not resolve_neuron_cache(params):
		return
	if optimize_bits:
		raise ValueError(f"ids_neuron_cache=true is refused: experiment {phase_name!r} has optimize_bits=true "
			"(a bits phase breeds genomes of other bit widths)")
	if adaptation:
		raise ValueError(f"ids_neuron_cache=true is refused: experiment {phase_name!r} is a genesis / adaptation "
			"phase (it changes neurons' bit widths in place)")


def resolve_neuron_cache_gb(params: dict) -> float:
	"""ids_neuron_cache_gb: byte cap (GB) of the neuron vote cache, default 4.0.
	Refused when set without ids_neuron_cache=true (it would be inert) or not a
	positive number."""
	value = params.get("ids_neuron_cache_gb")
	if value is None:
		return DEFAULT_NEURON_CACHE_GB
	if not resolve_neuron_cache(params):
		raise ValueError(f"ids_neuron_cache_gb={value!r} has no effect without ids_neuron_cache=true")
	if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
		raise ValueError(f"ids_neuron_cache_gb={value!r}: expected a positive number of GB")
	return float(value)


def resolve_k_folds(params: dict) -> int:
	"""ids_k_folds, at least 2. With one fold a flat flow has no held-out fold, so the GA
	would score every genome on the dataset's TEST rows (IDS-103). No completed flow used it."""
	folds = params.get("ids_k_folds", 5)
	if not isinstance(folds, int) or folds < 2:
		raise ValueError(f"ids_k_folds={folds!r} is refused: with fewer than 2 folds the search would score genomes on the "
			"TEST rows. Use ids_k_folds=5 (the project rule).")
	return folds


def resolve_kfold_per_gen(params: dict) -> int:
	"""ids_kfold_per_gen: explicit value, else k_folds under the strict "all"
	rule (every fold, every generation) and the historical 1 under "phase"."""
	per_gen = params.get("ids_kfold_per_gen")
	if per_gen is not None:
		return per_gen
	return params.get("ids_k_folds", 5) if resolve_offspring_folds(params) == "all" else 1


def memory_mode_code(mode: str) -> int:
	"""EvalSettings code for a canonical mode name (from resolve_memory_mode)."""
	return IDS_MEMORY_MODE_CODES[mode]


def empty_value_for(mode: str) -> float:
	"""TERNARY/PLN decode the EMPTY u-state as 0.5; every other mode uses 0.0."""
	return 0.5 if mode in ("TERNARY", "PLN") else 0.0


def resolve_invalid_encoding(params: dict) -> Optional[str]:
	"""ids_invalid_encoding with the dataset-dependent default: single_bit for
	raw data (ids_raw or a raw-by-construction dataset), else none."""
	dataset_name = params.get("ids_dataset", "unsw-nb15")
	is_raw = params.get("ids_raw", False) or dataset_name in RAW_BY_CONSTRUCTION_DATASETS
	return params.get("ids_invalid_encoding", "single_bit" if is_raw else "none")


def resolve_feature_ranking(params: dict) -> str:
	"""ids_feature_ranking (IDS-53): "legacy" (default, byte-identical) |
	"train_only" (the ranking re-derived on the flow's own train split,
	wnn/ids/feature_ranking.py). Anything else is refused."""
	from wnn.ids.feature_ranking import FEATURE_RANKINGS
	value = params.get("ids_feature_ranking", "legacy")
	if value not in FEATURE_RANKINGS:
		raise ValueError(f"ids_feature_ranking={value!r}: expected one of {FEATURE_RANKINGS}")
	return value


ENCODING_DEDUPE_VALUES = ("off", "on")


def resolve_encoding_dedupe(params: dict) -> bool:
	"""ids_encoding_dedupe (IDS-52): "off" (default, bit-identical encoding) |
	"on" (train-informative thermometer bits + exact-duplicate columns dropped).
	Anything else is refused — a typo must not silently encode the old way."""
	value = params.get("ids_encoding_dedupe", "off")
	if value not in ENCODING_DEDUPE_VALUES:
		raise ValueError(f"ids_encoding_dedupe={value!r}: expected one of {ENCODING_DEDUPE_VALUES}")
	return value == "on"


def resolve_cut_method(params: dict) -> str:
	"""ids_cut_method (IDS-70): "quantile" (default, bit-identical encoding) |
	"info_gain_mc" | "info_gain_mdl" | "xgb_splits" (supervised cuts fitted on TRAIN only;
	wnn/representations/cut_method.py). Anything else is refused."""
	from wnn.representations.cut_method import CutMethod
	value = params.get("ids_cut_method", CutMethod.QUANTILE.value)
	allowed = tuple(m.value for m in CutMethod)
	if value not in allowed:
		raise ValueError(f"ids_cut_method={value!r}: expected one of {allowed}")
	return value


# The IDS flow default for max_bits (worker._apply_ids_config reads the same).
IDS_DEFAULT_MAX_BITS = 24

RECEPTIVE_FIELDS_VALUES = ("off", "family")
DEFAULT_RF_CROSS = 0.2


def resolve_receptive_fields(params: dict) -> str:
	"""ids_receptive_fields (ABI 27): "off" (default — no projection, no RNG draw,
	bit-identical) | "family" (every neuron holds at most floor(ids_rf_cross x
	bits) connections outside its feature family; wnn/ids/feature_families.py).
	Anything else is refused — a typo must not silently run spread wiring."""
	value = params.get("ids_receptive_fields", "off")
	if value not in RECEPTIVE_FIELDS_VALUES:
		raise ValueError(f"ids_receptive_fields={value!r}: expected one of {RECEPTIVE_FIELDS_VALUES}")
	return value


def resolve_rf_cross(params: dict) -> float:
	"""ids_rf_cross (ABI 27): the out-of-family share per neuron, in [0, 0.5)
	(the family must keep the majority). Default 0.2 — the controller's CTRL-45
	value. Refused when set without ids_receptive_fields="family" (it would be
	inert) or out of range."""
	value = params.get("ids_rf_cross")
	if value is None:
		return DEFAULT_RF_CROSS
	if resolve_receptive_fields(params) == "off":
		raise ValueError(f"ids_rf_cross={value!r} has no effect with ids_receptive_fields='off'")
	if not 0.0 <= float(value) < 0.5:
		raise ValueError(f"ids_rf_cross={value!r}: must be in [0, 0.5)")
	return float(value)


CONNECTIVITY_PRIOR_VALUES = ("off", "rf_importance_train", "rf_importance_train_shuffled")


def resolve_connectivity_prior(params: dict) -> str:
	"""ids_connectivity_prior (ABI 35, IDS-97): "off" (default; unset or None too —
	uniform draws, bit-identical) | "rf_importance_train" | "rf_importance_train_shuffled"
	(see params.py). Anything else is refused — a typo must not silently fly uniform."""
	value = params.get("ids_connectivity_prior") or "off"
	if value not in CONNECTIVITY_PRIOR_VALUES:
		raise ValueError(f"ids_connectivity_prior={value!r}: expected one of {CONNECTIVITY_PRIOR_VALUES}")
	return value


def oi_env_enabled(env_value: Optional[str]) -> bool:
	"""Mirror of ram_core neuron_memory::order_independent_training_enabled():
	WNN_ORDER_INDEPENDENT_TRAIN is on iff "1" or "true" (any case)."""
	return env_value is not None and (env_value == "1" or env_value.lower() == "true")


# ── IDS-86 focused graft (worker ABI 33) ────────────────────────────────────

GRAFT_PHASE = "graft"
GRAFT_SOURCE_PHASES = ("grid_search", "ga_", "ts_")
WIDE_MIXED_MIN_ABI = 32


def resolve_graft(params: dict):
	"""The flow's GraftSettings, or None with ids_graft_strata_map='off' (default: no graft
	object, no column retention, no RNG draw). Refusals are ValueErrors (graft_settings.py)."""
	from wnn.ram.experiments.graft_settings import GraftSettings
	return GraftSettings.from_params(params)


def check_graft_phase(params: dict, phase_types: list, installed_abi: Optional[int]) -> None:
	"""Ingestion refusals that need the phase list and the wheel (design §5): a graft phase
	iff the map is on; exactly one, last; with ids_graft_source_flow it is the ONLY phase,
	otherwise a grid / GA / TS phase precedes it; and the ABI-32 guard over the candidate set."""
	g = resolve_graft(params)
	grafts = [i for i, p in enumerate(phase_types) if p == GRAFT_PHASE]
	if g is None:
		if grafts:
			raise ValueError("a 'graft' phase needs ids_graft_strata_map='strata_v1' (or another registered map)")
		return
	if len(grafts) != 1 or grafts[0] != len(phase_types) - 1:
		raise ValueError(f"ids_graft_* needs exactly one 'graft' phase, last (phases: {phase_types})")
	_check_graft_sources(g, phase_types)
	_check_graft_abi(g, params, installed_abi)


def _check_graft_sources(g, phase_types: list) -> None:
	before = phase_types[:-1]
	if g.source_flow is not None and before:
		raise ValueError(f"ids_graft_source_flow={g.source_flow}: the flow holds ONLY the graft phase (got {phase_types})")
	if g.source_flow is None and not any(p.startswith(GRAFT_SOURCE_PHASES) for p in before):
		raise ValueError(f"a 'graft' phase needs a grid / GA / TS phase before it (or ids_graft_source_flow); phases: {phase_types}")


def graft_mixes_wide(widths, min_bits: int, max_bits: int) -> bool:
	"""True when some candidate genome could mix widths in a cluster whose widest neuron is
	> 64 bits: the host's widths span [min_bits, max_bits]; a graft of width W != the host's
	width mixes (W = 48 into an 80-bit host included)."""
	mixed = min_bits != max_bits or any(w != max_bits for w in widths)
	return mixed and max([max_bits, *widths]) > 64


def _check_graft_abi(g, params: dict, installed_abi: Optional[int]) -> None:
	min_bits = int(params.get("min_bits", IDS_DEFAULT_MIN_BITS))
	max_bits = int(params.get("max_bits", IDS_DEFAULT_MAX_BITS))
	if graft_mixes_wide(g.all_widths, min_bits, max_bits) and (installed_abi is None or installed_abi < WIDE_MIXED_MIN_ABI):
		raise ValueError(
			f"graft widths {list(g.all_widths)} mix with {min_bits}-{max_bits}b hosts above 64 bits; worker ABI "
			f"{installed_abi} scores that wrongly (IDS-83 fix needs ABI >= {WIDE_MIXED_MIN_ABI}). Refused, not dropped.")


# ------------------------------------------------------------------ WNN-15 b: reward-write refinement

RW_KNOBS = MappingProxyType({
	# flow param -> (RewardRefineConfig field, type)
	"ids_rw_iterations": ("iterations", int),
	"ids_rw_pairs": ("n_pairs", int),
	"ids_rw_rows": ("rows_per_episode", int),
	"ids_rw_eps": ("eps", float),
	"ids_rw_kappa": ("kappa", int),
	"ids_rw_w_scale": ("w_scale", float),
	"ids_rw_w_max": ("w_max", int),
	"ids_rw_write_cap": ("write_cap", float),
	"ids_rw_seed": ("seed", int),
})


def resolve_cell_trainer(params: dict) -> str:
	"""ids_cell_trainer (WNN-15 b, worker ABI 36): "supervised" (absent/None, today's trainer,
	bit-identical) | "reward_refine" (supervised, then the ram_core::learn reward-write rule over
	the same train rows as a cost-aware refinement pass)."""
	from wnn.ram.strategies.learn import CellTrainerType
	value = params.get("ids_cell_trainer")
	if value is None:
		return CellTrainerType.SUPERVISED.value
	valid = [t.value for t in CellTrainerType]
	if value not in valid:
		raise ValueError(f"ids_cell_trainer={value!r}: expected one of {valid}")
	return value


def resolve_reward_refine(params: dict):
	"""The flow's RewardRefineConfig, None with ids_cell_trainer="supervised" (then every ids_rw_*
	knob is REFUSED as inert). On: refused outside its plumbed scope (streaming, hierarchical, the
	neuron vote cache, a mode other than QUAD_WEIGHTED / BINARY); ids_rw_cost is a K x K
	row-major list (row = true class) or absent (symmetric); ids_rw_seed defaults to the flow seed.
	Rust validates the numbers again against the cache's classes (ValueError)."""
	from wnn.ram.strategies.learn import CellTrainerType, RewardRefineConfig
	on = resolve_cell_trainer(params) == CellTrainerType.REWARD_REFINE.value
	set_knobs = sorted(k for k in ("ids_rw_cost", *RW_KNOBS) if params.get(k) is not None)
	if not on:
		if set_knobs:
			raise ValueError(f"{set_knobs} have no effect without ids_cell_trainer='reward_refine'")
		return None
	_require_reward_refine_scope(params)
	fields = {"seed": int(params.get("seed", 42))}
	for key, (field, kind) in RW_KNOBS.items():
		value = params.get(key)
		if value is None:
			continue
		if isinstance(value, bool) or not isinstance(value, (int, float)) or (kind is int and value != int(value)):
			raise ValueError(f"{key}={value!r}: expected {kind.__name__}")
		fields[field] = kind(value)
	return RewardRefineConfig(cost=_resolve_rw_cost(params.get("ids_rw_cost")), **fields)


def _resolve_rw_cost(value) -> Optional[tuple]:
	"""ids_rw_cost: a flat K x K list (row = true class, column = predicted), or None (symmetric)."""
	if value is None:
		return None
	if not isinstance(value, (list, tuple)) or not value or any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in value):
		raise ValueError(f"ids_rw_cost={value!r}: expected a flat K x K list of costs (row = true class)")
	k = int(round(len(value) ** 0.5))
	if k * k != len(value):
		raise ValueError(f"ids_rw_cost has {len(value)} entries: not a K x K matrix")
	return tuple(float(c) for c in value)


def _require_reward_refine_scope(params: dict) -> None:
	out_of_scope = [reason for reason, hit in (
		("memory_mode must be QUAD_WEIGHTED or BINARY", resolve_memory_mode(params) not in ("QUAD_WEIGHTED", "BINARY")),
		("hierarchical classification is not plumbed", params.get("ids_classification", "binary") == "hierarchical"),
		("ids_streaming is not plumbed (needs the in-memory IDS cache)", bool(params.get("ids_streaming", False))),
		("ids_neuron_cache scores from cached supervised bits", bool(params.get("ids_neuron_cache", False))),
	) if hit]
	if out_of_scope:
		raise ValueError("ids_cell_trainer='reward_refine' is refused: " + "; ".join(out_of_scope))


def require_reward_refine_phase(params: dict, phase_name: str, adaptation: bool) -> None:
	"""Refuse, at flow ingestion, a genesis / adaptation phase under the reward-write
	refinement: its trainer (adaptive_eval.rs) is not plumbed with the pass yet (the Rust wheel
	refuses it too). A no-op unless ids_cell_trainer='reward_refine'."""
	if adaptation and resolve_reward_refine(params) is not None:
		raise ValueError(f"ids_cell_trainer='reward_refine' is refused: experiment {phase_name!r} is a genesis / "
			"adaptation phase (its trainer is not plumbed with the reward-write pass yet)")
