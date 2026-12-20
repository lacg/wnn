"""
Single import point for the Rust accelerator (ram_accelerator).

Why this exists (docs/ARCHITECTURE_REVIEW_2026-06.md §2.2): 36 files used to
import the raw extension ad hoc, each with its own availability policy —
silent `except ImportError: <PyTorch fallback>` paths violated the
No-Python-Shortcuts rule and masked broken/stale builds (different memory-mode
semantics, missing cancel checks). This module centralizes:

- import + fail-loud policy (set WNN_ALLOW_PY_FALLBACK=1 to permit fallbacks)
- ABI version check (a stale build fails at import, not mid-experiment)
- the canonical genome flattener (was duplicated in 6 evaluators)

Usage:
	from wnn.accel import require_accel, accel_or_none, flatten_genomes

	ra = require_accel()          # raises ImportError/RuntimeError if unusable
	ra = accel_or_none()          # None if unavailable AND fallback allowed
	bits, neurons, conns = flatten_genomes(genomes)
"""

import os

# ABI contract with the installed extension. Must equal lib.rs ABI_VERSION.
# ⚠️ STAGED: the ABI-7 wheel (fitness_combine, 19/08/2026) is built and waiting;
# scripts/worker_swap flips this to 7 AS PART OF the swap. It must not move
# earlier: the CONTROLLER evaluator imports wnn.accel too (evaluator.py
# accel_or_none), so bumping ahead of the install takes down every controller
# run — measured live on the 19/08 zscore smoke, rc=1 at this very assert.
# 8 (26/08/2026): desirability_fitness_combine (docs/DESIRABILITY_FITNESS_SHAPES.md). Additive.
# 9 (26/08/2026): IDSCacheWrapper.desirability_ce_anchor/.base_rate_entropy — the
#   CE half-anchor derived from the cache's OWN train labels, so binary and
#   multiclass arms each get their own scale. Additive.
# 10 (27/08/2026): IDSCacheWrapper.desirability_ce_anchor takes NO argument —
#   the calibration is now a ram_core constant and the scale comes from the
#   cache's own labels. SIGNATURE CHANGE, not additive: an ABI-9 wheel has the
#   2-arg form and would TypeError, so the bump makes the mismatch loud.
# 11 (28/08/2026): IDSCacheWrapper.set_coverage_aware — coverage-aware scoring
#   (docs/COVERAGE_AWARE_SCORER_SPEC.md). ADDITIVE, and bumped anyway ON PURPOSE.
#   The 10-wheel lacks the method, so new Python against it raised AttributeError
#   at evaluator construction and killed flow 6010 three seconds in. The ABI
#   assert is the DESIGNED place to catch that, and it did not, because an
#   additive surface change had left the version alone. Bump on any surface
#   change, additive or not — the assert is only worth what it is kept current.
# 13 (19/09/2026, fix committed 16/09 dc801622): NO surface change — QSR (mode 4)
#   TRAINING semantics changed. The order-independent (OI) gates keyed on a literal
#   memory_mode == QUAD_WEIGHTED, so QSR silently trained on the legacy clamped-nudge
#   path (z=1 chunking, ~12x slower) with OI_INITIAL slot defaults; every OI gate now
#   asks CellMode::uses_oi_counters (QUAD_WEIGHTED / QUAD_BINARY / QSR).
#   QUAD_WEIGHTED results are bit-identical; a QSR result from an ABI-12 wheel is
#   not comparable to one from ABI 13, so a stale wheel must fail loudly.
#   Landed at the worker-idle swap in the SAME step as the wheel install (the live
#   worker's flow_runner spawns import this file from the editable tree).
# 14 (26/09/2026, WNN-1): additive surface — counter_rng_draw_u64 / _uniform / _below
#   (ram_core, same as the controller wheel). The shared GA template derives each
#   generation's seeds from them; the IDS Rust offspring generator's WALL-CLOCK seed
#   is gone, so IDS GA runs are reproducible from their seed from this ABI on.
#   Must land at a worker-idle swap together with the template Python.
# 15 (11/10/2026, IDS-26): additive — IDSCacheWrapper.search_offspring takes
#   dedupe_neurons (default False) and phase_type 5 (JOINT). Defaults are
#   bit-identical to ABI 14 (ram_core golden digests). The Python GA always passes
#   the new kwarg, so the template Python and this wheel land together at idle.
#   NOTE: the test cache pins worker_abi, so this bump re-validates.
# 16 (11/10/2026): additive — search_offspring takes dedupe_fill (default True =
#   ABI-15 behaviour; False = deduped children keep only distinct neurons). The GA
#   always passes it, so wheel + Python land together at idle. The validation
#   cache pins worker_abi, so this bump re-validates (training is unchanged).
# 17 (12/10/2026, IDS-37 stage 3): BREAKING — IDSCacheWrapper.evaluate_at_thresholds
#   returns a 5th element and evaluate_multiclass_at_thresholds a 3rd: the trained
#   genome's footprint (logical_neurons, physical_neurons, logical_cells,
#   physical_cells); IDSGenomeStreamerWrapper gains footprint(). IDSEvaluator and
#   experiment.py unpack it, so wheel + Python land together at idle. The
#   test cache pins worker_abi, so this bump re-validates.
# 18 (13/10/2026, memory fixes): no Python-visible change — bumped so the deploy
#   is identifiable. Bit-identical results, smaller working set (packed rows in
#   the GPU word layout, no-copy Metal input, folds as row indices, chunk table
#   <= 4 GiB). The test cache pins worker_abi, so this bump re-validates.
# 19 (16/10/2026): additive — IDSCacheWrapper.set_write_rule("lattice"|"vote"), the
#   per-flow MAJORITY-VOTE writer for BINARY/TERNARY/PLN (ids_write_rule); default
#   "lattice" is bit-identical to ABI 18. Also: K=2 decode modes margin_train_f1 /
#   margin_val_f1 (attack-F1 tau) for binary two-cluster validation. IDSEvaluator +
#   experiment.py land with this wheel at worker idle. The test cache pins
#   worker_abi, so this bump re-validates.
# 20 (16/10/2026): IDSGenomeStreamerWrapper takes memory_mode / run_seed /
#   coverage_aware / write_rule / fitness_weights and gains calibrate_threshold();
#   finalize_metrics takes override_threshold. Streaming flows now train and score
#   their own memory_mode (they were QUAD_WEIGHTED whatever the label), calibrate
#   the search threshold on TRAIN scores (they swept it on the scored fold), key
#   the neuron-sampling mask and the QSR/PLN coin on the global row (chunk-
#   invariant, equal to the in-memory pass), and CPU-trained dense groups carry a
#   coverage bitmap (coverage-aware was inert on them). In-memory results are
#   bit-identical to ABI 19 except the classic CPU fallback under
#   ids_coverage_aware=True. Also additive: IDSCacheWrapper.set_two_cluster_fitness_f1
#   ("macro"|"attack") + the streamer's two_cluster_fitness_f1 kwarg (binary
#   two-cluster search F1; default "macro" bit-identical). IDSEvaluator lands with
#   this wheel at worker idle. Same ABI: binary two-cluster margin_train_f1 /
#   margin_val_f1 sweep the 2-class MACRO F1 (true train_cal / val_cal twins; they
#   swept attack F1 in ABI 19) and the 'f1' alias is the macro F1 (attack_f1 kept).
#   Same ABI: IDSCacheWrapper.evaluate_genomes_kfold_mean_hybrid (the K-fold CV
#   mean, now also evaluate_batch's averaging — bit-identical) and search_offspring
#   / search_neighbors `train_folds` (+ search_neighbors `neuron_sample_rate`):
#   ids_offspring_folds="all" (default) scores offspring, immigrants and TS
#   neighbours as the CV mean; "phase" passes None = the legacy single fold.
#   The test cache pins worker_abi, so this bump re-validates.
# 21 (19/10/2026): additive — search_offspring takes crossover_bits ("inherit"
#   default, bit-identical | "blend_neuron" | "blend_cluster": the child's width is
#   drawn U[min,max] of the parents', per neuron or once per cluster). Flow param
#   ga_crossover_bits. The GA always passes it, so wheel + Python land together
#   at idle. The test cache pins worker_abi, so this bump re-validates.
#   Same ABI: search_offspring / search_neighbors take max_neurons_total (None =
#   no total cap, bit-identical) + neuron_budget_counts / neuron_budget_fit_genome
#   (flow param max_neurons_total; wnn/ram/strategies/connectivity/neuron_budget.py).
# 22 (01/11/2026, IDS-34): no surface change — a RESULTS change. The GPU marker
#   trainer addresses a neuron's slot region directly (slot = key) when its whole
#   key space fits (2^bits <= slot_capacity). The hashed claim there dropped writes
#   once z-thread duplicate-key slots filled the region, so the same genome trained
#   to a different memory on every call at b = 8 (and some b = 12, every writer).
#   Exports are bit-identical wherever the hashed table never overflowed (b >= 16
#   golden digests), so only low-bit results move. The test cache pins
#   worker_abi, so this bump re-validates.
# 23 (01/11/2026): no surface change — duplicate-aware SCORING. A collapsed
#   multiplicity export (rate 1.0, order-independent writer) is scored once per
#   DISTINCT unit, weighted by its copies (Rust adaptive/distinct_scoring.rs).
#   Bit-identical scores where admitted (QUAD / QUAD_BINARY / BINARY / TERNARY with
#   a quarter empty_value); QSR, PLN and rate < 1.0 score as before. Only per-genome
#   time moves (~83% of a 7237-shape genome was scoring). Supersedes 22.
# 24 (02/11/2026): additive — IDSCacheWrapper.set_calib_sample(sample, seed,
#   strata=None) / calib_sample() (flow param ids_calib_sample). The single-cluster
#   SEARCH fitness calibrates each genome x fold threshold on a fixed stratified
#   train subsample (Rust adaptive/calib_sample.rs). Default 0 = every row,
#   bit-identical to 23; validation thresholds never subsample. IDSEvaluator only
#   calls the setter when the flow sets the param. Supersedes 23.
# 25 (08/11/2026, IDS-50): no surface change — a RESULTS change at
#   neuron_sample_rate < 1. The training-sample mask is keyed on the neuron's
#   IDENTITY (cluster, bits, connections, duplicate ordinal; Rust
#   neuron_sample_key.rs, CPU and Metal alike), not its flat position — a neurons
#   mutation / pool-shuffle crossover no longer re-draws other neurons' subsets.
#   Rate 1.0 bit-identical to 24. The test cache pins worker_abi, so this
#   bump re-validates. Lands with the IDS-51..54 Python at a worker-idle swap.
# 26 (08/11/2026, same swap as 25): additive — search_offspring / search_neighbors
#   take max_bit_delta (flow param, 0 = auto = bit-identical; IDSEvaluator passes
#   it). Non-OI legacy-nudge training is now deterministic (CPU neuron lanes, GPU
#   z = 1) and CPU CE sums in example order — production IDS trains OI, unaffected.
# 27 (08/11/2026, IDS receptive fields): additive — search_offspring /
#   search_neighbors / evaluate_genomes_hybrid_adaptive (ABI 39: _kfold_adaptive) take rf_bit_family (None =
#   off = bit-identical, no RNG draw) + rf_cross; module functions
#   rf_project_connections / rf_neuron_fields (ram_core receptive_fields.rs) for
#   the Python creators. Flow params ids_receptive_fields / ids_rf_cross.
# 28 (09/11/2026, IDS-56 min-share vote): additive — IDSCacheWrapper.set_write_rule
#   and the IDSGenomeStreamerWrapper ctor take vote_share (flow param
#   ids_vote_share, θ ∈ (0, 0.5] on a 1/100 grid; None = the plain vote =
#   bit-identical to ABI 27). Bumped so ids_vote_share can't run on a wheel that
#   would silently train the plain vote.
# 29 (12/11/2026): write-rule consolidation — ram_core owns every per-cell write
# primitive for both wheels (cell_write.rs + common.metal wnn_*). No Python surface
# change; every IDS path bit-identical. Ships with controller ABI 50.
#   Same ABI 29 (not deployed in between): additive READ-ONLY
#   IDSCacheWrapper.export_neuron_outputs (IDS-57 arm E) — per-row per-neuron
#   cells + all-cluster scores; reached through IDSEvaluator.export_neuron_outputs.
# 30 (23/11/2026, IDS-76): additive — IDSCacheWrapper.set_fold_generation (flow param
#   ids_fold_rotation: re-draw the K-fold partition of the TRAIN rows every GA
#   generation; generation 0 = the fixed folds). Reached only through
#   IDSEvaluator.begin_generation_folds when the flag is on; every flag-off path is
#   bit-identical to ABI 29. Landed at a worker-idle swap together with this Python.
# 31 (29/11/2026, IDS neuron vote cache): additive — IDSCacheWrapper.set_neuron_cache /
#   neuron_cache_stats (flow params ids_neuron_cache + ids_neuron_cache_gb). ON: the
#   K-fold fitness trains only uncached (neuron, ordinal, fold) slots and scores every
#   genome from cached held-out bits — bit-identical; out-of-scope configurations are
#   REFUSED. Reached only through IDSEvaluator(neuron_cache=True); every flag-off path
#   is bit-identical to ABI 30. Lands at a worker-idle swap together with this Python.
# 32 (30/11/2026, mixed-width wide naming): no surface change — a RESULTS change.
#   A neuron's address name depends only on its own tuple (the -1 prefix-pad of a
#   mixed-width group is stripped before naming). ABI 12..31 scored every neuron
#   narrower than its cluster's max under the group-width hash whenever that max
#   was > 64 bits — those neurons read the miss cell. Results change ONLY for
#   genomes mixing widths in a cluster with a > 64b neuron; fixed-width and
#   all-<=64b genomes are bit-identical to ABI 31. Lands at a worker-idle swap.
# 33 (30/11/2026, IDS-86 focused graft): additive — IDSCacheWrapper.
#   evaluate_genomes_kfold_per_fold_mean_hybrid (a different genome set per fold; the
#   shared-genome K-fold mean is its special case, pinned bit for bit) and
#   train_fold_rows (the Rust K-fold partition's row indices); module functions
#   fitness_gated_bounds_combine (the ram_core viability gate with upper bounds only,
#   over any base combine incl. desirability) and fitness_parsimony_select (one_se /
#   one_sd / argmax). Every pre-33 path is bit-identical. Reached only by a flow with a
#   graft phase. Lands at a worker-idle swap AFTER the ABI-32 swap.
# 34 (01/12/2026, WNN-3 Rust fixes): neuron_budget_fit_genome / neuron_cap_fit_genome
#   raise ValueError on mismatched genome lengths (was a Rust panic); LM bitwise GPU
#   adaptation stats read cells through the mode's own semantics; bitwise GPU address
#   cap 128M (1 GB). IDS live paths bit-identical to ABI 33. Lands at a worker-idle swap.
# 35 (11/12/2026, IDS-97 connectivity prior): additive — class ConnectionPrior(weights)
#   and the search_offspring / search_neighbors kwarg connection_prior (None = uniform =
#   bit-identical). Flow param ids_connectivity_prior ("off" | "rf_importance_train" |
#   "rf_importance_train_shuffled"). Lands at a worker-idle swap together with this Python.
# 36 (12/12/2026, WNN-15 b): additive — IDSCacheWrapper.set_reward_refine / reward_refine
#   (flow params ids_cell_trainer="reward_refine" + ids_rw_*): after the supervised write, every
#   genome the cache trains gets the ram_core::learn reward-write rule over its own train rows
#   (cost-aware refinement; Rust ids_learn/). Reached only through IDSEvaluator(reward_refine=...);
#   every flag-off path is bit-identical to ABI 34 (ids57 digest + breeding, ids81 pins). Numbered
#   on top of 35: whichever lands second keeps both history entries; lands at a worker-idle swap.
# 37 (18/12/2026, IDS-98 fix 2): additive — IDSCacheWrapper.set_search_threshold /
#   search_threshold (flow param ids_search_threshold): "train_calib" (default; never calls the
#   setter) is bit-identical to 36 (Rust ids98_search_threshold_tests pins the ABI-36 rows);
#   "heldout_f1opt" puts each single-cluster K-fold fitness threshold at the F1-optimal point of
#   the fold's held-out scores (F1 only, never the weighted sweep). Lands at a worker-idle swap.
# 38 (18/12/2026, IDS-98 fix 2 two-cluster extension): set_search_threshold("heldout_f1opt") is
#   accepted on binary TWO-cluster caches (ABI 37 refused it): each genome x fold benign-margin
#   tau = the margin_val_cal rule (2-class macro-F1 optimum) on the fold's held-out margins,
#   acc/f1/fpr at tau, CE unchanged; the K-fold row's threshold slot carries tau. "train_calib"
#   stays bit-identical to 37 on single- and two-cluster caches (Rust ids98_two_cluster_tests
#   pins the ABI-37 rows). Lands at a worker-idle swap with this Python.
# 39 (19/12/2026, IDS-100 genesis on train CV): IDSCacheWrapper.evaluate_genomes_hybrid_adaptive
#   (trained one train subset and scored the TEST partition — test-in-selection) is REMOVED;
#   evaluate_genomes_kfold_adaptive(..., folds, ...) replaces it: per fold, adapt on the other
#   folds, train there and score the held-out fold with the shared K-fold scorer
#   (ids_search_threshold / two-cluster tau apply), averaged; the carried genome is adapted on the
#   full train. IDSEvaluator's genesis path calls it. Non-genesis paths unchanged (Rust ids98
#   pins). Axonogenesis-only phases now adapt. Lands at a worker-idle swap with this Python.
EXPECTED_ABI = 39

BUILD_HINT = (
	"Rebuild the accelerator: cd src/wnn/ram/strategies/accelerator && "
	"unset CONDA_PREFIX && maturin develop --release (use the wnn/ venv)"
)


def _fallback_allowed() -> bool:
	return os.environ.get("WNN_ALLOW_PY_FALLBACK", "0") == "1"


_accel = None
_import_error: Exception | None = None

try:
	import ram_accelerator as _accel_mod
	_accel = _accel_mod
except ImportError as e:  # pragma: no cover - exercised only without the ext
	_import_error = e

if _accel is not None:
	_abi = getattr(_accel, "ABI_VERSION", 0)
	if _abi != EXPECTED_ABI:
		_import_error = RuntimeError(
			f"ram_accelerator ABI mismatch: installed={_abi}, expected={EXPECTED_ABI}. "
			f"The installed extension is stale. {BUILD_HINT}"
		)
		_accel = None

AVAILABLE = _accel is not None


def require_accel():
	"""Return the accelerator module or raise loudly (no silent fallback)."""
	if _accel is None:
		raise ImportError(
			f"ram_accelerator unavailable: {_import_error}. {BUILD_HINT}"
		) from _import_error
	return _accel


_warned_fallback = False


def accel_or_none():
	"""Return the accelerator, or None ONLY if WNN_ALLOW_PY_FALLBACK=1.

	Without the escape hatch this raises — a PyTorch fallback has different
	memory-mode semantics (TERNARY vs QUAD_WEIGHTED) and must never engage
	silently (No-Python-Shortcuts rule).
	"""
	global _warned_fallback
	if _accel is not None:
		return _accel
	if _fallback_allowed():
		if not _warned_fallback:
			_warned_fallback = True
			print(
				"[WNN.ACCEL] WARNING: ram_accelerator unavailable and "
				"WNN_ALLOW_PY_FALLBACK=1 — Python fallbacks engaged. Results "
				"use different memory-mode semantics; do NOT report them. "
				f"({_import_error})"
			)
		return None
	return require_accel()


def installed_abi() -> int | None:
	"""ABI of the loaded accelerator (the trainer version), or None when it is
	unavailable/stale (Python fallback — such results must never be cached)."""
	return getattr(_accel, "ABI_VERSION", None) if _accel is not None else None


def fitness_combine(
	flat:         list[float],
	n:            int,
	weights:      list[float],
	higher:       list[bool],
	aggregation:  str,
	zrank_clamp:  float,
) -> list[float]:
	"""Combine per-metric columns into one score per genome, in the WHEEL.

	Thin passthrough to `ram_core::fitness` (worker ABI 7). The controller
	reaches the SAME ram_core code through wnn.control._accel; this is the
	worker-side door to it, so IDS and controller rank by one implementation
	rather than two that drift.

	`flat` is column-major: all n values of column 0, then column 1, ... Columns
	are NEVER pre-negated — orientation travels in `higher` (True = larger is
	better), because a negation applied at one call site and not another is the
	drift this shared combine exists to prevent.

	Raises rather than falling back: a Python re-implementation would rank
	genomes differently, and a silently different ranking is unreportable
	(No-Python-Shortcuts rule).
	"""
	accel = require_accel()
	combine = getattr(accel, "fitness_combine", None)
	if combine is None:
		raise RuntimeError(
			f"ram_accelerator exposes no fitness_combine (installed ABI "
			f"{getattr(accel, 'ABI_VERSION', 0)}, needs >= 7). {BUILD_HINT}"
		)
	return list(combine(flat, n, weights, higher, aggregation, zrank_clamp))


def desirability_fitness_combine(
	flat:         list[float],
	n:            int,
	weights:      list[float],
	shapes:       list[str],
	half_anchors: list[float],
) -> list[float]:
	"""Desirability combine (worker ABI 8; docs/DESIRABILITY_FITNESS_SHAPES.md).

	Thin passthrough to `ram_core::fitness::desirability_combine_flat` — the
	same function the controller wheel exports (ABI 25 there). score =
	Σ w·h = weighted half-lives of desirability lost, LOWER = better, ABSOLUTE
	(not pool-relative). `shapes[c]` ∈ {"power", "exp"}; `half_anchors[c]` is
	where u = 0.5. Raises rather than falling back (No-Python-Shortcuts rule).
	"""
	accel = require_accel()
	combine = getattr(accel, "desirability_fitness_combine", None)
	if combine is None:
		raise RuntimeError(
			f"ram_accelerator exposes no desirability_fitness_combine (installed "
			f"ABI {getattr(accel, 'ABI_VERSION', 0)}, needs >= 8). {BUILD_HINT}"
		)
	return list(combine(flat, n, weights, shapes, half_anchors))


def fitness_gated_bounds_combine(
	flat:         list[float],
	n:            int,
	weights:      list[float],
	aggregation:  str,
	bounds:       list[tuple[list[float], float]],
	higher:       list[bool] | None,
	zrank_clamp:  float,
	shapes:       list[str] | None,
	half_anchors: list[float] | None,
) -> list[float]:
	"""The ram_core viability gate with UPPER bounds only (worker ABI 33).

	Deb's rules over `bounds` (per-candidate values, bound; feasible = every value
	<= its bound): feasible always beats infeasible, and the base combine runs over
	the feasible subset only. `aggregation` picks the base: harmonic | arithmetic |
	zscore (`higher`, `zrank_clamp`) or desirability (`shapes`, `half_anchors`).
	Lower = better. Raises rather than falling back (one gate, in Rust).
	"""
	accel = require_accel()
	combine = getattr(accel, "fitness_gated_bounds_combine", None)
	if combine is None:
		raise RuntimeError(f"ram_accelerator exposes no fitness_gated_bounds_combine (needs ABI >= 33). {BUILD_HINT}")
	return list(combine(flat, n, weights, aggregation, bounds, higher, zrank_clamp, None, shapes, half_anchors))


def fitness_parsimony_select(
	mean_scores:     list[float],
	per_fold_scores: list[float],
	num_folds:       int,
	feasible:        list[bool],
	order:           list[int],
	mode:            str,
) -> int:
	"""The parsimony rule (ram_core::fitness::parsimony_select, worker ABI 33):
	the first feasible candidate in `order` whose mean score is within one paired
	SE (one_se) / SD (one_sd) / 0 (argmax) of the best. Scores lower = better;
	`per_fold_scores` is candidate-major (c * num_folds + fold)."""
	accel = require_accel()
	select = getattr(accel, "fitness_parsimony_select", None)
	if select is None:
		raise RuntimeError(f"ram_accelerator exposes no fitness_parsimony_select (needs ABI >= 33). {BUILD_HINT}")
	return int(select(mean_scores, per_fold_scores, num_folds, feasible, order, mode))


def metal_available() -> bool:
	"""True if the accelerator is importable and Metal is usable."""
	if _accel is None:
		return False
	try:
		return bool(_accel.metal_available())
	except Exception:
		return False


def flatten_genomes(
	genomes,
	generate_missing_connections: bool = False,
	total_input_bits: int = 0,
	rng=None,
) -> tuple[list[int], list[int], list[int]]:
	"""Canonical flat-genome marshaller for the Rust boundary.

	Layout contract (validated Rust-side by validate_flat_genomes):
	- bits_flat:        per-NEURON bit counts, Σ neurons entries per genome
	- neurons_flat:     per-cluster neuron counts, num_clusters entries/genome
	- connections_flat: Σ bits entries per genome, or EMPTY for all genomes
	  (random-connection fallback in Rust)

	A batch where only SOME genomes carry connections silently shifts every
	subsequent genome's offsets — so this either includes connections for
	every genome or raises (or generates random ones when
	generate_missing_connections=True, the multistage behavior).
	"""
	import random as _random
	genomes = list(genomes)
	bits_flat: list[int] = []
	neurons_flat: list[int] = []
	connections_flat: list[int] = []
	n_with_connections = 0

	for g in genomes:
		bits_flat.extend(g.bits_per_neuron)
		neurons_flat.extend(g.neurons_per_cluster)
		if g.connections is not None:
			connections_flat.extend(g.connections)
			n_with_connections += 1
		elif generate_missing_connections:
			if total_input_bits <= 0:
				raise ValueError("flatten_genomes: generate_missing_connections needs total_input_bits > 0")
			r = rng if rng is not None else _random
			connections_flat.extend(
				r.randint(0, total_input_bits - 1)
				for b in g.bits_per_neuron
				for _ in range(b)
			)
			n_with_connections += 1

	if 0 < n_with_connections < len(genomes):
		raise ValueError(
			f"flatten_genomes: {n_with_connections}/{len(genomes)} genomes have "
			f"connections — a mixed batch would silently misalign every genome "
			f"after the first one without. Provide connections for all or none."
		)

	return bits_flat, neurons_flat, connections_flat
