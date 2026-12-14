"""ControllerArchGAStrategy — phase-aware architecture GA for the controller.

The variable-shape counterpart to ControllerGAStrategy (ga_strategy.py). Where
that one evolves a fixed-shape FiniteStateGenome's connectivity only, this drives
a RecurrentArchGenome through ONE optimization dimension at a time — NEURONS,
BITS, or CONNECTIONS — mirroring how the IDS ArchitectureGAStrategy uses
optimize_neurons / optimize_bits / optimize_connections.

Phase gating is structural, not config-flag based: the genome's own
`mutate(dimension, …)` dispatch isolates each dimension, so a GA-Neurons phase
physically cannot drift bits or connections. `create_random_genome` likewise
randomizes ONLY the optimized dimension and pins the rest to the seed spec, so
the initial population explores the right axis.

Reuses the whole proven GenericGAStrategy loop (tournament, elitism, early-stop,
dashboard tracker) and the controller's reward-based ranking + disabled
accuracy-floor (see default_controller_ga_config). The evaluator
(ControllerEvaluator) is now variable-shape-aware: it materializes each genome's
own spec + connectivity and scores shape-uniform groups on the GPU.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import numpy as np

from wnn.ram.strategies.connectivity.generic_strategies import (
	GenericGAStrategy, GenericTSStrategy, GAConfig, TSConfig,
)
from wnn.ram.strategies.optimization_dimension import OptimizationDimension
from wnn.ram.fitness import FitnessCalculatorType

from .controller_cancel_mixin import ControllerCancelMixin
from .refine_mixin import RefineFitnessMixin
from .evaluator import ControllerSpec, arch_shape_from_spec
from .ga_strategy import default_controller_ga_config
from .recurrent_genome import RecurrentArchGenome, RecurrentArchShape, RecurrentArchConfig


# ---- shared genome-op helpers (used by both GA and TS controller strategies) --

def _random_arch_genome(shape: RecurrentArchShape, dimension: OptimizationDimension,
                        cfg: RecurrentArchConfig, base: tuple[int, int, int, int],
                        rng: np.random.Generator) -> RecurrentArchGenome:
	"""Build a random genome that varies ONLY the optimized dimension, pinning the
	rest to the seed dims `base = (state_neurons, output_neurons, state_suffix,
	output_suffix)`. This is what makes a GA-Bits population vary bits but share
	neuron counts, etc. (the IDS optimize_* gating, applied to initialization)."""
	sn, on, ssuf, osuf = base
	q = shape.output_quantum
	if dimension in (OptimizationDimension.NEURONS, OptimizationDimension.CLUSTER):
		sn = int(rng.integers(cfg.min_state_neurons, cfg.max_state_neurons + 1))
		lo_b, hi_b = max(1, cfg.min_output_neurons // q), max(1, cfg.max_output_neurons // q)
		on = int(rng.integers(lo_b, hi_b + 1)) * q
	if dimension in (OptimizationDimension.BITS, OptimizationDimension.CLUSTER):
		ssuf = int(rng.integers(cfg.min_suffix, min(cfg.max_suffix, shape.state_input_space) + 1))
		osuf = int(rng.integers(cfg.min_suffix, min(cfg.max_suffix, shape.output_input_space) + 1))
	return RecurrentArchGenome.random(shape, sn, on, ssuf, osuf, rng, config=cfg)


def _rg_field(evaluator, name: str, default: str) -> str:
	"""A field of the evaluator's RewardGatedConfig (the run's DAgger regime), or
	the default when there is no evaluator/config (tests, bare strategies)."""
	return getattr(getattr(evaluator, "rg_config", None), name, default) or default


def _arch_move_info(dimension: OptimizationDimension, before: RecurrentArchGenome,
                    after: RecurrentArchGenome):
	"""Tabu move descriptor. NEURONS/BITS → directional axis tokens (axis, ±1) so
	only the REVERSE is tabu; CONNECTIONS → the set of changed neuron tokens
	(overlap-based tabu, mirroring IDS). None if nothing changed."""
	tok: list = []
	if dimension == OptimizationDimension.NEURONS:
		if after.state_neurons != before.state_neurons:
			tok.append(("SN", 1 if after.state_neurons > before.state_neurons else -1))
		if after.output_neurons != before.output_neurons:
			tok.append(("ON", 1 if after.output_neurons > before.output_neurons else -1))
	elif dimension == OptimizationDimension.BITS:
		if after.state_suffix_width != before.state_suffix_width:
			tok.append(("SB", 1 if after.state_suffix_width > before.state_suffix_width else -1))
		if after.output_suffix_width != before.output_suffix_width:
			tok.append(("OB", 1 if after.output_suffix_width > before.output_suffix_width else -1))
	else:  # CONNECTIONS — counts unchanged, compare per-neuron suffixes
		tok += [("S", i) for i in range(before.state_neurons)
		        if before.state_sampled[i] != after.state_sampled[i]]
		tok += [("O", i) for i in range(before.output_neurons)
		        if before.output_sampled[i] != after.output_sampled[i]]
	return tuple(tok) if tok else None


def _arch_is_tabu(dimension: OptimizationDimension, move, tabu_list: list) -> bool:
	if move is None or not move:
		return False
	if dimension in (OptimizationDimension.NEURONS, OptimizationDimension.BITS):
		# Tabu iff this move reverses a recent one (opposite sign on a shared axis).
		reversed_axes = {(axis, -sign) for (axis, sign) in move}
		return any(tm and reversed_axes & set(tm) for tm in tabu_list)
	# CONNECTIONS: tabu iff >50% of changed neurons overlap a recent move.
	move_set = set(move)
	return any(tm and len(move_set & set(tm)) > len(move_set) * 0.5 for tm in tabu_list)


def default_controller_arch_config(spec: ControllerSpec) -> RecurrentArchConfig:
	"""Mutation bounds centered on `spec`, scaled to a sensible search box.

	state_neurons ∈ [2, 4×spec], output levels ∈ [¼×, 4×] spec, suffix widths
	bounded by the per-layer input space. Deltas are small (the small-neighborhood
	rule) so each generation is a local move, not a random jump."""
	q = spec.num_motors
	levels = spec.levels_per_motor
	# Forced prefix = prefix_factor·state_neurons (1-bit MSB-only state since the
	# 08/06/2026 migration; the literal 2· here was a stale 2-bit assumption that
	# silently collapsed seed suffixes to ~0 → non-uniform widths → invalid genomes).
	pf = arch_shape_from_spec(spec).prefix_factor
	state_suffix = spec.state_bits_per_neuron - pf * spec.state_neurons
	out_suffix = spec.output_bits_per_neuron - pf * spec.state_neurons
	max_suffix = max(state_suffix, out_suffix, 8) * 2
	return RecurrentArchConfig(
		min_state_neurons=2,
		max_state_neurons=max(4, 4 * spec.state_neurons),
		min_output_neurons=max(q, (levels // 4) * q),
		max_output_neurons=max(4 * levels, levels) * q,
		min_suffix=1,
		max_suffix=max_suffix,
		state_neuron_delta=1,
		output_block_delta=1,
		suffix_delta=2,
		feature_balance_ratio=getattr(spec, "feature_balance_ratio", 0.0),
		bits_per_feature=spec.bits_per_feature,
		conn_policy=getattr(spec, "conn_policy", "spread"),
		conn_policy_min=getattr(spec, "conn_policy_min", 2),
		conn_mutation_scope=getattr(spec, "conn_mutation_scope", "free"),
		# Frames in the OUTPUT input space (framed1 / conn-scope "window" read it as
		# output_input_space // k): spec.input_window_k only under arm D
		# (output_full_window); the legacy output layer sees ONE frame. Passing the
		# state window here (k=4) cut a one-frame space into quarter-"frames"
		# (e.g. 176/4 = 44 bits, not even a feature boundary) — fixed 08/11/2026.
		input_window_k=int(spec.input_window_k) if getattr(spec, "output_full_window", False) else 1,
		memory_mode=getattr(spec, "memory_mode", "QUAD_WEIGHTED"),
		fsn=_fsn_runtime(spec),
		**_rf_fields(spec),
	)


def _fsn_runtime(spec: ControllerSpec):
	"""WNN-11: the per-bank FSN runtime of this spec (None when off). Built from the spec's own
	layout: feature names / axis families, bits per feature, output frames, the excluded
	features (rf feature mask 0) and, with receptive fields on, the bank families (home units)."""
	settings = getattr(spec, "feature_specialisation", None)
	if settings is None:
		return None
	from .feature_layout import feature_layout
	from .feature_quanta import Geometry
	from .fsn_runtime import FsnRuntime
	layout = feature_layout(spec)
	rf = _rf_fields(spec)
	masks = rf.get("rf_feature_masks") or tuple(int(d.family) for d in layout)
	excluded = frozenset(d.name for d, m in zip(layout, masks) if m == 0)
	frames = int(spec.input_window_k) if getattr(spec, "output_full_window", False) else 1
	geo = Geometry(names=tuple(d.name for d in layout), families=tuple(int(d.family) for d in layout),
	               bpf=int(spec.bits_per_feature), frames=frames)
	banks = rf.get("rf_bank_masks") if rf.get("receptive_fields", "off") != "off" else None
	return FsnRuntime(settings, geo, excluded, banks, float(rf.get("rf_cross", 1.0)), int(spec.num_motors))


def rf_summary(spec: ControllerSpec, widths: list[int]) -> str:
	"""The one greppable startup line naming what an RF run flies: per-bank family
	sizes (features) and the cross budget at each output suffix width."""
	from .feature_layout import BANK_FAMILIES, feature_layout
	layout = feature_layout(spec)
	sizes = "/".join(str(sum(1 for d in layout if d.family & f)) for f in BANK_FAMILIES)
	budget = ", ".join(f"{int(math.floor(spec.rf_cross * w + 1e-9))}/{w}" for w in widths)
	share = tuple(getattr(spec, "rf_twin_share", ()) or ())
	twin = f", twin share T/R/P/Y = {'/'.join(f'{f:g}' for f in share)}" if share else ""   # CTRL-150
	return (f"[rf] {spec.receptive_fields}: bank families T/R/P/Y = {sizes} features "
	        f"(of {len(layout)}), cross budget {budget}{twin}")


def _rf_fields(spec: ControllerSpec) -> dict:
	"""CTRL-45 receptive fields + CTRL-48 excluded features, DERIVED from the spec
	(never stored in the genome): bank masks from feature_layout.BANK_FAMILIES (or one
	all-axes bank when only features are excluded), feature masks from the spec's own
	feature table with every excluded feature at 0. Both off -> the dataclass defaults."""
	from .feature_layout import feature_layout
	mode = getattr(spec, "receptive_fields", "off")
	drops = tuple(getattr(spec, "drop_features", ()) or ())
	if mode == "off" and not drops:
		return {}
	layout = feature_layout(spec)
	_refuse_unknown_drops(drops, layout)
	if mode == "off":
		banks, fam, cross = (0xFF,), [0xFF] * len(layout), 1.0
	else:
		banks, fam, cross = _axis_banks(spec, mode), [int(d.family) for d in layout], float(spec.rf_cross)
	masks = tuple(0 if d.name in drops else m for d, m in zip(layout, fam))
	return dict(receptive_fields=mode, rf_cross=cross, rf_bank_masks=banks, rf_feature_masks=masks,
	            **_twin_share_fields(spec, mode, layout))


def _twin_share_fields(spec: ControllerSpec, mode: str, layout) -> dict:
	"""CTRL-150 (--rf-twin-share): the per-bank share and which layout rows are outer twins; {} when off (the
	RecurrentArchConfig defaults, so the projection call is the pre-ABI-96 one)."""
	share = tuple(getattr(spec, "rf_twin_share", ()) or ())
	if not share:
		return {}
	from .feature_layout import BANK_FAMILIES, TWIN_SOURCES
	from .outer_twins import twin_name
	twins = frozenset(twin_name(f) for f in TWIN_SOURCES)
	flags = tuple(d.name in twins for d in layout)
	if mode == "off" or not any(flags) or len(share) != len(BANK_FAMILIES):
		raise ValueError(f"rf_twin_share={share} needs receptive_fields=axis, outer-twin rows in the layout and one "
		                 f"share per axis bank (receptive_fields={mode}, {sum(flags)} twin rows)")
	return dict(rf_twin_share=tuple(float(f) for f in share), rf_twin_features=flags)


def _axis_banks(spec: ControllerSpec, mode: str) -> tuple:
	from .feature_layout import BANK_FAMILIES
	if spec.num_motors != len(BANK_FAMILIES):
		raise ValueError(f"receptive_fields={mode} needs {len(BANK_FAMILIES)} axis banks "
		                 f"(T, roll, pitch, yaw), got num_motors={spec.num_motors}")
	return tuple(int(f) for f in BANK_FAMILIES)


def _refuse_unknown_drops(drops: tuple, layout) -> None:
	"""--drop-features names must be features of THIS run's layout."""
	names = {d.name for d in layout}
	bad = [n for n in drops if n not in names]
	if bad:
		raise ValueError(f"--drop-features {bad}: not in this run's feature layout {sorted(names)}")
	if len(set(drops)) >= len(layout):
		raise ValueError("--drop-features would exclude every input feature")


def _inherit_cells(child: "RecurrentArchGenome", parent: "RecurrentArchGenome"):
	"""`parent`'s cells re-expressed in `child`'s layout, kept only for neurons whose
	wiring `child` carries verbatim (bank-growth fix, 08/11/2026).

	Output neurons pair by ROLE (segment, rank) — with different level counts the
	same flat index is another bank/level/E-I half, so parent cells are first
	reindexed to the child's layout. A different STATE-neuron count changes the
	forced prefix width of EVERY address in both layers (the cells would be read
	under the wrong bit layout), so nothing is inherited then. Same-shape parents:
	identical to the historical index-keyed filter."""
	from .recurrent_genome import MemoryPayload, _output_role_map, _place_by_role
	if parent.cells is None or child.state_neurons != parent.state_neurons:
		return MemoryPayload([], [], [], [])
	src, p_out = parent, parent.output_sampled
	if child.output_neurons != parent.output_neurons:
		role = _output_role_map(parent.output_neurons, child.output_neurons,
		                        child.shape.output_quantum)
		src = parent.clone()
		src.cells.reindex_output_neurons(role)
		p_out = _place_by_role(parent.output_sampled, role, child.output_neurons)
	cs = {i for i in range(child.state_neurons) if child.state_sampled[i] != parent.state_sampled[i]}
	co = {j for j in range(child.output_neurons) if child.output_sampled[j] != p_out[j]}
	return _filter_inherited_cells(child, src, changed_state=cs, changed_output=co)


def _filter_inherited_cells(child: "RecurrentArchGenome", parent: "RecurrentArchGenome",
                            *, changed_state=None, changed_output=None):
	"""Inherit `parent`'s cells into `child`, dropping entries that are invalid:

	  1. neuron_idx out of `child`'s neuron count, OR
	  2. address out of `child`'s bit-derived space (`1 << bits_per_neuron`),
	     ALSO capped at 2^64 — the controller's cell memory is keyed by u64
	     (compute_address_sparse → u64, write_*_cell takes u64). When a neuron has
	     >64 bits (2·neurons + suffix), 1<<bits exceeds u64, so addresses in
	     [2^64, 1<<bits) are physically UNADDRESSABLE and must be dropped here —
	     otherwise they reach the PyO3 write_output_cell(u64) and raise
	     OverflowError ("int too big to convert") at conversion, before the Rust
	     body's own out-of-range guard can drop them. (The 05/06 lamarckian crash.)
	  3. CONNECTIVITY-AWARE — the neuron's connections changed (neuron_idx in
	     `changed_state` / `changed_output`): the SAME address now indexes a
	     DIFFERENT input pattern, so the inherited cell is semantically stale →
	     drop it (only that neuron re-learns; unchanged neurons keep their cells).

	Returns an empty MemoryPayload if `parent` has no cells (so the MEMORY mutator
	gets a valid-but-empty universe instead of None)."""
	from .recurrent_genome import MemoryPayload
	if parent.cells is None:
		return MemoryPayload([], [], [], [])
	# Rust one-pass filter on the handle (Stage B). Addresses are u64 by
	# construction in GenomeCells, so the u64 cap reduces to "bits >= 64 means
	# no address check" inside filter_inherited — same predicate, no per-cell
	# Python loop over 5-13.6M cells.
	return parent.cells.filter_inherited(
		child.state_neurons, child.state_bits_per_neuron,
		sorted(changed_state or ()),
		child.output_neurons, child.output_bits_per_neuron,
		sorted(changed_output or ()),
		child.output_widths if child.variable_width else None)   # WNN-11: per-neuron 2^width


class ControllerArchGAStrategy(RefineFitnessMixin, ControllerCancelMixin, GenericGAStrategy):
	"""Single-dimension architecture GA over RecurrentArchGenome, ranked by reward.

	RefineFitnessMixin (CTRL-58) implements the staged-refinement hooks; inert unless
	`_wire_refine` (phased_ga) hands it the run's RefineLatch.

	The ControllerCancelMixin supplies the per-generation `_on_generation_start`
	hook on the SHARED cooperative-cancel core (GenericGAStrategy). Its subclasses
	ControllerMemoryGAStrategy / ControllerMixedGAStrategy inherit that hook through
	this class (the promote-to-base rule: one insertion point, no per-strategy
	monkey-patch). The phase driver (`_wire_cancel` in phased_ga.py) sets
	`_checkpoint_mgr` / `_shutdown_check` / `_stage_num` / `_stage_name` /
	`_checkpoint_meta` before optimize(); absent those the mixin is a no-op."""

	def __init__(
		self,
		spec: ControllerSpec,
		dimension: OptimizationDimension,
		arch_config: Optional[RecurrentArchConfig] = None,
		ga_config: Optional[GAConfig] = None,
		seed: Optional[int] = None,
		logger: Optional[Callable[[str], None]] = None,
		batch_evaluator: Optional[Any] = None,
		shutdown_check: Optional[Callable[[], bool]] = None,
		lamarckian: bool = False,
	):
		# Set before super().__init__ — the base reads self.name (→ _dimension).
		self._dimension = dimension
		# Lamarckian: carry learned cells across generations (warm-start + write-back)
		# instead of re-training from scratch each eval. Opt-in (run_phased_ga --lamarckian).
		self._lamarckian = lamarckian
		super().__init__(config=ga_config or default_controller_ga_config(),
		                 seed=seed, logger=logger)
		self._spec = spec
		self._arch_config = arch_config or default_controller_arch_config(spec)
		self._shape: RecurrentArchShape = arch_shape_from_spec(spec)
		self._batch_evaluator = batch_evaluator
		self._cached_evaluator = None        # no Rust search_offspring → batch_fn path
		self._checkpoint_config = None
		self._shutdown_check = shutdown_check
		self._np_rng = np.random.default_rng(0 if seed is None else seed)
		self._random_counter = 0
		# Seed-spec dims (the pinned values for non-optimized dimensions).
		self._seed_state_neurons = spec.state_neurons
		self._seed_output_neurons = spec.num_motors * spec.levels_per_motor
		# Forced prefix = prefix_factor·state_neurons (1-bit since 08/06/2026; the
		# literal 2· was a stale 2-bit assumption → seed suffix computed as ~0,
		# collapsing connectivity into non-uniform widths → invalid genomes).
		self._seed_state_suffix = spec.state_bits_per_neuron - self._shape.prefix_factor * spec.state_neurons
		self._seed_output_suffix = spec.output_bits_per_neuron - self._shape.prefix_factor * spec.state_neurons

	@property
	def name(self) -> str:
		return f"ControllerGA-{self._dimension.name.title()}"

	# ---- shared-template RNG hooks (WNN-1) -----------------------------------

	def _counter_rng(self):
		"""The controller's own wheel. ram_controller and ram_accelerator export the
		same ram_core counter_rng, so the derived seeds are identical to what the
		template default would give — controller code just never reaches into the
		worker wheel for them."""
		from wnn.control import _accel
		return _accel.require_accel()

	def _on_reseed(self, generation: int) -> None:
		"""Rebuild the numpy generator that feeds every operator's per-call seed
		(the Rust arch_ops take ONE numpy-drawn seed each), so a generation's
		mutations and crossovers are a pure function of (seed, gen, stage)."""
		self._np_rng = np.random.default_rng(self._derive_seed(generation, self.RNG_STREAM_NUMPY))

	# ---- the four genome operations the loop calls as black boxes -----------

	def clone_genome(self, genome: RecurrentArchGenome) -> RecurrentArchGenome:
		return genome.clone()

	def mutate_genome(self, genome: RecurrentArchGenome, mutation_rate: float) -> RecurrentArchGenome:
		return genome.mutate(self._dimension, mutation_rate, self._arch_config, self._np_rng)

	def crossover_genomes(self, parent1: RecurrentArchGenome,
	                      parent2: RecurrentArchGenome) -> RecurrentArchGenome:
		child = RecurrentArchGenome.crossover(parent1, parent2, self._np_rng, self._arch_config)
		if self._lamarckian:
			# Inherit parent1's cells, connectivity- AND role-aware: drop cells of
			# neurons whose suffix changed (parent2 blocks mixed in), and pair output
			# neurons by (bank, level) when the parents' level counts differ.
			child.cells = _inherit_cells(child, parent1)
		return child

	def _lamarckian_evaluate_batch(self, genomes, *a, **kw):
		"""Lamarckian eval: train (warm-started from inherited cells) + score, and
		WRITE BACK the trained cells onto each genome so offspring inherit them.
		Returns only the Metrics list (the GA loop ranks on these). 1-seed per genome
		(write-back needs a single canonical trained state — distinct from the K-fold
		evaluate_batch path; keep lamarckian ON for a whole stage)."""
		# H4: advance the curriculum generation once per GA generation (this batch
		# eval runs once per gen with the whole population). No-op unless the
		# evaluator has axis_curriculum_gens set.
		self._batch_evaluator.advance_generation()
		pairs = self._batch_evaluator.evaluate_for_adaptation(list(genomes), write_back=True)
		return [m for (m, _stats) in pairs]

	def _seed_dims(self) -> tuple[int, int, int, int]:
		return (self._seed_state_neurons, self._seed_output_neurons,
		        self._seed_state_suffix, self._seed_output_suffix)

	def create_random_genome(self) -> RecurrentArchGenome:
		"""Randomize ONLY the optimized dimension; pin the rest to the seed spec
		(so a GA-Bits population varies bits but shares neuron counts, etc.)."""
		self._random_counter += 1
		rng = np.random.default_rng(
			(0 if self._seed is None else self._seed) * 100_000 + self._random_counter)
		return _random_arch_genome(self._shape, self._dimension, self._arch_config,
		                           self._seed_dims(), rng)


def default_controller_ts_config(
	iterations: int = 6,
	neighbors_per_iter: int = 12,
	tabu_size: int = 10,
) -> TSConfig:
	"""TSConfig wired for the controller: reward ranking, no accuracy floor (the
	TS analog of default_controller_ga_config). Iterations/neighbors scaled down
	from the IDS 100/50 — the controller's K-seed inner loop is far costlier."""
	return TSConfig(
		iterations=iterations,
		neighbors_per_iter=neighbors_per_iter,
		tabu_size=tabu_size,
		progressive_threshold=False,
		min_accuracy=0.0,
		min_accuracy_floor=0.0,
		fitness_calculator_type=FitnessCalculatorType.CONTROLLER,
	)


class ControllerArchTSStrategy(GenericTSStrategy):
	"""Single-dimension architecture Tabu Search over RecurrentArchGenome.

	Same phase-isolated mutation as the GA, but local search with a tabu list.
	Uses the base GenericTSStrategy Python neighbor loop (no Rust search) — it
	calls mutate_genome (→ neighbor + move) and is_tabu_move per candidate.
	"""

	def __init__(
		self,
		spec: ControllerSpec,
		dimension: OptimizationDimension,
		arch_config: Optional[RecurrentArchConfig] = None,
		ts_config: Optional[TSConfig] = None,
		seed: Optional[int] = None,
		logger: Optional[Callable[[str], None]] = None,
		batch_evaluator: Optional[Any] = None,
		shutdown_check: Optional[Callable[[], bool]] = None,
	):
		self._dimension = dimension   # set before super (base reads self.name)
		super().__init__(config=ts_config or default_controller_ts_config(),
		                 seed=seed, logger=logger)
		self._spec = spec
		self._arch_config = arch_config or default_controller_arch_config(spec)
		self._shape: RecurrentArchShape = arch_shape_from_spec(spec)
		self._batch_evaluator = batch_evaluator
		self._cached_evaluator = None     # no Rust search_neighbors → Python loop
		self._checkpoint_config = None
		self._shutdown_check = shutdown_check
		self._np_rng = np.random.default_rng(0 if seed is None else seed)
		self._seed_state_neurons = spec.state_neurons
		self._seed_output_neurons = spec.num_motors * spec.levels_per_motor
		# Forced prefix = prefix_factor·state_neurons (1-bit since 08/06/2026; the
		# literal 2· was a stale 2-bit assumption → seed suffix computed as ~0,
		# collapsing connectivity into non-uniform widths → invalid genomes).
		self._seed_state_suffix = spec.state_bits_per_neuron - self._shape.prefix_factor * spec.state_neurons
		self._seed_output_suffix = spec.output_bits_per_neuron - self._shape.prefix_factor * spec.state_neurons

	@property
	def name(self) -> str:
		return f"ControllerTS-{self._dimension.name.title()}"

	def clone_genome(self, genome: RecurrentArchGenome) -> RecurrentArchGenome:
		return genome.clone()

	def mutate_genome(self, genome: RecurrentArchGenome, mutation_rate: float):
		"""Neighbor + move descriptor (for tabu tracking)."""
		neighbor = genome.mutate(self._dimension, mutation_rate, self._arch_config, self._np_rng)
		return neighbor, _arch_move_info(self._dimension, genome, neighbor)

	def is_tabu_move(self, move, tabu_list: list) -> bool:
		return _arch_is_tabu(self._dimension, move, tabu_list)

	def seed_genome(self) -> RecurrentArchGenome:
		"""The seed-spec genome — a convenient TS starting point / initial_genome."""
		return _random_arch_genome(
			self._shape, self._dimension, self._arch_config,
			(self._seed_state_neurons, self._seed_output_neurons,
			 self._seed_state_suffix, self._seed_output_suffix), self._np_rng)


class _ControllerMemoryOps:
	"""Shared paradigm-B plumbing for MEMORY-dimension strategies (GA + TS):
	record the address universe ONCE over a fixed seed architecture, then seed
	each genome with random QSR cell values on that shared universe. Mixed into a
	ControllerArch{GA,TS}Strategy, which provides _shape/_arch_config/_seed_*/_seed."""

	def _init_memory(self, thresholds, universe, record_episodes, record_steps) -> None:
		self._thresholds = thresholds
		self._universe = universe          # (state_universe, output_universe) | None → lazy
		self._record_episodes = record_episodes
		self._record_steps = record_steps
		self._seed_genome: Optional[RecurrentArchGenome] = None
		self._mem_counter = 0

	def _seed_dims(self) -> tuple:
		return (self._seed_state_neurons, self._seed_output_neurons,
		        self._seed_state_suffix, self._seed_output_suffix)

	def _ensure_universe(self) -> None:
		if self._universe is not None and self._seed_genome is not None:
			return
		from .evaluator import spec_from_arch
		from .ga_memory import record_address_universe
		# Fixed-arch seed genome (connectivity sampled once; never mutated in MEMORY).
		self._seed_genome = _random_arch_genome(
			self._shape, OptimizationDimension.CONNECTIONS, self._arch_config,
			self._seed_dims(), np.random.default_rng(0 if self._seed is None else self._seed))
		sc, oc = self._seed_genome.to_connections()
		spec = spec_from_arch(self._seed_genome, self._spec)
		th, ev = self._thresholds, self._batch_evaluator
		if th is None and ev is not None:
			ev._ensure_ga_ready()
			th = ev.thresholds
		ec = getattr(ev, "episode_config", None)
		steps = self._record_steps or (getattr(ec, "steps_per_episode", None) or 1000)
		# Overactuated residual mode: record along baseline-driven step_n rollouts
		# on the TRUE geometry (the composed policy's operating region).
		self._universe = record_address_universe(
			spec, th, sc, oc, num_episodes=self._record_episodes, steps=steps,
			seed=0 if self._seed is None else self._seed,
			geometry=getattr(ec, "geometry", None),
			alloc=getattr(ec, "alloc_residual", None),
			# The plant + stage-1 vertical draws. Without it the recorder flies a
			# non-translating aircraft and the vertical universe is degenerate.
			episode_config=ec,
			# CTRL-17 G2: under translation the recorder's reference driver is the
			# run's OWN DAgger teacher inside the training outer loops.
			teacher=_rg_field(ev, "teacher", "pid"),
			teacher_hover_mode=_rg_field(ev, "teacher_hover_mode", "derived"))

	def _make_cell_genome(self) -> RecurrentArchGenome:
		from .recurrent_genome import MemoryPayload
		self._ensure_universe()
		self._mem_counter += 1
		rng = np.random.default_rng(
			(0 if self._seed is None else self._seed) * 100_000 + self._mem_counter)
		su, ou = self._universe
		g = self._seed_genome.clone()
		g.cells = MemoryPayload(
			list(su), list(ou),
			[int(v) for v in rng.integers(0, 4, len(su))],
			[int(v) for v in rng.integers(0, 4, len(ou))])
		return g


class ControllerMemoryGAStrategy(_ControllerMemoryOps, ControllerArchGAStrategy):
	"""Paradigm B / GA: FIXED architecture, evolve QSR cell VALUES over a recorded
	universe. Per-cell crossover_memory aligns (shared universe). Score with NO
	training — drive optimize() with batch_evaluate_fn=evaluator.score_genomes."""

	def __init__(self, spec: ControllerSpec, *, thresholds: Optional[list] = None,
	             universe: Optional[tuple] = None, record_episodes: int = 8,
	             record_steps: Optional[int] = None, **kw):
		super().__init__(spec, OptimizationDimension.MEMORY, **kw)
		self._init_memory(thresholds, universe, record_episodes, record_steps)

	def create_random_genome(self) -> RecurrentArchGenome:
		return self._make_cell_genome()

	def crossover_genomes(self, parent1: RecurrentArchGenome,
	                      parent2: RecurrentArchGenome) -> RecurrentArchGenome:
		return RecurrentArchGenome.crossover_memory(parent1, parent2, self._np_rng)


class ControllerMemoryTSStrategy(_ControllerMemoryOps, ControllerArchTSStrategy):
	"""Paradigm B / Tabu Search: local search over cell VALUES (fixed arch).
	Move = the set of cell positions whose value changed; tabu by >50% overlap
	(re-stirring the same cells). Score with NO training (score_genomes)."""

	def __init__(self, spec: ControllerSpec, *, thresholds: Optional[list] = None,
	             universe: Optional[tuple] = None, record_episodes: int = 8,
	             record_steps: Optional[int] = None, **kw):
		super().__init__(spec, OptimizationDimension.MEMORY, **kw)
		self._init_memory(thresholds, universe, record_episodes, record_steps)

	def seed_genome(self) -> RecurrentArchGenome:
		return self._make_cell_genome()

	def mutate_genome(self, genome: RecurrentArchGenome, mutation_rate: float):
		neighbor = genome.mutate(OptimizationDimension.MEMORY, mutation_rate,
		                         self._arch_config, self._np_rng)
		move = self._memory_move(genome, neighbor)
		return neighbor, move

	@staticmethod
	def _memory_move(before: RecurrentArchGenome, after: RecurrentArchGenome):
		if before.cells is None or after.cells is None:
			return None
		# Rust diff over the aligned value columns (MEMORY phase = frozen arch =
		# shared universe). The per-index Python compare materialised both value
		# arrays per Tabu neighbour.
		sd, od = before.cells.diff_indices(after.cells)
		tok = [("S", int(i)) for i in sd] + [("O", int(i)) for i in od]
		return tuple(tok) if tok else None

	def is_tabu_move(self, move, tabu_list: list) -> bool:
		if not move:
			return False
		s = set(move)
		return any(tm and len(s & set(tm)) > len(s) * 0.5 for tm in tabu_list)


class ControllerMixedGAStrategy(_ControllerMemoryOps, ControllerArchGAStrategy):
	"""ONE GA that evolves ALL FOUR dimensions at once. Each offspring is produced
	by a uniformly-random operator among {NEURONS, BITS, CONNECTIONS, MEMORY} — so
	with 20% elitism + 80% offspring you get ~20% per operator each generation.

	Full neuroevolution of the unified genome: the genome carries cells (universe
	recorded ONCE for the seed arch, then REMAPPED through arch mutations by the 4a
	machinery — no per-genome re-recording). Scored with NO training — drive
	optimize() with batch_evaluate_fn=evaluator.score_genomes. Crossover is disabled
	(set crossover_rate=0.0) because variable-shape, cell-carrying genomes don't
	align for recombination; offspring come purely from the four mutation operators."""

	_DIMS = (OptimizationDimension.NEURONS, OptimizationDimension.BITS,
	         OptimizationDimension.CONNECTIONS, OptimizationDimension.MEMORY)

	def __init__(self, spec: ControllerSpec, *, thresholds: Optional[list] = None,
	             universe: Optional[tuple] = None, record_episodes: int = 8,
	             record_steps: Optional[int] = None, **kw):
		super().__init__(spec, OptimizationDimension.CLUSTER, **kw)  # _dimension unused
		self._init_memory(thresholds, universe, record_episodes, record_steps)

	def create_random_genome(self) -> RecurrentArchGenome:
		return self._make_cell_genome()

	def mutate_genome(self, genome: RecurrentArchGenome, mutation_rate: float) -> RecurrentArchGenome:
		dim = self._DIMS[int(self._np_rng.integers(0, len(self._DIMS)))]
		child = genome.mutate(dim, mutation_rate, self._arch_config, self._np_rng)
		try:
			child.assert_valid()  # never let a malformed genome poison the population
		except AssertionError:
			return genome.clone()
		return child

	def crossover_genomes(self, parent1: RecurrentArchGenome,
	                      parent2: RecurrentArchGenome) -> RecurrentArchGenome:
		"""Average-shape variable crossover (the user's spec, 2026-05-28).

		Child takes the ELEMENT-WISE AVERAGE of parent shapes (state_neurons,
		output_neurons rounded to output_quantum, suffix widths). Per-neuron
		suffixes are sampled from parent positions and resized to the new width.

		Cells: inherited from one parent (uniformly picked) and FILTERED to
		drop entries whose neuron_idx is out of bounds for the child or whose
		address exceeds the child's bit-derived address space. This gives the
		child a VALID subset of cells the MEMORY mutator can refine — without
		this, cells=None crashes the MEMORY mutator (`_mutate_memory` requires
		cells.universe to exist).

		Plan B fallback: `RecurrentArchGenome.crossover` (one parent's shape
		+ mixed-block suffixes). Preserves cells, doesn't interpolate shape.
		Used if `crossover_average` raises or produces an invalid genome.
		"""
		try:
			child = RecurrentArchGenome.crossover_average(parent1, parent2, self._np_rng,
			                                              self._arch_config)
			# Inherit + filter cells from one parent so the MEMORY mutator has
			# valid input. Cells inherited from a different-shape parent are
			# partially stale (addresses derive from parent's suffixes, child's
			# connections differ), but the VALID subset (neuron_idx + address
			# in bounds) gives the GA something to refine. The runtime won't
			# hit most of these addresses, but the cells that ARE hit on the
			# rare matching pattern contribute signal.
			src = parent1 if self._np_rng.random() < 0.5 else parent2
			# Role-aware + connectivity-aware (08/11/2026): the old address-range-only
			# filter kept cells of neurons whose wiring came from the OTHER parent or
			# whose flat index now names another bank/level.
			child.cells = _inherit_cells(child, src)
			child.assert_valid()
			return child
		except AssertionError:
			# Pathological average-shape recombination — fall back to the
			# Plan B one-parent-shape variant which is structurally safe.
			try:
				child = RecurrentArchGenome.crossover(parent1, parent2, self._np_rng,
				                                      self._arch_config)
				child.assert_valid()
				return child
			except AssertionError:
				# Both crossover variants failed — clone the stronger parent.
				return parent1.clone()

	def _filter_inherited_cells(self, child: RecurrentArchGenome,
	                            parent: RecurrentArchGenome,
	                            changed_state=None, changed_output=None):
		return _filter_inherited_cells(child, parent,
		                               changed_state=changed_state,
		                               changed_output=changed_output)


def controller_ts_neurons(spec: ControllerSpec, **kw) -> ControllerArchTSStrategy:
	"""TS-Neurons: local search over state-neuron count + output levels."""
	return ControllerArchTSStrategy(spec, OptimizationDimension.NEURONS, **kw)


def controller_ts_bits(spec: ControllerSpec, **kw) -> ControllerArchTSStrategy:
	"""TS-Bits: local search over sampled-suffix width per layer."""
	return ControllerArchTSStrategy(spec, OptimizationDimension.BITS, **kw)


def controller_ts_connections(spec: ControllerSpec, **kw) -> ControllerArchTSStrategy:
	"""TS-Connectivity: local search over which sampled input bits each neuron reads."""
	return ControllerArchTSStrategy(spec, OptimizationDimension.CONNECTIONS, **kw)


def controller_ga_neurons(spec: ControllerSpec, **kw) -> ControllerArchGAStrategy:
	"""GA-Neurons: evolve state-neuron count (memory capacity) + output levels
	(PWM resolution); bits + connectivity held at the seed."""
	return ControllerArchGAStrategy(spec, OptimizationDimension.NEURONS, **kw)


def controller_ga_bits(spec: ControllerSpec, **kw) -> ControllerArchGAStrategy:
	"""GA-Bits: evolve sampled-suffix width per layer (synaptogenesis); neuron
	counts + connectivity held at the seed."""
	return ControllerArchGAStrategy(spec, OptimizationDimension.BITS, **kw)


def controller_ga_connections(spec: ControllerSpec, **kw) -> ControllerArchGAStrategy:
	"""GA-Connectivity: evolve which sampled input bits each neuron reads
	(axonogenesis); shape held at the seed. Equivalent role to the legacy
	ControllerGAStrategy but on the variable-shape genome."""
	return ControllerArchGAStrategy(spec, OptimizationDimension.CONNECTIONS, **kw)


# ---- WnnType-factory registration -------------------------------------------
# Self-register the controller family so wnn_factory.create_strategy can build
# these without the ram-level factory ever importing control (registry pattern).

from wnn.ram.strategies.wnn_factory import WnnType, StrategyKind, register_wnn_type

_GA_BY_DIM = {
	OptimizationDimension.NEURONS: controller_ga_neurons,
	OptimizationDimension.BITS: controller_ga_bits,
	OptimizationDimension.CONNECTIONS: controller_ga_connections,
}
_TS_BY_DIM = {
	OptimizationDimension.NEURONS: controller_ts_neurons,
	OptimizationDimension.BITS: controller_ts_bits,
	OptimizationDimension.CONNECTIONS: controller_ts_connections,
}


# Lamarckian dimension → genesis mode. MEMORY = cells acquired by training +
# inherited (write-back/warm-start), fixed arch. CONNECTIONS (axonogenesis) needs
# per-input-bit entropy from new Rust instrumentation (step 4b-5).
_GENESIS_MODE_BY_DIM = {
	OptimizationDimension.NEURONS: "neurogenesis",
	OptimizationDimension.BITS: "synaptogenesis",
	OptimizationDimension.CONNECTIONS: "axonogenesis",
	OptimizationDimension.MEMORY: "memory",
}


def _controller_strategy_builder(kind: StrategyKind, dimension: OptimizationDimension,
                                 *, spec: ControllerSpec, **kwargs):
	"""WnnType.CONTROLLER builder. GA/TS over the architecture dimensions and
	Lamarckian neuro/synapto-genesis are wired; MEMORY (paradigm B) and
	Lamarckian axonogenesis are pending."""
	if kind == StrategyKind.GA and dimension in _GA_BY_DIM:
		return _GA_BY_DIM[dimension](spec, **kwargs)
	if kind == StrategyKind.TS and dimension in _TS_BY_DIM:
		return _TS_BY_DIM[dimension](spec, **kwargs)
	if kind == StrategyKind.LAMARCKIAN:
		mode = _GENESIS_MODE_BY_DIM.get(dimension)
		if mode is not None:
			# axonogenesis (CONNECTIONS) builds fine; at RUN time it needs the
			# WnnController.last_*_layer_input getters — record_input_entropy raises
			# a clear "run maturin develop --release" until the accelerator is rebuilt
			# (held until the 46M flow finishes).
			from .arch_adaptation import ControllerAdaptationStrategy  # lazy: avoid import cycle
			return ControllerAdaptationStrategy(spec, genesis_mode=mode, **kwargs)
	if dimension == OptimizationDimension.MEMORY:
		# Paradigm B on the unified genome: evolve cell values over a recorded
		# universe (fixed arch). Score with evaluator.score_genomes (no training).
		if kind == StrategyKind.GA:
			return ControllerMemoryGAStrategy(spec, **kwargs)
		if kind == StrategyKind.TS:
			return ControllerMemoryTSStrategy(spec, **kwargs)
		raise NotImplementedError(
			f"controller MEMORY is wired for GA + TS (paradigm B); {kind.value} not built.")
	raise ValueError(f"unsupported controller strategy: kind={kind}, dimension={dimension}")


register_wnn_type(WnnType.CONTROLLER, _controller_strategy_builder)


__all__ = [
	"ControllerArchGAStrategy",
	"ControllerArchTSStrategy",
	"ControllerMemoryGAStrategy",
	"ControllerMemoryTSStrategy",
	"ControllerMixedGAStrategy",
	"default_controller_arch_config",
	"default_controller_ts_config",
	"controller_ga_neurons",
	"controller_ga_bits",
	"controller_ga_connections",
	"controller_ts_neurons",
	"controller_ts_bits",
	"controller_ts_connections",
]
