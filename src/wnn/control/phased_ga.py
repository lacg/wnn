"""Phased-GA controller search (5 stages, total 2000 GA gens + ~20 grid points).

Stages run sequentially; each warm-starts from the previous stage's best
genome. Mirrors the canonical IDS phased-search pattern (grid → ga_neurons →
ga_bits → ga_connections → ga_memory) but tailored to the variable-shape
RecurrentArchGenome + ControllerEvaluator stack.

Stage 0 (Grid):       (state_neurons × bits) × levels=16 — direct cell-scored.
Stage 1 (NEURONS):    ControllerArchGAStrategy(NEURONS)     — 400g, patience 20.
Stage 2 (BITS):       ControllerArchGAStrategy(BITS)        — 400g, patience 20.
Stage 3 (CONNECTIONS):ControllerArchGAStrategy(CONNECTIONS) — 400g, patience 20.
Stage 4 (MEMORY):     ControllerMemoryGAStrategy             — 800g, patience 40.

Warm-start chain: the best genome's (state_neurons, output_neurons, state_bits,
output_bits) becomes the seed ControllerSpec of the next stage. The next stage's
strategy re-records its universe for its own seed arch via _ensure_universe.

Smoke test (tiny budget, end-to-end):
  python tests/run_phased_ga.py \
    --grid-state-neurons 4 8 --grid-bits 16 24 \
    --neurons-gens 5 --bits-gens 5 --conns-gens 5 --memory-gens 5 \
    --pop 12 --eval-episodes 2 --steps 200 --universe-episodes 2

Production run (the spec):
  RAYON_NUM_THREADS=3 python tests/run_phased_ga.py \
    --grid-state-neurons 8 12 16 20 24 --grid-bits 18 24 30 36 --levels 16 \
    --neurons-gens 400 --neurons-patience 20 \
    --bits-gens 400 --bits-patience 20 \
    --conns-gens 400 --conns-patience 20 \
    --memory-gens 800 --memory-patience 40 \
    --pop 200 --elitism 0.2 --crossover-rate 0.5 \
    --eval-episodes 20 --steps 1500 --tilt 15 \
    --universe-episodes 8 --seed 42
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import pickle
import signal
import sys
import time
from pathlib import Path

import numpy as np


# ============================================================================
# Emergency dump on SIGTERM (added 31/05/2026 after Plan A v3 lost 19h of work)
# ============================================================================
#
# Behavior:
#   1. SIGTERM (or SIGINT) sets the process-wide Rust cancel flag via
#      ram_accelerator.set_cancel_flag(). Rust evaluators (controller GPU and,
#      separately, IDS Rust) poll this flag at safe boundaries (~25 ms on
#      controller GPU, per-genome on CPU paths). They return whatever they
#      have so far instead of running to completion.
#   2. The next call to the GA's _on_generation_start hook (ControllerCancelMixin
#      on the shared base) sees the flag, dumps the current stage + population +
#      spec + best genome to a schema-2 yaml.gz checkpoint, and raises
#      StopIteration. The strategy catches StopIteration, marks the run as
#      shutdown-requested, and returns cleanly.
#   3. The checkpoint schema mirrors --save-winner so the resume path can load
#      it like any other stage checkpoint.
#
# Response time:
#   - GPU evaluator: ~25 ms (between dispatch chunks of EPISODES_PER_CHUNK)
#   - CPU training: ~5-10 s (between genomes in the train loop; will tighten
#     when controller_training.rs gets per-episode polling)
#   - Worst case (mid-genome): one genome's train + score time
#
# Resume CLI:
#   --resume-from-emergency PATH   load the dump
#   --resume-mode same             continue the same stage from the dumped
#                                  population (default)
#   --resume-mode next             skip the dumped stage entirely and start
#                                  the NEXT stage with the dumped best as
#                                  warm-start (PATH may be a stage's FINAL
#                                  checkpoint; MEMORY's = publish-only)
#   controller_arm_lib.sh picks PATH + mode via scripts/pick_resume_point.py.

# --- Emergency / in-stage crash-save lives on the shared cooperative-cancel core.
# Per-strategy state is held by ControllerCancelMixin (its per-gen hook on
# GenericGAStrategy._checkpoint_and_maybe_stop); the phase driver wires the
# checkpoint manager + stage identity through `_wire_cancel` (below). Only the
# OS-signal layer (_sigterm_handler / _install_signal_handlers) lives here.

class HoldoutScoringError(RuntimeError):
	"""The held-out scorer could not score — the run is dead, not degraded.

	Raised instead of printing-and-continuing (14/08/2026). Genuine per-genome
	badness produces a BAD SCORE, never an exception; anything that raises in
	here is code or ABI breakage, and every held-out block after it will break
	the same way. Continuing just spends hours producing a result that can never
	be reported — see the lam0/s31337003 post-mortem in the sweep log.
	"""


def _emergency_dir_for(args) -> Path:
	"""Where stage crash-save / emergency-dump checkpoints land: next to the
	per-stage checkpoint dir when --save-stage-checkpoints is set, else /tmp
	(so cancel-dump protection is always on, even without --save-stage-checkpoints)."""
	return (Path(args.save_stage_checkpoints) if args.save_stage_checkpoints
	        else Path("/tmp/wnn-phased-ga-emergency"))


def _stage_emergency_path(args, stage_num: int, stage_name: str) -> str:
	"""Per-stage emergency/crash-save checkpoint path (schema mirrors --save-winner
	so the resume path loads it like any other stage checkpoint)."""
	return str(_emergency_dir_for(args) / f"emergency_stage{stage_num}_{stage_name.lower()}.pkl")



# --- Unified checkpoint store (D1, 11/06/2026) ----------------------------
# Controller checkpoints write schema-2 yaml.gz via wnn.control.checkpoint_io
# (genomes natively serialized — no pickle); legacy pickles still load.
from wnn.control.checkpoint_io import (
	load_controller_checkpoint as _ctl_load_optional,
	save_controller_checkpoint as _ctl_save,
	save_controller_checkpoint_async as _ctl_save_async,
)

# Background checkpoint-writer threads (between-stage saves are resume-only, off
# the next stage's critical path → written async). Joined at run end so a normal
# exit never loses an in-flight write.
_PENDING_SAVES: list = []

# In-stage crash protection is now owned by each strategy's own
# PhasedCheckpointManager (armed by `_wire_cancel`, joined inside the phase driver
# right after optimize()). No module-level periodic manager anymore.

def _join_pending_saves() -> None:
	"""Join the between-stage async writers at run end so a normal exit never
	loses an in-flight save."""
	for t in _PENDING_SAVES:
		try:
			t.join()
		except Exception:
			pass
	_PENDING_SAVES.clear()


def _ctl_load(path):
	payload = _ctl_load_optional(path)
	if payload is None:
		raise FileNotFoundError(path)
	return payload


def _sigterm_handler(signum, _frame) -> None:
	"""Process-wide signal handler. Sets the Rust cancel flag so in-flight
	Rust calls return promptly with partial results. The actual state dump
	happens at the next GA generation boundary (in the patched
	_on_generation_start)."""
	name = {signal.SIGTERM: "SIGTERM", signal.SIGINT: "SIGINT"}.get(signum, str(signum))
	print(f"\n[{name}] Cancellation requested. Setting Rust cancel flag — "
	      f"will dump state and exit at next safe point.", flush=True)
	# Mark the Python-level PROPER-cancel witness FIRST, then set the Rust flag.
	# The evaluator cancel-guard reads sigterm_received() to tell a real shutdown
	# (return sentinels → GA unwinds → emergency dump + exit) from a spurious
	# flag (reset + retry). Without this the guard sees the Rust flag set but no
	# witness → classifies the real SIGTERM as SPURIOUS → resets + keeps running,
	# i.e. the process IGNORES SIGTERM. Set the witness before the Rust flag so
	# there is no window where a poll observes is_cancelled() without the witness.
	try:
		from wnn.control import cancel_state
		cancel_state.mark_sigterm(signum)
	except Exception as e:
		print(f"[{name}] Could not mark proper-cancel witness: {e}", flush=True)
	try:
		from wnn.control import _accel as ram_accelerator
		ram_accelerator.set_cancel_flag()
	except Exception as e:
		print(f"[{name}] Could not set Rust cancel flag: {e}", flush=True)


def _install_signal_handlers() -> None:
	"""Wire SIGTERM + SIGINT to the cooperative-cancellation path."""
	signal.signal(signal.SIGTERM, _sigterm_handler)
	signal.signal(signal.SIGINT,  _sigterm_handler)
	# Make sure no prior process left the Rust flag set.
	try:
		from wnn.control import _accel as ram_accelerator
		ram_accelerator.reset_cancel_flag()
	except Exception:
		pass
	# Clear the Python proper-cancel witness too (symmetry with the Rust reset;
	# matters on in-process re-entry / resume so a stale witness can't make the
	# guard treat a later spurious flag as a real shutdown).
	try:
		from wnn.control import cancel_state
		cancel_state.reset_sigterm()
	except Exception:
		pass


def _wire_cancel(strat, args, stage_num: int, stage_name: str) -> None:
	"""Wire the SHARED cooperative-cancel core onto a controller strategy before
	optimize(). Sets:

	  * `_checkpoint_mgr` — an adaptive in-stage crash-save manager
	    (PhasedCheckpointManager, async). ALWAYS armed (writes to /tmp when
	    --save-stage-checkpoints is unset), so the SIGTERM/cancel dump + hard-crash
	    protection are always on, matching the old always-armed periodic hook. A
	    hard crash loses ≤~one slow gen; a cooperative cancel dumps the live
	    population for --resume-from-emergency.
	  * `_shutdown_check` — polls the Rust cancel flag; when set, the base saves
	    once more and raises StopIteration to unwind the GA cleanly.
	  * `_stage_num` / `_stage_name` / `_checkpoint_meta` — the stage identity +
	    provenance the mixin's _build_checkpoint stamps into the resume payload.

	Re-armed per stage (each stage's first gen establishes its own cadence
	baseline)."""
	from wnn.control import _accel as ram_accelerator
	from wnn.ram.strategies.phased import (
		PhasedCheckpointManager, SaveCadence, ControllerGenomeCodec)
	strat._shutdown_check = lambda: ram_accelerator.is_cancelled()
	strat._stage_num = stage_num
	strat._stage_name = stage_name
	strat._checkpoint_meta = {
		"levels":        args.levels,
		"tilt_deg":      args.tilt,
		"rg_tilt_deg":   list(_rg_tilts(args)),
		"steps":         args.steps,
		"eval_episodes": args.eval_episodes,
		**ga_dedupe_meta(args),     # CTRL-120: stamped only when on
	}
	budget = getattr(args, "checkpoint_target_loss_seconds", None)
	max_int = getattr(args, "checkpoint_max_interval", 10)
	# SYNC since 11/08/2026 (was async_save=True). MEASURED on the live sn=8 run
	# (mem_sampler.csv, gen-2 boundary 14:14:58Z): the async path's eager whole-
	# population encode spiked RSS 15.0 -> 28.75 GB — +14 GB EVERY generation.
	# Base + spike is what breaches the watchdog floor whenever the IDS worker is
	# busy at the same moment (the 11:17Z kill). The save fires at the generation
	# boundary on the GA's own thread, where nothing mutates the population — so
	# the sync path's streaming encode (peak = ONE genome, ~100 MB) is safe here;
	# async only ever needed its snapshot for the background WRITE, and blocking
	# instead costs ~1-3 min/gen on multi-GB sn>0 dumps (<1 s at sn=0 scale),
	# throttled further by SaveCadence's wall-clock budget.
	strat._checkpoint_mgr = PhasedCheckpointManager(
		Path(_stage_emergency_path(args, stage_num, stage_name)),
		ControllerGenomeCodec(), SaveCadence(budget, max_int), async_save=False)
	_resume_ga_state_if_targeted(strat, args, stage_num)


def _wire_refine(strat, refine_latch, ev=None) -> None:
	"""CTRL-58: hand the run's RefineLatch to a GA stage (None = off, nothing set, so
	the strategy's refine hooks fall through to the base: bit-identical). Called right
	after _wire_cancel, which sets the `_stage_name` the latch keys on. ABI 59: with a
	tail weight > 0 the stage's evaluator exports the per-episode tail from generation 0
	(capped at the run's --gate-err), so the column exists the moment the latch fires."""
	if refine_latch is None:
		return
	strat._refine_latch = refine_latch
	strat._refine_active = False
	if ev is not None and refine_latch.config.w_tail > 0.0:
		ev.episode_tail_cap_deg = refine_latch.tail_cap_deg
	# ABI 60: likewise the mid-window column, from generation 0.
	if ev is not None and refine_latch.config.w_mid > 0.0:
		ev.score_mid_window = True


def build_refine_latch(args):
	"""The run's one RefineLatch, or None without --refine-fitness (the default)."""
	cfg = refine_config_from_args(args)
	if cfg is None or not cfg.search:
		return None
	from wnn.control.refine_fitness import build_refine_calculator
	from wnn.control.refine_latch import RefineLatch
	latch = RefineLatch(cfg, lambda: build_refine_calculator(cfg, args, with_tail=True),
	                    pos_metric=fit_pos_metric_from_args(args))
	# ABI 59: a diverged episode counts as the run's viability err limit in the tail column.
	latch.tail_cap_deg = float(getattr(args, "gate_err", 8.0) or 8.0)
	_restore_refine_latch(latch, args)
	# The winner marker and the stage checkpoints record the latch (_save_winner reads it).
	args._refine_latch = latch
	return latch


def _restore_refine_latch(latch, args) -> None:
	"""--resume-from-emergency: continue the dumped run's latch (fired / stage / generation
	/ reason / streak) from the dump's meta, in either resume mode — a latch that fired
	before the dump governs every later stage. A dump without the record (a run that had
	refinement off) leaves the latch fresh, and says so."""
	path = getattr(args, "resume_from_emergency", None)
	if not path:
		return
	from wnn.ram.strategies.phased import load_checkpoint, ControllerGenomeCodec
	ckpt = load_checkpoint(Path(path), ControllerGenomeCodec(), skip_population=True)
	state = ((getattr(ckpt, "extra", None) or {}).get("refine_latch")) if ckpt is not None else None
	if state is None:
		print("[refine] resume: the dump carries no latch record — the latch starts fresh", flush=True)
		return
	latch.restore(state)


def _stop_if_interrupted(res, strat) -> None:
	"""Raise RunInterrupted when the stage's GA stopped on a shutdown request.

	THE ROOT OF 15/10/2026 (_tw515 s3): GenericGAStrategy turns the cooperative
	stop into `break` + a normal OptimizerResult (stop_reason=SHUTDOWN), and every
	caller read that as a completed stage. Called right after optimize() (and its
	crash-save join, so the emergency dump is on disk), BEFORE anything prints
	"done", writes a stage-final checkpoint, scores a held-out, or carries the
	population into the next stage — the curricula included, since they all go
	through _run_arch_phase. A SHUTDOWN without the SIGTERM witness (the Rust flag
	seen set spuriously) is not a finished stage either."""
	from wnn.control.cancel_state import RunInterrupted, sigterm_received
	from wnn.ram.strategies.connectivity.framework.results import StopReason
	stopped = getattr(res, "stop_reason", None) == StopReason.SHUTDOWN
	if stopped or sigterm_received():
		name = getattr(strat, "name", "stage")
		gens = getattr(res, "iterations_run", "?")
		raise RunInterrupted(
			f"{name} stopped on a shutdown request at gen {gens} — NOT a completed stage "
			f"(no done line, no stage-final checkpoint, no held-out); the emergency dump "
			f"is the resume point")


def _resume_ga_state_if_targeted(strat, args, stage_num: int) -> None:
	"""--resume-from-emergency with --resume-mode same CONTINUES the dumped stage.

	The population still arrives through initial_population (main → _run_one);
	the GA control state — generation, patience tracker, adaptive escalation — is
	restored here through the SHARED template entry point the IDS path uses too
	(OptimizationTemplate.resume_state_from_checkpoint, WNN-1). Until 26/09/2026 the
	controller restored none of it: a resumed stage restarted at gen 0 with its
	full generation budget, patience 0 and base pop/mutation. Reads the dump's
	header only (skip_population), so the population is not decoded twice. Other
	stages, and --resume-mode next, start fresh."""
	path = getattr(args, "resume_from_emergency", None)
	if not path or getattr(args, "resume_mode", "same") != "same":
		return
	from wnn.ram.strategies.phased import load_checkpoint, ControllerGenomeCodec
	ckpt = load_checkpoint(Path(path), ControllerGenomeCodec(), skip_population=True)
	if ckpt is None or str(ckpt.phase_key) != str(stage_num):
		return
	strat.resume_state_from_checkpoint(ckpt)
	print(f"[resume] Stage {stage_num} ({strat.name}): continuing AT generation "
	      f"{strat._resume_start_gen} with the dumped GA state", flush=True)

from wnn.control.provenance import arch_token, collect_provenance, obs_pwm_convention
from wnn.control.pos_floor import fit_pos_metric_from_args, zrank_pos_floor_from_args
from wnn.control.refine_config import (mid_armed_from_args, refine_config_from_args, refine_token,
                                      refine_weights_record, validate_refine_args)
from wnn.control.select_tail import (SELECT_TAIL_MODES, genome0_rows, new_episode_sink, select_tail_mode,
                                     select_tail_token, tail_cell, tail_footer, tail_rank_winner,
                                     tail_value, validate_select_tail)
from wnn.control.ga_dedupe_population import (GA_DEDUPE_POPULATION_MODES, ga_dedupe_meta,
                                              ga_dedupe_population_on, ga_dedupe_token,
                                              validate_ga_dedupe_population)
from wnn.control.stage_select_dedupe import (STAGE_SELECT_DEDUPE_MODES, dedupe_footer,
                                             dedupe_stage_candidates, dedupe_token, twin_rows,
                                             validate_stage_select_dedupe)
from wnn.control.val_track_periods import (track_val_footer, track_val_token, val_episode_configs,
                                           validate_track_val_T)
from wnn.control.hold_select import (SELECT_HOLD_MODES, SELECT_HOLD_POOLS, full_pool_extras, hold_armed, hold_cell,
                                     hold_footer, hold_gate_survivors, hold_gate_winner, hold_pool_full,
                                     hold_rank_winner, off_mode_ranks, select_hold_mode, survivor_pool_winner,
                                     hold_token, hold_value, new_wobble_sink, val_hold_episode_config,
                                     validate_select_hold)
from wnn.control.select_screen import (screen_armed, screen_footer, screen_token, screen_top, screen_top_members,
                                       screen_winner, validate_select_screen)
from wnn.control.val_units import (DEFAULT_VAL_UNITS, checked_val_unit_seeds, val_units_count,
                                   val_units_line, validate_val_units)
from wnn.control.train_ics import (train_ic_header, train_ic_overrides, train_ic_token,
                                   validate_train_ics)
from wnn.control.threshold_calibration import (
	CALIB_LADDERS, CALIB_REGIMES, calibration_from_args,
)
from wnn.control.evaluator import (
	yaw_lead_tau_from_args,
	ControllerSpec, ControllerEvaluator, arch_shape_from_spec, spec_from_arch,
	fit_thresholds_from_pid_rollouts,
	collect_student_feature_samples,
	calib_episode_config as _calib_ec,
	train_asym_token,
	train_lag_token,
	train_jitter_token,
	train_plant_token,
	teacher_priv_token,
	resolve_output_decode,
)
from wnn.control.arch_strategy import (
	ControllerArchGAStrategy, ControllerArchTSStrategy,
	ControllerMemoryGAStrategy, ControllerMemoryTSStrategy,
	default_controller_arch_config,
)
from wnn.control.ga_strategy import (default_controller_ga_config,
                                     search_aggregation as _search_aggregation,
                                     select_aggregation as _select_aggregation,
                                     gate_args as _gate_args)
from wnn.control.ga_memory import record_address_universe
from wnn.control.recurrent_genome import (
	RecurrentArchGenome, MemoryPayload, CONN_POLICY_NAMES, conn_policy_from_name,
)
from wnn.control.controller_grid_search import _steady_str
from wnn.control.fsn_settings import add_fsn_args
from wnn.control.training import EpisodeConfig, make_pid_action_fn
from wnn.control.dagger import eval_closed_loop_reset
from wnn.control.pid import AttitudePID, AttitudePIDConfig
from wnn.control.reward_gated import RewardGatedConfig
from wnn.control.gate_lambdas import gate_lambda_line, resolve_gate_lambdas, reward_lambda
from wnn.ram.strategies.optimization_dimension import OptimizationDimension
from wnn.seeds import resolve_seed_set, log_seed_set, record_seed_set


# Arch dimension → pipeline stage number (NEURONS is always Stage 1, BITS 2,
# CONNECTIONS 3; MEMORY is Stage 4, wired directly in _run_memory_phase). Lets a
# phase function self-derive its stage identity for _wire_cancel from `dimension`
# alone.
_STAGE_BY_DIM = {
	OptimizationDimension.NEURONS:     1,
	OptimizationDimension.BITS:        2,
	OptimizationDimension.CONNECTIONS: 3,
}


# -----------------------------------------------------------------------------
# Shape / spec plumbing
# -----------------------------------------------------------------------------

def grid_output_neuron_axis(args) -> list[int]:
	"""The Stage-0 output-neuron axis, in OUTPUT-NEURON units.

	output_neurons IS the PWM decode resolution: evaluator.spec_from_arch derives
	`levels_per_motor = output_neurons // num_motors`, so 64 = 4 motors × 16 levels.
	Sweeping it sweeps thermometer precision, not just capacity.

	Default (flag absent) = the single point implied by --levels, i.e. exactly the
	pre-flag behaviour. Every value must be a whole multiple of the OUTPUT QUANTUM,
	else the floor division silently truncates the resolution the user asked for.

	The quantum is num_motors, DOUBLED under the antagonist decode (BINARY's default,
	or --output-decode antagonist): the E/I split needs an even levels_per_motor for a
	symmetric split (odd L drifts neutral off 0.5), so arch_shape_from_spec sets
	output_quantum = 2·num_motors there. Validating
	against num_motors alone would let a BINARY run request an odd level count that
	neurogenesis can never actually hold."""
	num_motors = int(getattr(args, "_geometry_num_motors", 4))
	# Keyed on the DECODE (like arch_shape_from_spec), not the memory mode: QUAD +
	# --output-decode antagonist also needs even levels (08/11/2026 — the mode-keyed
	# check let it request an odd level count the Rust controller then refused).
	antagonist = resolve_output_decode(getattr(args, "output_decode", None),
	                                   getattr(args, "memory_mode", "")) == "antagonist"
	quantum = num_motors * 2 if antagonist else num_motors
	requested = getattr(args, "grid_output_neurons", None)
	if not requested:
		return [num_motors * int(args.levels)]
	bad = [on for on in requested if on <= 0 or on % quantum]
	if bad:
		raise ValueError(
			f"--grid-output-neurons {bad} is not a positive multiple of the output quantum "
			f"{quantum} (num_motors={num_motors}"
			f"{', doubled for the antagonist decode (even levels)' if quantum != num_motors else ''}). "
			f"output_neurons = num_motors · levels_per_motor, so use e.g. "
			f"{' '.join(str(num_motors * lv) for lv in (16, 24, 32))} for 16/24/32 levels.")
	return [int(on) for on in requested]


def grid_point_count(args) -> int:
	"""Stage-0 grid cardinality across all three axes (before validity filtering)."""
	return (len(args.grid_state_neurons) * len(args.grid_bits)
	        * len(grid_output_neuron_axis(args)))


def apply_output_neuron_ceiling(args, arch_cfg) -> None:
	"""Apply --max-output-neurons, then reconcile it with the Stage-0 output axis.

	The ceiling stays a HARD bound: output cells are the other half of the
	per-genome memory that balloons NEURONS into OOM (24/07/2026 — the uncapped
	default 4·levels·q let a NEURONS population thrash the box to 0 free RAM →
	jetsam). The GA may still shrink below it.

	If --grid-output-neurons asks the grid to explore ABOVE that ceiling we refuse
	loudly instead of clamping, because clamping would report "searched 128 output
	neurons" while having searched 64 — a silent truncation of the stated design."""
	if getattr(args, "max_output_neurons", None):
		arch_cfg.max_output_neurons = min(arch_cfg.max_output_neurons, int(args.max_output_neurons))
		arch_cfg.min_output_neurons = min(arch_cfg.min_output_neurons, arch_cfg.max_output_neurons)
	grid_max = max(grid_output_neuron_axis(args))
	if grid_max > arch_cfg.max_output_neurons:
		raise ValueError(
			f"--grid-output-neurons tops out at {grid_max}, above the output-neuron ceiling "
			f"{arch_cfg.max_output_neurons} — the grid winner would be clamped straight back "
			f"down. Raise --max-output-neurons to >= {grid_max}, or lower the grid axis.")


# ABI 62 (CTRL-69): the rate-error low-pass default, E50 (docs/ctrl69_rate_err_precheck.md).
OBS_RATE_ERR_TAU_DEFAULT = 0.05


def _resolve_ctbr(args, ec) -> None:
	"""ABI 38: resolve --output-mode into args._ctbr (the ControllerSpec.ctbr dict, or
	None) ONCE, with the cascade's refusals, so every _make_spec call of the run
	carries the same inner loop. The inner loop is the airframe's firmware rate PID
	as EpisodeConfig.cascade_kwargs hands it to the trainer and the rivals."""
	args._ctbr = None
	cascade_obs = {"--obs-ctbr-sp-prev": bool(getattr(args, "obs_ctbr_sp_prev", False)),
	               "--obs-rate-i": bool(getattr(args, "obs_rate_i", False)),
	               "--obs-rate-err": bool(getattr(args, "obs_rate_err", False)),
	               "--obs-cascade-dhat": bool(getattr(args, "obs_cascade_dhat", False)),
	               "--obs-cascade-dhat-residual": bool(getattr(args, "obs_cascade_dhat_residual", False))}
	rate_loop = _resolve_rate_loop_obs(args)
	if getattr(args, "output_mode", "pwm") != "ctbr":
		if getattr(args, "ctbr_absolute_banks", None) is not None:
			raise SystemExit("--ctbr-absolute-banks needs --output-mode ctbr (it names CTBR banks).")
		on = [f for f, v in cascade_obs.items() if v]
		if on:
			raise SystemExit(f"{', '.join(on)} need --output-mode ctbr (they read the cascade's inner rate "
			                 "loop / run the cascade teacher's observer) — on the motor path they would be inert.")
		return
	# The cascade decodes ABSOLUTELY (design §2.4: the inner rate integrator replaces
	# the accumulator); the delta law is the explicit --ctbr-delta-law ablation.
	args.delta_control = bool(getattr(args, "ctbr_delta_law", False))
	bad = [flag for flag, on in (("--obs-pwm", args.obs_pwm),
	                             ("--decouple-outputs", getattr(args, "decouple_outputs", False)),
	                             ("--obs-dhat", getattr(args, "obs_dhat", False)),
	                             ("--dhat-ff", getattr(args, "dhat_ff", False)))
	       if on]
	if float(getattr(args, "delta_label_scale", 1.0)) != 1.0:
		bad.append("--delta-label-scale")
	if bad:
		# Rule 6b (CTRL-155): the old reason "the cascade has no hidden accumulator" was false under
		# --ctbr-delta-law; its CTBR accumulator is exposed by --obs-ctbr-sp-prev instead.
		raise SystemExit(f"--output-mode ctbr refuses {', '.join(bad)} (--obs-pwm is the MOTOR-level actuator "
		                 "feature and the inner loop owns the motors — the CTBR delta-law accumulator is "
		                 "--obs-ctbr-sp-prev; the banks are already the control axes; the torque disturbance "
		                 "is the inner rate integrator's job).")
	if cascade_obs["--obs-ctbr-sp-prev"] and not args.delta_control:
		raise SystemExit("--obs-ctbr-sp-prev needs --ctbr-delta-law (an absolute CTBR decode holds no accumulator "
		                 "to expose).")
	teachers = {args.teacher,
	            *_parse_teacher_list(getattr(args, "teacher_schedule", ""), "--teacher-schedule"),
	            *_parse_teacher_list(getattr(args, "teacher_blend", ""), "--teacher-blend")}
	if not teachers <= {"pid", "mpcof"}:
		raise SystemExit(f"--output-mode ctbr: teacher(s) {sorted(teachers - {'pid', 'mpcof'})} define no "
		                 "rate-level decision — use pid (the firmware attitude stage) or mpcof.")
	from wnn.control.evaluator import ctbr_spec_dict, CTBR_DEFAULT_RATE_MAX, CTBR_DEFAULT_GAMMA
	from wnn.control.ctbr_absolute_banks import CtbrAbsoluteBanks
	args._ctbr = ctbr_spec_dict(
		ec,
		rate_max=tuple(args.ctbr_rate_max) if args.ctbr_rate_max else CTBR_DEFAULT_RATE_MAX,
		coll_max=args.ctbr_coll_max,
		gamma=tuple(args.ctbr_gamma) if args.ctbr_gamma else CTBR_DEFAULT_GAMMA,
		obs_rate_i=cascade_obs["--obs-rate-i"],
		obs_cascade_dhat=cascade_obs["--obs-cascade-dhat"],
		obs_cascade_dhat_residual=cascade_obs["--obs-cascade-dhat-residual"],
		obs_rate_i_axes=rate_loop["obs_rate_i_axes"],
		obs_rate_err_tau=rate_loop["obs_rate_err_tau"],
		obs_rate_err_axes=rate_loop["obs_rate_err_axes"],
		absolute_banks=CtbrAbsoluteBanks.from_args(args).mask,  # CTRL-155 A1 (ABI 101)
		obs_sp_prev=cascade_obs["--obs-ctbr-sp-prev"])  # CTRL-155 A2 (ABI 101)
	c = args._ctbr
	print(f"[CTBR] output_mode=ctbr: WNN outer loop at {1000.0 / max(int(args.action_repeat), 1) / (ec.dt * 1000.0):g} Hz "
	      f"(action_repeat {args.action_repeat}) over the firmware rate PID at {c['attitude_hz']:g} Hz; "
	      f"banks [T, p, q, r] range={c['range']} gamma={c['gamma']}; teacher={args.teacher}; "
	      f"delta_control={'on (ablation)' if args.delta_control else 'off (absolute)'}")
	if c.get("obs_rate_i") or c.get("obs_dhat_plant") is not None:
		n_ri = bin(int(c.get("obs_rate_i_axes", 7))).count("1")
		print(f"[CTRL-38] cascade input blocks: rate-I {f'ON (+{n_ri}: I/i_limit)' if c.get('obs_rate_i') else 'off'}; "
		      f"d̂ {'ON (+3: teacher observer, plant ' + str(c['obs_dhat_plant']) + ')' if c.get('obs_dhat_plant') is not None else 'off'}")
	_print_rate_loop_obs(c)
	if c.get("obs_sp_prev"):
		print(f"[CTRL-155] A2 previous-setpoint input ON (+4: sp_prev / range per bank, first in the cascade block); "
		      f"delta labels {'ON' if getattr(args, 'dagger_label_delta', False) else 'off'}")
	if c.get("absolute_banks"):
		print(f"[CTRL-155] absolute decode on banks {CtbrAbsoluteBanks(c['absolute_banks']).letters()} (the other banks keep "
		      f"the delta law: leak {args.delta_leak:g}, delta_max {args.delta_max:g})")


def _resolve_rate_loop_obs(args) -> dict:
	"""ABI 62 (CTRL-69): --obs-rate-i-axes / --obs-rate-err[-tau|-axes] -> the ctbr_spec_dict
	kwargs (axis bitmasks, tau or None), refusing a subset / tau given without its block."""
	from wnn.control.feature_layout import axes_mask
	ri_axes = axes_mask(getattr(args, "obs_rate_i_axes", None) or "roll,pitch,yaw")
	re_axes = axes_mask(getattr(args, "obs_rate_err_axes", None) or "roll,pitch,yaw")
	on = bool(getattr(args, "obs_rate_err", False))
	if ri_axes != 7 and not getattr(args, "obs_rate_i", False):
		raise SystemExit("--obs-rate-i-axes needs --obs-rate-i (an axis subset of an absent block).")
	if not on and (re_axes != 7 or getattr(args, "obs_rate_err_tau", None) is not None):
		raise SystemExit("--obs-rate-err-tau / --obs-rate-err-axes need --obs-rate-err.")
	tau = getattr(args, "obs_rate_err_tau", None)
	tau = OBS_RATE_ERR_TAU_DEFAULT if tau is None else float(tau)
	if on and not tau > 0.0:
		raise SystemExit(f"--obs-rate-err-tau {tau}: the low-pass time constant must be > 0 s.")
	return {"obs_rate_i_axes": ri_axes, "obs_rate_err_tau": tau if on else None,
	        "obs_rate_err_axes": re_axes if on else 7}


def _print_rate_loop_obs(c: dict) -> None:
	"""ABI 62: the rate-loop inputs' banner line (only when one is not at its default)."""
	if c.get("obs_rate_err_tau") is None and "obs_rate_i_axes" not in c:
		return
	from wnn.control.feature_layout import axes_in
	names = lambda m: ",".join(("roll", "pitch", "yaw")[a] for a in axes_in(m))
	ri = f"rate-I axes {names(c.get('obs_rate_i_axes', 7))}" if c.get("obs_rate_i") else "rate-I off"
	re_ = (f"rate error ON (tau {c['obs_rate_err_tau']:g} s, axes {names(c.get('obs_rate_err_axes', 7))}, "
	       f"e/range one-pole LPF)" if c.get("obs_rate_err_tau") is not None else "rate error off")
	print(f"[CTRL-69] cascade rate-loop inputs (model-free): {ri}; {re_}")


def _ctbr_rival_hold(args) -> "int | None":
	"""ABI 38: the cascade rivals' outer hold (the student's action_repeat) for a
	ctbr run, None for a motor-level run (no extra rival rows)."""
	return max(int(args.action_repeat), 1) if getattr(args, "_ctbr", None) is not None else None


def _make_spec(state_neurons: int, levels: int, bits: int,
               delta_control: bool = True, delta_leak: float = 0.95,
               delta_max: float = 0.1, delta_gamma: float = 1.0,
               delta_label_scale: float = 1.0, dagger_label_delta: bool = False,
               obs_tilt_p: bool = False, obs_tilt_i: bool = False,
               obs_peraxis_p: bool = False, obs_peraxis_i: bool = False,
               obs_peraxis_yaw: bool = True,
               obs_pwm: bool = False,
               obs_yaw_err: bool = False, obs_yaw_err_i: bool = False,
               dhat_b: "tuple[float, float, float] | None" = None,
               dhat_l_gain: float = 0.05,
               dhat_ff: bool = False, dhat_ff_clamp: float = 0.30,
               obs_collective_cmd: bool = False, obs_alt_err: bool = False,
               obs_vz: bool = False,
               obs_pos_err_xy: bool = False, obs_vel_xy: bool = False,
               obs_att_estimator: bool = False,
               obs_att_bias_pred: bool = False,
               integral_leak: float = 0.99, integral_scale: float = 1.0,
               yaw_integral_leak: float | None = None,
               obs_tilt_ref_err: tuple | None = None,
               obs_yaw_trim_err: bool = False,
               obs_yaw_trim_err_p: bool = False,
               obs_yaw_from_att_est: bool = False,
               delta_max_yaw: float | None = None,
               yaw_trim_ff: bool = False,
               delta_leak_yaw: float | None = None,
               obs_yaw_lead: float | None = None,
               obs_vel_err_xy: bool = False, obs_acc_ref_xy: bool = False,
               obs_pos_err_xy_i: float | None = None, obs_outer_twins: str | None = None,
               obs_accz_twin: str | None = None, obs_mid_twins: str | None = None,
               obs_thrust_err: bool = False,
               obs_thrust_err_cuts: str | None = None,
               dt: float = 0.001,
               decouple_outputs: bool = False, bits_per_feature: int = 8,
               feature_balance_ratio: float = 0.0,
               conn_policy: str = "spread", conn_policy_min: int = 2,
               conn_mutation_scope: str = "free",
               receptive_fields: str = "off", rf_cross: float = 0.2, rf_twin_share: tuple = (),
               drop_features: tuple = (),
               feature_specialisation: "object | None" = None,
               output_full_window: bool = False, frame_stride: int = 1,
               target_levels: int = 0,
               threshold_gamma: float = 1.0,
               action_repeat: int = 1,
               output_bits: "int | None" = None,
               num_motors: int = 4,
               input_window_k: int = 4,
               memory_mode: str = "QUAD_WEIGHTED",
               output_decode: "str | None" = None,
               ctbr: "dict | None" = None) -> ControllerSpec:
	"""Build a ControllerSpec from a (state_neurons, levels, bits) grid point.
	`bits` becomes BOTH state_bits_per_neuron and output_bits_per_neuron, matching
	the grid-search convention (the GA can later split them in the BITS phase).

	delta_control (default True, 08/06/2026): the output decodes to a per-step PWM
	DELTA with a leaky accumulator — a structural integrator that offloads PID's
	I-term out of the (currently untrained) recurrent state. Empirically +5pp
	stability (71→76% @leak=0.95) vs the old hardcoded False. It's a PARTIAL fix
	(the policy is still memoryless — see project_controller_stability_diagnosis);
	the full fix is training the state as a learned integrator. The grid spec's
	delta_control/leak propagate to all later stages via spec_from_arch(base).

	input_window_k (CLI --input-window-k, default 4): how many past timesteps of
	sensor features the address window carries. It grows the input POOL linearly
	(k·nf·bits_per_feature) but NOT the address space — that stays 2^(prefix+suffix)
	— so the cost is sampling coverage, not memory. Pair a raise with more neurons.
	It is a shared scalar, not a gene: the batched evaluator requires num_motors,
	bits_per_feature and input_window_k to agree across every genome in a pass."""
	return ControllerSpec(
		num_motors=num_motors, levels_per_motor=levels, bits_per_feature=bits_per_feature,
		input_window_k=input_window_k,
		state_neurons=state_neurons,
		state_bits_per_neuron=bits, output_bits_per_neuron=(output_bits if output_bits is not None else bits),
		delta_control=delta_control, delta_leak=delta_leak, delta_max=delta_max,
		delta_gamma=delta_gamma, delta_label_scale=delta_label_scale,
		dagger_label_delta=dagger_label_delta,
		obs_tilt_p=obs_tilt_p, obs_tilt_i=obs_tilt_i,
		obs_peraxis_p=obs_peraxis_p, obs_peraxis_i=obs_peraxis_i,
		obs_peraxis_yaw=obs_peraxis_yaw,
		obs_pwm=obs_pwm,
		obs_yaw_err=obs_yaw_err, obs_yaw_err_i=obs_yaw_err_i,
		dhat_b=dhat_b, dhat_l_gain=dhat_l_gain, dhat_ff=dhat_ff, dhat_ff_clamp=dhat_ff_clamp,
		obs_collective_cmd=obs_collective_cmd, obs_alt_err=obs_alt_err, obs_vz=obs_vz,
		obs_pos_err_xy=obs_pos_err_xy, obs_vel_xy=obs_vel_xy,
		obs_att_estimator=obs_att_estimator,
		obs_att_bias_pred=obs_att_bias_pred,
		integral_leak=integral_leak, integral_scale=integral_scale,
		yaw_integral_leak=yaw_integral_leak,
		obs_tilt_ref_err=obs_tilt_ref_err,
		obs_yaw_trim_err=obs_yaw_trim_err,
		obs_yaw_trim_err_p=obs_yaw_trim_err_p,
		obs_yaw_from_att_est=obs_yaw_from_att_est,
		delta_max_yaw=delta_max_yaw,
		yaw_trim_ff=yaw_trim_ff,
		delta_leak_yaw=delta_leak_yaw,
		obs_yaw_lead=obs_yaw_lead,
		obs_vel_err_xy=obs_vel_err_xy, obs_acc_ref_xy=obs_acc_ref_xy,  # ABI 78 (CTRL-101)
		obs_pos_err_xy_i=obs_pos_err_xy_i, obs_outer_twins=obs_outer_twins,  # CTRL-131/132 (ABI 86)
		obs_accz_twin=obs_accz_twin,  # CTRL-144 arm A (no ABI change)
		obs_mid_twins=obs_mid_twins,  # CTRL-157/158 (ABI 101)
		obs_thrust_err=obs_thrust_err,  # CTRL-144 arm B (ABI 88)
		obs_thrust_err_cuts=obs_thrust_err_cuts,  # CTRL-144 arm B(c) (no ABI change)
		dt=dt,
		decouple_outputs=decouple_outputs,
		feature_balance_ratio=feature_balance_ratio,
		conn_policy=conn_policy, conn_policy_min=conn_policy_min,
		conn_mutation_scope=conn_mutation_scope,
		receptive_fields=receptive_fields, rf_cross=rf_cross, rf_twin_share=tuple(rf_twin_share),  # CTRL-150 (ABI 96)
		drop_features=tuple(drop_features),
		feature_specialisation=feature_specialisation,
		output_full_window=output_full_window, frame_stride=frame_stride,
		target_levels=target_levels,
		threshold_gamma=threshold_gamma,
		action_repeat=action_repeat,
		memory_mode=memory_mode,
		output_decode=output_decode,
		ctbr=ctbr,
	)


def _spec_from_best(best: RecurrentArchGenome, base: ControllerSpec) -> ControllerSpec:
	"""ControllerSpec carrying the previous stage's WINNING shape. The next stage
	resets its seed/arch dims from this so create_random_genome/MEMORY universe
	recording pin to the right reference."""
	return spec_from_arch(best, base)




# -----------------------------------------------------------------------------
# Stage 0 — Grid search
# -----------------------------------------------------------------------------

def _geometry_from_args(args, base_seed: int):
	"""Overactuated residual mode (Phase 2 step 4): build the TRUE-vehicle
	GeometryConfig + AllocResidualConfig from --geometry preset + perturbation
	magnitudes. Presets and the tilt/position perturbation math live in Rust
	(AttitudeSim) — Python only reads the resulting rows back (geometry_rows),
	so there is exactly one implementation. Per-rotor perturbation draws are
	seeded from the base seed → reproducible true-vehicle tables per run.
	Returns (GeometryConfig|None, AllocResidualConfig|None)."""
	preset = getattr(args, "geometry", None)
	if not preset:
		return None, None
	from wnn.control._accel import AttitudeSim
	from wnn.control.training import AllocResidualConfig, GeometryConfig
	sim = AttitudeSim()
	if preset == "octo-x":
		sim.set_geometry_octo_x(0.075, 2.4, 0.05)
	elif preset == "canted-hex":
		sim.set_geometry_canted_hex(0.075, 2.4, 0.05, float(args.geometry_cant))
	elif preset == "quad-plus":
		sim.set_geometry_quad_plus(0.075, 2.4, 0.05)
	else:
		raise SystemExit(f"--geometry: unknown preset {preset!r}")
	nominal = [list(r) for r in sim.geometry_rows()]
	n = len(nominal)
	rng = np.random.default_rng(((base_seed or 0) * 2654435761 + 0x9E0) % (2**63))
	tilt_mag = float(getattr(args, "geometry_tilt_err", 0.0))
	pos_mag = float(getattr(args, "geometry_pos_err", 0.0))
	if tilt_mag > 0.0 or pos_mag > 0.0:
		tilts = [float(rng.uniform(-tilt_mag, tilt_mag)) for _ in range(n)]
		poss = [[float(rng.uniform(-pos_mag, pos_mag)) for _ in range(3)] for _ in range(n)]
		sim.perturb_geometry(tilts, poss)
	true_rows = [list(r) for r in sim.geometry_rows()]
	asym = None
	asym_mag = float(getattr(args, "rotor_asym", 0.0))
	if asym_mag > 0.0:
		asym = [float(1.0 + rng.uniform(-asym_mag, asym_mag)) for _ in range(n)]
	geo = GeometryConfig(rows=true_rows, rotor_asym=asym)
	ar = AllocResidualConfig(
		nominal_rows=nominal,
		scale=float(getattr(args, "alloc_scale", 1.0)),
		clamp=float(getattr(args, "alloc_clamp", 0.15)),
		tau_max=float(getattr(args, "alloc_tau_max", 0.144)))
	return geo, ar


def stage0_grid(args, ec: EpisodeConfig, seed: int):
	"""Grid over (state_neurons × bits). Returns
	(winner_spec, seed_population, winner_metrics, wall_time, thresholds).

	Delegates to ControllerGridSearch (the shared GenericGridSearch core): every
	valid (sn, b) shape is evaluated once through ONE shared mixed-shape evaluator,
	ranked by the controller fitness calculator (NOT raw CE), and the top-K shapes
	are expanded into a full seed population (size --pop) that seeds Stage 1 —
	instead of discarding all but the single winner. `seed_population[0]` is the
	fitness-best genome; its spec is `winner_spec`.
	"""
	return _grid_result(*_grid_search(args, ec, seed))


def _grid_search(args, ec: EpisodeConfig, seed: int):
	"""(ControllerGridSearch, outcome) — the grid object is kept for the refit, which
	trains the winner with the grid's own evaluator and ladder."""
	from wnn.control.controller_grid_search import ControllerGridSearch
	gs = ControllerGridSearch(args, ec, seed)
	return gs, gs.run()


def _grid_result(gs, outcome):
	"""stage0_grid's 5-tuple from a finished grid."""
	return outcome.best_point.spec, outcome.seed_population, outcome.best_metrics, gs.elapsed, gs.thresholds


def _stage0_with_refit(args, ec: EpisodeConfig, seeds, seed: int):
	"""Stage 0, plus the student-state refit round when --threshold-refit-from-student
	is set: roll the trained grid winner out, pool its states into the run's
	calibration (args._threshold_refit_samples -> ThresholdCalibration.student_samples,
	read by EVERY later fit site), then REGRID under the refit ladder."""
	from wnn.control.cancel_state import raise_if_interrupted
	args._threshold_refit_samples = None   # per run: never inherit a previous run's pool
	gs, outcome = _grid_search(args, ec, seed)
	raise_if_interrupted("GRID (stage 0) — its scores after the signal are cancelled evaluations")
	if _refit_thresholds_from_student(args, ec, seeds, gs, outcome.seed_population):
		gs, outcome = _grid_search(args, ec, seed)
		raise_if_interrupted("GRID regrid (stage 0)")
	return _grid_result(gs, outcome)


# -----------------------------------------------------------------------------
# Stages 1-4 — single-dimension GA phases (warm-started)
# -----------------------------------------------------------------------------

def _build_ga_config(args, gens: int, patience: int, mutation_rate=None):
	"""GAConfig per stage. The controller defaults (reward ranking, no acc floor)
	+ our per-stage overrides (pop/gens/patience/elitism/crossover).

	mutation_rate: per-stage override, None = leave the canonical 0.1 alone. It is a
	PARAMETER rather than an args read because BOTH the arch stages and MEMORY build
	their config here, and `genome.mutate` means a different thing per dimension
	(resample connection taps vs perturb cells). A single args read would move both at
	once and make any mutation A/B a two-factor experiment."""
	gacfg = default_controller_ga_config(
		population_size=args.pop, generations=gens,
		weight_err_sq=args.fit_weight_err_sq,
		weight_stable=args.fit_weight_stable,
		weight_jerk=args.fit_weight_jerk,
		weight_mono=args.fit_weight_mono,
		weight_steady=args.fit_weight_steady,
		weight_effort=getattr(args, "fit_weight_effort", 0.0),
		# The GA stages ARE the search (`--strategy ts` is not the default), so
		# omitting these here made --fit-weight-alt inert no matter how correctly
		# every layer below forwarded it. 18/08: this was missed on the first fix
		# because the TS sibling was patched and the GA path was verified by
		# calling default_controller_ga_config directly — which proves the
		# FUNCTION forwards the weight, not that this caller passes it.
		weight_alt=getattr(args, "fit_weight_alt", 0.0),
		weight_pos=getattr(args, "fit_weight_pos", 0.0),
		# In-search aggregation (19/08): None = legacy harmonic. Same lesson as
		# the weights above — this caller passing it is what makes the flag real.
		aggregation=_search_aggregation(args),
		zrank_clamp=getattr(args, "zrank_clamp", 3.0),
		zrank_mad_floor=getattr(args, "zrank_mad_floor", False),
		zrank_pos_floor=zrank_pos_floor_from_args(args),  # CTRL-48: GA pool ranking
		fit_pos_metric=fit_pos_metric_from_args(args),     # CTRL-48 block 10b
		# Viability gate (21/08): same caller-must-pass-it lesson as alt/pos.
		gate_stable_min=_gate_args(args)[0],
		gate_err_max=_gate_args(args)[1],
	)
	gacfg.patience = patience
	gacfg.elitism_pct = args.elitism
	gacfg.crossover_rate = args.crossover_rate
	if mutation_rate is not None:
		gacfg.mutation_rate = float(mutation_rate)
	gacfg.check_interval = args.check_interval
	# Magnitude-aware patience (controller redesign (a), 16/06/2026). Opt-in; when
	# off the early-stopper keeps watching the rank-WHM (comparable with the cohort
	# + C10 sweep). When on, it watches err°/stable% magnitude — recovers patience
	# proportional to real improvement so genuine jumps don't get mis-early-stopped.
	gacfg.magnitude_aware_patience = args.magnitude_aware_patience
	gacfg.patience_tracks_pool0 = args.patience_track_pool0
	# E1 random immigrants: fraction of each gen's offspring drawn fresh from
	# create_random_genome (applies to BOTH arch and memory stages — the memory
	# strategy's create_random_genome makes fresh random cell-genomes).
	gacfg.immigrant_fraction = args.immigrants
	# CTRL-120: one copy per genome fingerprint in every carried population (off = legacy).
	gacfg.dedupe_population = ga_dedupe_population_on(args)
	return gacfg


def _build_ts_config(args, gens: int, patience: int):
	"""TSConfig per stage (--strategy ts, 19/07/2026 single-layer promotion).
	Mirrors _build_ga_config: same controller fitness weights + patience knobs
	(all live on the shared OptimizationConfig base). iterations ⇢ gens and
	neighbors_per_iter ⇢ pop, so a TS stage consumes a comparable eval budget
	per 'generation' to the GA it replaces."""
	from wnn.control.arch_strategy import default_controller_ts_config
	from wnn.ram.fitness import FitnessCalculatorType
	tscfg = default_controller_ts_config(iterations=gens, neighbors_per_iter=args.pop)
	multi_obj = (args.fit_weight_stable > 0 or args.fit_weight_jerk > 0
	             or args.fit_weight_mono > 0 or args.fit_weight_steady > 0
	             or getattr(args, "fit_weight_effort", 0.0) > 0
	             or getattr(args, "fit_weight_alt", 0.0) > 0
	             or getattr(args, "fit_weight_pos", 0.0) > 0)
	if multi_obj:
		tscfg.fitness_calculator_type = FitnessCalculatorType.CONTROLLER_HARMONIC
	tscfg.fitness_weight_err_sq = args.fit_weight_err_sq
	tscfg.fitness_weight_stable = args.fit_weight_stable
	tscfg.fitness_weight_jerk = args.fit_weight_jerk
	tscfg.fitness_weight_mono = args.fit_weight_mono
	tscfg.fitness_weight_steady = args.fit_weight_steady
	tscfg.fitness_weight_effort = getattr(args, "fit_weight_effort", 0.0)
	tscfg.fitness_weight_alt = getattr(args, "fit_weight_alt", 0.0)
	tscfg.fitness_weight_pos = getattr(args, "fit_weight_pos", 0.0)
	tscfg.fitness_aggregation = _search_aggregation(args)
	tscfg.fitness_gate_stable_min, tscfg.fitness_gate_err_max = _gate_args(args)
	tscfg.zrank_clamp = getattr(args, "zrank_clamp", 3.0)
	tscfg.zrank_mad_floor = getattr(args, "zrank_mad_floor", False)
	tscfg.zrank_pos_floor = zrank_pos_floor_from_args(args)  # CTRL-48: TS pool ranking
	tscfg.fit_pos_metric = fit_pos_metric_from_args(args)     # CTRL-48 block 10b
	if tscfg.fitness_aggregation != "harmonic":
		# The single-objective CONTROLLER type has no aggregation knob — a
		# non-default aggregation needs the multi-objective calculator even
		# when only err² carries weight (mirrors default_controller_ga_config).
		tscfg.fitness_calculator_type = FitnessCalculatorType.CONTROLLER_HARMONIC
	tscfg.patience = patience
	tscfg.check_interval = args.check_interval
	tscfg.magnitude_aware_patience = args.magnitude_aware_patience
	tscfg.patience_tracks_pool0 = args.patience_track_pool0
	return tscfg


def _stage_header(idx: int, name: str, gens: int, patience: int, spec: ControllerSpec):
	bar = "=" * 72
	print(f"\n{bar}\n  STAGE {idx}: {name} ({gens} gens, patience {patience})\n{bar}")
	print(f"  seed-spec: state_neurons={spec.state_neurons}, "
	      f"output_neurons={spec.num_motors * spec.levels_per_motor}, "
	      f"state_bits={spec.state_bits_per_neuron}, "
	      f"output_bits={spec.output_bits_per_neuron}, "
	      f"levels={spec.levels_per_motor}")


def _log_split_pressure(res, label: str):
	"""Telemetry (22/06): surface the splitting trainer's integral-counter bottleneck.
	Reads g.pressure = (split_saturation, split_wish_bits) stamped at evaluation
	(evaluator.py). Disambiguates why the controller plateaus at a steady-state offset:
	  saturation>0      -> CAPACITY-bound  (separator observed, no free state -> grow state_neurons)  [Hyp1]
	  wish_bits non-empty -> CONNECTIVITY-bound (a state neuron should observe a bit it doesn't)        [Hyp2]
	  both ~0 + offset persists -> SELECTION/REWARD (integrator not selected/rewarded)                  [Hyp3, by elimination]
	"""
	def _p(g):
		p = getattr(g, "pressure", None)
		return (int(p[0]) if p else 0, tuple(p[1]) if (p and len(p) > 1) else ())
	best = getattr(res, "best_genome", None)
	pop = list(getattr(res, "final_population", None) or ([best] if best is not None else []))
	if not pop:
		return
	b_sat, b_wb = _p(best) if best is not None else (0, ())
	sats = [_p(g)[0] for g in pop]
	all_wb = set()
	for g in pop:
		all_wb.update(_p(g)[1])
	n_sat = sum(1 for s in sats if s > 0)
	mean_sat = sum(sats) / len(sats) if sats else 0.0
	print(f"  [split-pressure {label}] best: sn={getattr(best, 'state_neurons', '?')} "
	      f"saturation={b_sat} wish_bits={len(b_wb)}{sorted(b_wb)[:8]}  | "
	      f"pop: {n_sat}/{len(pop)} saturated (mean={mean_sat:.1f} max={max(sats) if sats else 0}) "
	      f"distinct_wish_bits={len(all_wb)}")


def _print_stage_result(idx: int, name: str, res, gens: int, dt: float, ev: ControllerEvaluator):
	"""Re-evaluate the winning genome so we can report the full metric tuple
	(CE, err, stable_rate) using the evaluator that drove the stage.

	The winner is final_population[0] — the genome the gen line, held-out report
	and stage-select all publish. NOT res.best_genome: that is the GA's frozen
	incumbent, replaced only when a z-score beats one minted in an EARLIER
	generation's frame, so it can lag pool[0] (CTRL-19 s4 NEURONS 25/10: gen 4
	took rank 1, this line still printed the gen-1 genome)."""
	pop = getattr(res, "final_population", None)
	best = pop[0] if pop else res.best_genome
	if best is None:
		print(f"  STAGE {idx} ({name}): NO BEST GENOME (iter={res.iterations_run})")
		return None
	# Pick the right scorer: MEMORY-stage genomes carry cells → score_genomes (no
	# training). Architecture-stage genomes carry no cells → evaluate_batch trains.
	# Residual mode (ec.geometry): ALWAYS score-only (no DAGGER; empty = neutral).
	_residual = getattr(getattr(ev, "episode_config", None), "geometry", None) is not None
	if _residual or getattr(best, "cells", None) is not None:
		m = ev.score_genomes([best])[0]
	else:
		m = ev.evaluate_batch([best])[0]
	sn, on = best.state_neurons, best.output_neurons
	sb, ob = best.state_bits_per_neuron, best.output_bits_per_neuron
	print(f"  STAGE {idx} ({name}) done: gen {res.iterations_run}/{gens}  "
	      f"steady={_steady_str(m)}  err={m.mean_attitude_error_deg:.2f}°  "
	      f"stable={m.acc*100:.1f}%  "
	      f"arch sn={sn} on={on} sb={sb} ob={ob}  ({dt:.0f}s, "
	      f"{dt/max(res.iterations_run,1):.1f}s/gen)")
	_log_fsn_stats(f"STAGE {idx} ({name})", ev.spec, best)
	_log_split_pressure(res, name)
	return m


def _fsn_runtime_for(spec: ControllerSpec, genome):
	"""WNN-11: the spec's FsnRuntime when FSN is on and `genome` is an arch genome, else None."""
	if getattr(spec, "feature_specialisation", None) is None or not hasattr(genome, "output_sampled"):
		return None
	from wnn.control.arch_strategy import _fsn_runtime
	return _fsn_runtime(spec)


def fsn_stats(spec: ControllerSpec, genome) -> "dict | None":
	"""WNN-11: the winner's FSN telemetry (realised specialist share, width mean/min/max,
	reachable bits); None when feature specialisation is off (no call, output unchanged)."""
	rt = _fsn_runtime_for(spec, genome)
	return None if rt is None else rt.stats(genome.output_sampled)


def _log_fsn_stats(label: str, spec: ControllerSpec, genome) -> None:
	"""WNN-11: one [fsn] line per stage result when FSN is on (silent when off)."""
	rt = _fsn_runtime_for(spec, genome)
	if rt is not None:
		print(f"  {rt.stats_line(label, genome.output_sampled)}")


def resolved_drop_features(args) -> tuple:
	"""CTRL-48: the run's excluded features — --drop-features names plus the set the
	grid MEASURED constant (args._drop_auto, --drop-constant-features). Sorted, unique."""
	explicit = [n.strip() for n in (getattr(args, "drop_features", "") or "").split(",") if n.strip()]
	return tuple(sorted(set(explicit) | set(getattr(args, "_drop_auto", ()) or ())))


def drop_token(args) -> str:
	"""Provenance drop= value: off | names:<a+b> | constant | constant+names:<a+b>."""
	names = [n.strip() for n in (getattr(args, "drop_features", "") or "").split(",") if n.strip()]
	parts = (["constant"] if getattr(args, "drop_constant_features", False) else []) \
		+ ([f"names:{'+'.join(sorted(set(names)))}"] if names else [])
	return "+".join(parts) or "off"


def _refuse_projection_combos(args) -> None:
	"""CTRL-45/48: both connection projections (receptive fields, excluded features)
	re-draw connections after every operator, so they refuse the creation laws they
	would silently break and the global feature-balance cap."""
	rf = getattr(args, "receptive_fields", "off") != "off"
	drops = bool(getattr(args, "drop_features", "")) or getattr(args, "drop_constant_features", False)
	if not (rf or drops):
		return
	flag = "--receptive-fields axis" if rf else "--drop-features/--drop-constant-features"
	if args.conn_policy != "spread":
		raise SystemExit(f"{flag} refuses --conn-policy {args.conn_policy}: the projection would break "
		                 "its min-m / frame structure (spread only).")
	if float(getattr(args, "feature_balance_ratio", 0.0)) > 1.0:
		raise SystemExit(f"{flag} refuses --feature-balance-ratio > 1: a global per-feature cap fights "
		                 "the projection (it moves bits TO an excluded / out-of-family feature).")


def _refuse_fsn_combos(args) -> None:
	"""WNN-11: FSN REPLACES the fresh-map policy, the index drift and the uniform resize of the
	OUTPUT layer, so the flags that configure those have nothing left to act on. They are refused
	(not silently ignored).

	FSN needs the single-layer recipe (--grid-state-neurons 0 --max-state-neurons 0). With sn > 0
	every state reshape moves each output address bit by a per-neuron amount the scalar cell
	remaps cannot express, so the output layer drops and relearns its cells on every NEURONS
	mutation (recurrent_genome._drop_variable_output_cells), and prefix + width can pass the MCU's
	uint32 key (not exportable). OPEN ITEM (Rule 6b, WNN-11): a per-neuron output-cell remap in
	ram_core + a prefix-aware export budget would make sn > 0 + FSN a supported combination."""
	if getattr(args, "feature_specialisation", "off") != "on":
		return
	grid_sn = [int(x) for x in (getattr(args, "grid_state_neurons", None) or [0])]
	if max(grid_sn) > 0 or getattr(args, "max_state_neurons", None) != 0:
		raise SystemExit("--feature-specialisation on needs the single-layer recipe "
		                 "(--grid-state-neurons 0 --max-state-neurons 0): with state neurons the "
		                 "variable-width output cells are dropped and relearned on every state reshape "
		                 "and the controller is not exportable (WNN-11 open item: per-neuron output "
		                 "cell remap).")
	if getattr(args, "conn_policy", "spread") != "spread":
		raise SystemExit(f"--feature-specialisation on replaces --conn-policy {args.conn_policy} "
		                 "(fresh output maps are drawn by quanta): use spread.")
	if float(getattr(args, "feature_balance_ratio", 0.0)) > 1.0:
		raise SystemExit("--feature-specialisation on refuses --feature-balance-ratio > 1: FSN magnifies "
		                 "chosen features on purpose; a global per-feature cap would undo it.")
	if getattr(args, "conn_mutation_scope", "free") != "free":
		raise SystemExit("--feature-specialisation on replaces --conn-mutation-scope (output connections "
		                 "move by unit re-level / swap): use free.")


def _refuse_rf_combos(args) -> None:
	"""CTRL-45 v1 refusals (design §4.4): combinations the axis projection would
	silently break, refused at arg-parse instead of flying a meaningless arm."""
	_refuse_projection_combos(args)
	_refuse_fsn_combos(args)
	_refuse_twin_share_combos(args)
	if getattr(args, "receptive_fields", "off") == "off":
		return
	if not 0.0 <= float(args.rf_cross) <= 1.0:
		raise SystemExit(f"--rf-cross must be in [0, 1] (got {args.rf_cross}).")
	if args.output_mode != "ctbr" and not getattr(args, "decouple_outputs", False):
		raise SystemExit("--receptive-fields axis needs --output-mode ctbr or --decouple-outputs: "
		                 "in PWM mode a bank is a MOTOR, which needs every axis (the drawn-family "
		                 "variant is the future answer there).")


def _refuse_calib_combos(args, ec) -> None:
	"""CTRL-48: calibration settings that cannot do what they say on this run."""
	cal = calibration_from_args(args)   # validates episodes / regime / ladder
	if cal.regime in ("train_mix", "self") and not (ec.translation and ec.airframe is not None):
		raise SystemExit(f"--calib-regime {cal.regime} samples from the training-cascade "
		                 "sampler, which needs --translation with an --airframe.")
	if cal.ladder == "centred" and float(getattr(args, "threshold_gamma", 1.0)) != 1.0:
		raise SystemExit("--calib-ladder centred places its own near-zero density; it refuses "
		                 "--threshold-gamma != 1 (two warps of the same ladder).")


def _refuse_twin_share_combos(args) -> None:
	"""CTRL-150: --rf-twin-share acts through the axis projection on the twin rows, so it needs both. With
	--feature-specialisation on the FSN projection replaces the RF one and does not carry the share yet: refused
	(OPEN ITEM, Rule 6b, CTRL-150: FsnRuntime.project would need the per-neuron twin exclusion)."""
	from wnn.control.rf_twin_share import rf_twin_share_from_args
	try:
		share = rf_twin_share_from_args(args)
	except ValueError as e:
		raise SystemExit(str(e))
	if share is None:
		return
	if getattr(args, "receptive_fields", "off") == "off":
		raise SystemExit("--rf-twin-share needs --receptive-fields axis: the share is carried by the axis projection "
		                 "(output banks), which does not run with receptive fields off.")
	if not (getattr(args, "obs_outer_twins", None) or getattr(args, "obs_accz_twin", None)):
		raise SystemExit("--rf-twin-share needs outer-twin rows (--obs-outer-twins / --obs-accz-twin): "
		                 "with no twin row there is nothing to share.")
	if getattr(args, "feature_specialisation", "off") == "on":
		raise SystemExit("--rf-twin-share refuses --feature-specialisation on: the FSN projection replaces the RF "
		                 "one and does not carry the twin share yet (open item, CTRL-150).")


def rf_token(args) -> str:
	"""Provenance rf= value: 'off' or 'axis:cross=<c>' (+ ':twin=T1R0.5P0.5Y1' under --rf-twin-share)."""
	mode = getattr(args, "receptive_fields", "off")
	if mode == "off":
		return "off"
	from wnn.control.rf_twin_share import rf_twin_share_from_args
	share = rf_twin_share_from_args(args)
	return f"{mode}:cross={float(args.rf_cross):g}" + (f":twin={share.token()}" if share is not None else "")


def _parse_teacher_list(spec: str, flag: str) -> list[str]:
	"""'lqr,pid' → ['lqr', 'pid']; empty/None → []. Validates names early so a
	typo fails at launch, not genome-eval time."""
	names = [s.strip() for s in (spec or "").split(",") if s.strip()]
	bad = [n for n in names if n not in ("pid", "lqr", "mpc", "lqi", "mpcof")]
	if bad:
		raise SystemExit(f"{flag}: unknown teacher(s) {bad} (choices: pid, lqr, mpc, lqi, mpcof)")
	return names


def _rg_tilts(args) -> tuple[float, float]:
	"""(easy, full) initial-tilt bounds of the DAgger trainer's curriculum (deg)."""
	easy = float(getattr(args, "rg_easy_tilt_deg", 8.0))
	full = float(getattr(args, "rg_full_tilt_deg", 30.0))
	if not (0.0 <= easy and 0.0 <= full):
		raise SystemExit(f"--rg-easy-tilt-deg/--rg-full-tilt-deg must be >= 0 (got {easy}/{full})")
	return easy, full


def _gate_lambda_header(args, ec: EpisodeConfig) -> str:
	"""The [GATE-λ] provenance line, at the tilt the trainer's rollouts are drawn at,
	plus the trainer's tilt curriculum next to the scorer's tilt."""
	easy, full = _rg_tilts(args)
	gate = getattr(args, "rg_gate", "improvement")
	gate_line = "" if gate == "improvement" else (
		f"\n[RG-GATE] DAgger episode gate = {gate}"
		+ (f" (q={getattr(args, 'rg_gate_quantile', 0.5):g})" if gate == "quantile" else " (every episode is written)"))
	return (gate_lambda_line(args, ec, math.radians(full))
	        + f"\n[RG-TILT] DAgger trainer tilt curriculum {easy:g}°→{full:g}° "
	          f"(checkpoint eval at {full:g}°); scorer --tilt {getattr(args, 'tilt', float('nan')):g}°"
	        + gate_line
	        + ("" if train_ic_token(args) == "off" else "\n" + train_ic_header(args, ec)))


def _rg_config(args, ec: EpisodeConfig, seed: int) -> RewardGatedConfig:
	"""Reward-gated inner-train config — exposed knobs let the smoke test shrink
	the per-genome training cost (default: full 8 rounds × 24 episodes_per_round).
	None for any flag → upstream default."""
	rg = RewardGatedConfig(seed=seed, episode_config=ec)
	rg.teacher = getattr(args, "teacher", "pid")   # DAGGER expert: pid|lqr|mpc
	# Hybrid teachers (task #11): per-round curriculum + per-episode blend.
	rg.teacher_schedule = _parse_teacher_list(
		getattr(args, "teacher_schedule", ""), "--teacher-schedule")
	rg.teacher_blend = _parse_teacher_list(
		getattr(args, "teacher_blend", ""), "--teacher-blend")
	# D0: teacher hover anchoring under translation (default legacy = bit-identical).
	rg.teacher_hover_mode = getattr(args, "teacher_hover", "derived")
	# Trainer tilt curriculum (27/09/2026): set BEFORE the gate λ, which reads it.
	rg.easy_tilt_deg, rg.full_tilt_deg = _rg_tilts(args)
	# Training-only horizontal starts (idea #4; validated in main by validate_train_ics).
	rg.train_xy_offset, rg.train_init_vxy = train_ic_overrides(args)
	# CTRL-17 G4: the λ the Rust gate + checkpoint rank on — the explicit reward λ,
	# else derived from the rank weights at the trainer's own tilt (gate_lambdas.py).
	rg.gate_lambda_alt, rg.gate_lambda_pos, _src = resolve_gate_lambdas(
		args, ec, math.radians(rg.full_tilt_deg))
	# Pure BC (19/07/2026): teacher drives the training rollouts (see reward_gated).
	rg.expert_drives = bool(getattr(args, "expert_drives", False))
	# CTRL-46 (ABI 46): the DAgger write rule and the label attitude (resolved and
	# validated at arg-parse by resolve_ctrl46_args).
	rg.write_vote = getattr(args, "write_rule", "last") == "vote"
	rg.vote_share = getattr(args, "_vote_share", None)
	rg.dagger_label_estimate = getattr(args, "dagger_label_attitude", "true") == "estimate"
	if args.rg_rounds is not None:
		rg.num_rounds = args.rg_rounds
	if args.rg_episodes_per_round is not None:
		rg.episodes_per_round = args.rg_episodes_per_round
	if args.rg_eval_episodes is not None:
		rg.eval_episodes = args.rg_eval_episodes
	rg.steps_per_episode = args.steps   # match the outer eval steps for consistency
	rg.progress = False                  # quiet the per-round inner logging
	# 04/08/2026: the beam-search top-k is the one knob that targets the COST DRIVER
	# at sn>0. sn=0 skips the per-motor solve entirely (controller.rs:2323
	# solve_motors=0), which is ~100% of the measured 150x gap, so nothing else moves
	# a stateful cell's runtime much. Exposed to make that measurable; default None
	# leaves RewardGatedConfig's 4 untouched, so every prior cohort reproduces.
	if getattr(args, "topk_per_neuron", None) is not None:
		rg.topk_per_neuron = args.topk_per_neuron
	# L4 magnitude-priority writes (Rust trainer, sn=0 path; defaults = legacy).
	rg.write_priority_err = bool(getattr(args, "write_priority_err", False))
	rg.write_err_floor_deg = float(getattr(args, "write_err_floor", 0.0) or 0.0)
	_apply_rg_gate(args, rg)
	return rg


def _apply_rg_gate(args, rg: RewardGatedConfig) -> None:
	"""--rg-gate (06/11/2026, cascade imitation diagnosis): which DAgger episodes the
	trainer writes. 'improvement' (default) = the legacy ratchet (reward >= running
	mean of every past episode); 'quantile' = reward >= the running --rg-gate-quantile;
	'off' = every episode (quantile 0 = the running minimum). Under DAgger every label
	is the teacher's, so the gate only decides WHICH STATES are learned — and it drops
	the student's worst episodes, the very states the relabel exists for."""
	gate = getattr(args, "rg_gate", "improvement")
	if gate == "off":
		rg.gate_mode, rg.gate_quantile = "quantile", 0.0
	elif gate == "quantile":
		q = float(getattr(args, "rg_gate_quantile", 0.5))
		if not 0.0 <= q <= 1.0:
			raise SystemExit(f"--rg-gate-quantile must be in [0, 1] (got {q})")
		rg.gate_mode, rg.gate_quantile = "quantile", q


def _run_arch_phase(args, ec: EpisodeConfig, spec: ControllerSpec,
                    dimension: OptimizationDimension, gens: int, patience: int,
                    seed: int, initial_population=None,
                    tracker=None, experiment_id=None, fixed_axes=None,
                    refine_latch=None):
	"""Generic Stage 1-3 driver: build an ArchGAStrategy on the given dimension
	and run optimize(). Returns (result, evaluator, wall_time).

	Seeding is always a FULL population (`initial_population`): the grid's top-K
	seed pool for Stage 1, or the previous stage's carried final population for
	Stages 2-3 — with the winner already at index 0 so it lands in gen-0 elites.
	Single-genome warm-starting was removed (a normal run never begins from one
	genome; the prior winner is inside the carried population by construction)."""
	thresholds = fit_thresholds_from_pid_rollouts(spec, calibration=calibration_from_args(args), seed=seed,
		geometry=getattr(ec, "geometry", None), alloc=getattr(ec, "alloc_residual", None),
		episode_config=_calib_ec(args, ec))
	ev = ControllerEvaluator(spec, num_eval_episodes=args.eval_episodes,
	                         seed=seed, episode_config=ec, thresholds=thresholds,
	                         rg_config=_rg_config(args, ec, seed),
	                         max_train_workers=args.train_workers,
	                         num_eval_folds=args.num_eval_folds,
	                         score_crn=args.score_crn,
	                         train_spread=True)  # CTRL-87: a SEARCH evaluator
	# H4 axis curriculum. The 7-phase driver (_run_axis_curriculum) passes a FIXED
	# per-sub-phase mask via fixed_axes → this evaluator trains+scores on exactly
	# those axes for the whole sub-phase. (Legacy single-stage per-gen ramp is kept
	# behind the elif but is no longer used by the 7-phase path.) The held-out
	# evaluator in _maybe_holdout sets neither → always full 3-axis.
	if fixed_axes is not None:
		ev.fixed_axes = fixed_axes
	elif getattr(args, "axis_curriculum", False) and dimension == OptimizationDimension.NEURONS:
		ev.axis_curriculum_gens = gens
	arch_cfg = default_controller_arch_config(spec)
	# Widen the search box to admit the grid winner + room to mutate. The default
	# max_state_neurons is 4·spec.state_neurons; honor the user's grid maximum so
	# the GA can climb past the seed if it likes.
	arch_cfg.max_state_neurons = max(arch_cfg.max_state_neurons,
	                                 4 * max(args.grid_state_neurons))
	# Hard ceiling override (E5.2 curriculum): cap state-neuron growth so a
	# warm-started big seed can't balloon (the default 4·spec would let sn=38
	# grow to 152 → address bits explode → per-genome GPU eval blows up and the
	# NEURONS population goes 0/N-viable under harsh weather). The GA may still
	# shrink/explore below the cap.
	# `is not None` (not truthiness): --max-state-neurons 0 is the single-layer
	# recipe (19/07/2026 promotion) and must clamp the box to sn=0, not be ignored.
	if getattr(args, "max_state_neurons", None) is not None:
		arch_cfg.max_state_neurons = min(arch_cfg.max_state_neurons, int(args.max_state_neurons))
		arch_cfg.min_state_neurons = min(arch_cfg.min_state_neurons, arch_cfg.max_state_neurons)
	# Same ceiling on OUTPUT neurons (= num_motors·levels): output cells are the
	# other half of the per-genome memory that balloons NEURONS into OOM (24/07 the
	# uncapped default 4·levels·q let a NEURONS population thrash the box to 0 free
	# RAM → jetsam). Bounds output-cell growth; the GA may still shrink below it.
	apply_output_neuron_ceiling(args, arch_cfg)
	# Hard floor on state_neurons from the grid (added 30/05/2026 for Plan A v2).
	# Without this, GA mutations can take sn below the grid minimum, undoing the
	# anchor we set when --grid-state-neurons specifies a tight range.
	arch_cfg.min_state_neurons = max(arch_cfg.min_state_neurons,
	                                 min(args.grid_state_neurons))
	# Phase-5c damping: route the CLI gain into the mutation config so saturation
	# pressure grows state measuredly instead of force-growing every offspring.
	arch_cfg.saturation_grow_gain = getattr(args, "saturation_grow_gain", 0.02)
	# Per-genome cell budget (23/07/2026): suppress structural grows once a
	# genome's carried cells reach this — stops the wandering-controller cell
	# balloon (QUAD-dfa OOM loop) at the source.
	arch_cfg.max_cells = getattr(args, "max_cells", 1_000_000_000)
	arch_cfg.strict_cell_budget = bool(getattr(args, "max_cells_strict", False))
	if getattr(args, "strategy", "ga") == "ts":
		# Tabu Search stage (19/07/2026): local search with a tabu list over the
		# same phase-isolated mutation. Cooperative cancel works (the template
		# polls _shutdown_check); the GA-mixin crash-save checkpoint is GA-only.
		# --lamarckian is a GA-strategy kwarg — ignored under TS (loud note).
		if getattr(args, "lamarckian", False):
			print("  [strategy=ts] note: --lamarckian is GA-only; ignored for TS stages")
		tscfg = _build_ts_config(args, gens, patience)
		strat = ControllerArchTSStrategy(spec, dimension, arch_config=arch_cfg,
		                                 ts_config=tscfg, seed=seed, batch_evaluator=ev)
	else:
		# --conn-mutation-rate lands HERE only: this is the connectivity GA, where
		# the rate is the per-TAP resample probability. MEMORY stays canonical.
		gacfg = _build_ga_config(args, gens, patience,
		                         mutation_rate=getattr(args, "conn_mutation_rate", None))
		strat = ControllerArchGAStrategy(spec, dimension, arch_config=arch_cfg,
		                                 ga_config=gacfg, seed=seed, batch_evaluator=ev,
		                                 lamarckian=getattr(args, "lamarckian", False))
	# Dashboard wiring (no-op for the standalone CLI): attach the tracker so the
	# GenericGAStrategy loop auto-fires record_iteration / record_genome_evaluations_batch
	# per generation — including mean_attitude_error_deg — under this stage's experiment.
	if tracker is not None and experiment_id is not None:
		strat.set_tracker(tracker, experiment_id)
	# Wire the shared cooperative-cancel + adaptive crash-save core BEFORE
	# optimize() so any SIGTERM during this stage trips the cooperative path.
	# Stage identity derives from the dimension (NEURONS→1, BITS→2, CONNECTIONS→3).
	_wire_cancel(strat, args, _STAGE_BY_DIM[dimension], dimension.name.lower())
	_wire_refine(strat, refine_latch, ev)
	t = time.time()
	# Lamarckian: route batch eval through write-back (carry cells across gens).
	# Residual mode (Phase 2): NO DAGGER training — score_genomes only (EMPTY
	# memory = neutral residual; the GA evolves connectivity under the composed
	# fitness). --lamarckian is gated off in main() for this mode.
	if getattr(ec, "geometry", None) is not None:
		_batch_fn = ev.score_genomes
		_eval_fn = lambda g: -ev.score_genomes([g])[0].reward
	else:
		_batch_fn = strat._lamarckian_evaluate_batch if getattr(args, "lamarckian", False) else ev.evaluate_batch
		_eval_fn = lambda g: -ev.evaluate_batch([g])[0].reward
	optimize_kwargs = {
		"evaluate_fn": _eval_fn,
		"batch_evaluate_fn": _batch_fn,
	}
	# Seed from the full carried/grid population (winner already at index 0 so it
	# lands in gen-0 elites). Single-genome seeding is gone — the only seed input
	# is a full population (grid top-K for Stage 1, carried pool for Stages 2-3).
	if initial_population is not None:
		optimize_kwargs["initial_population"] = list(initial_population)
	res = strat.optimize(**optimize_kwargs)
	strat._checkpoint_mgr.join()  # flush the last in-stage async crash-save write
	_stop_if_interrupted(res, strat)
	return res, ev, time.time() - t


def _axis_curriculum_schedule(total_gens: int):
	"""The 7-phase combinatorial axis curriculum: master each axis ALONE, then
	each PAIR, then all three. Budget split EQUALLY across the 7 phases (any
	remainder goes to the all-3 finale). Per-phase early-stop (patience ×
	check_interval) lets a converged easy phase bail before its cap. Returns
	[(label, (roll,pitch,yaw) mask, gens), ...]."""
	masks = [
		("roll",            (True,  False, False)),
		("pitch",           (False, True,  False)),
		("yaw",             (False, False, True)),
		("roll+pitch",      (True,  True,  False)),
		("roll+yaw",        (True,  False, True)),
		("pitch+yaw",       (False, True,  True)),
		("roll+pitch+yaw",  (True,  True,  True)),
	]
	per = max(1, total_gens // 7)
	gens = [per] * 6 + [max(1, total_gens - 6 * per)]
	return [(masks[i][0], masks[i][1], gens[i]) for i in range(7)]


def _run_axis_curriculum(args, ec: EpisodeConfig, spec: ControllerSpec,
                         seed: int, initial_population=None,
                         tracker=None, experiment_id=None):
	"""NEURONS stage as a 7-phase combinatorial axis curriculum. Each sub-phase
	runs the NEURONS GA on a FIXED axis mask, warm-started from the previous
	sub-phase's FULL final population (winner prepended → guaranteed in the elite
	slate). Patience resets per sub-phase, so a converged easy phase advances
	instead of early-stopping the whole curriculum. Returns the FINAL (all-3)
	sub-phase's (result, evaluator, total_wall) — so downstream stages + the
	held-out test seed from the genome scored on the real 3-axis problem."""
	schedule = _axis_curriculum_schedule(args.neurons_gens)
	carried_pop = initial_population
	last_res, last_ev, total_dt = None, None, 0.0
	for i, (label, mask, gens) in enumerate(schedule):
		bar = "-" * 72
		print(f"\n{bar}\n  STAGE 1: NEURONS [{i + 1}/7] axes={label} "
		      f"({gens} gens, patience {args.neurons_patience})\n{bar}", flush=True)
		res, ev, dt = _run_arch_phase(
			args, ec, spec, OptimizationDimension.NEURONS, gens, args.neurons_patience,
			seed, initial_population=carried_pop,
			tracker=tracker, experiment_id=experiment_id, fixed_axes=mask)
		total_dt += dt
		last_res, last_ev = res, ev
		if getattr(res, "final_population", None):
			carried_pop = res.final_population  # carry the WHOLE pool (diversity)
	return last_res, last_ev, total_dt


def _difficulty_curriculum_schedule(total_gens: int, n_phases: int = 5, d_start: float = 0.2):
	"""Difficulty curriculum (the WNN-correct 'easier first'): ramp the initial-
	condition MAGNITUDE (tilt, body-rate, yaw, yaw-rate) from d_start×full → full
	over n_phases, ALL 3 axes throughout. Unlike the axis curriculum, the easy
	phases' addresses are a SUBSET of the full region (hover is the centre of the
	perturbed distribution) → cells transfer; and low magnitude = fewer distinct
	addresses visited more often = denser, more confident cell fills. Budget split
	equally; remainder to the full-difficulty finale. Returns [(label, d, gens)...]."""
	n_phases = max(1, n_phases)
	if n_phases > 1:
		ds = [d_start + (1.0 - d_start) * (i / (n_phases - 1)) for i in range(n_phases)]
	else:
		ds = [1.0]
	per = max(1, total_gens // n_phases)
	gens = [per] * (n_phases - 1) + [max(1, total_gens - (n_phases - 1) * per)]
	return [(f"d={ds[i]:.2f}", ds[i], gens[i]) for i in range(n_phases)]


def _scaled_ec(ec: EpisodeConfig, d: float) -> EpisodeConfig:
	"""EpisodeConfig with the initial-condition bounds scaled by difficulty `d`
	(dt / steps unchanged)."""
	import dataclasses
	return dataclasses.replace(
		ec,
		max_initial_tilt_rad=ec.max_initial_tilt_rad * d,
		max_initial_yaw_rad=ec.max_initial_yaw_rad * d,
		max_initial_body_rate=ec.max_initial_body_rate * d,
		max_initial_yaw_rate=ec.max_initial_yaw_rate * d,
	)


def _run_difficulty_curriculum(args, ec: EpisodeConfig, spec: ControllerSpec,
                               seed: int, initial_population=None,
                               tracker=None, experiment_id=None):
	"""NEURONS stage as a DIFFICULTY curriculum — full 3-axis throughout, IC
	magnitude ramps d_start×full → full. Each phase warm-starts from the previous
	phase's full population (winner pinned). The caller reports the held-out on the
	FULL ec (the real task), so this never leaks an easy-phase score."""
	import math as _math
	n_phases = getattr(args, "difficulty_phases", 5)
	d_start = getattr(args, "difficulty_start", 0.2)
	schedule = _difficulty_curriculum_schedule(args.neurons_gens, n_phases, d_start)
	carried_pop = initial_population
	last_res, last_ev, total_dt = None, None, 0.0
	for i, (label, d, gens) in enumerate(schedule):
		ec_d = _scaled_ec(ec, d)
		bar = "-" * 72
		print(f"\n{bar}\n  STAGE 1: NEURONS [{i + 1}/{len(schedule)}] difficulty={label} "
		      f"(tilt≤{_math.degrees(ec_d.max_initial_tilt_rad):.1f}° rate≤{ec_d.max_initial_body_rate:.2f}, "
		      f"{gens} gens, patience {args.neurons_patience})\n{bar}", flush=True)
		res, ev, dt = _run_arch_phase(
			args, ec_d, spec, OptimizationDimension.NEURONS, gens, args.neurons_patience,
			seed, initial_population=carried_pop,
			tracker=tracker, experiment_id=experiment_id)
		total_dt += dt
		last_res, last_ev = res, ev
		if getattr(res, "final_population", None):
			carried_pop = res.final_population
	return last_res, last_ev, total_dt


def _phase_stable(ev, best_genome) -> float:
	"""Mastery signal: the phase winner's stable fraction at the phase's difficulty
	(re-scored on the phase evaluator — same as _print_stage_result)."""
	if best_genome is None:
		return 0.0
	_residual = getattr(getattr(ev, "episode_config", None), "geometry", None) is not None
	m = (ev.score_genomes([best_genome])[0]
	     if _residual or getattr(best_genome, "cells", None) is not None
	     else ev.evaluate_batch([best_genome])[0])
	return float(m.acc)


def _test_thresholds(args, ec, spec, test_seed: int, train_seed: int, use_score: bool):
	"""Thresholds for a REPORT-ONLY scoring pass.

	Thresholds are NOT an output knob — they are the per-feature thermometer
	cut-points for the INPUT sensors, and connections + thresholds together decide
	WHICH ADDRESS each neuron reads (evaluator.py:10-16). They are part of the
	address function.

	A genome carrying trained cells had those cells WRITTEN at addresses computed
	under the TRAIN-seed thresholds (fit at :546 / :887 with seed=<train seed>).
	Refitting on the test seed re-quantizes the inputs, so the same physical state
	maps to a different address and the trained memory is read where nothing was
	written — rebuilding a hash function after inserting the keys. Measured on frozen
	winners replayed over 5 test seeds (01/08/2026, docs/threshold_misalignment_finding.md):
	    1layer_9feat_BINARY_s31337003  48.0+-13.8  ->  86.8+-1.7
	    dfa_9feat_BINARY_s31337003     67.0+- 6.2  ->  87.6+-1.9
	Variance collapsing WHILE the mean rises is a mismatch being removed, not leakage
	— and the train-seed fit has zero contact with the test draw, so it is strictly
	the more conservative variant.

	Only the SCORE-ONLY path is affected. `evaluate_batch` trains fresh at eval time
	under whatever thresholds it is handed, so refitting per test seed is correct
	there and is left alone.

	UNCONDITIONAL since 03/08/2026 (Luiz). This was a --holdout-fixed-thresholds flag,
	default-OFF on 01/08 and default-ON earlier today. Both were wrong for the same
	reason: a flag implies a choice, and there is no run that wants to read a trained
	memory at addresses it was never written to. The old default cost 26 dfa1l cells
	reporting 0-27% stable for architectures that measure 98-100% once aligned.

	There is no escape hatch, deliberately. Reproducing a pre-fix published number is
	a git operation — check out the commit that produced it — not a flag that lets
	today's code emit yesterday's bug. And the both-ways COMPARISON that documents the
	gap lives in scripts/rescore_winners.py, which fits both threshold sets itself and
	never needed this flag.

	Still scoped to the score-only path: evaluate_batch trains fresh under whatever
	thresholds it is handed, so refitting per test seed is correct there.

	use_score=False is ONLY correct when the SAME evaluator both trains and scores
	(evaluate_batch). `_holdout_report`'s arch-only branch trains with one evaluator
	on the train seed and scores with another — it must pass use_score=True, and did
	not from 15/07 to 14/09/2026 (see the note at its call site).
	"""
	seed = train_seed if use_score else test_seed
	return fit_thresholds_from_pid_rollouts(
		spec, calibration=calibration_from_args(args), seed=seed,
		geometry=getattr(ec, "geometry", None), alloc=getattr(ec, "alloc_residual", None),
		episode_config=_calib_ec(args, ec))


def _shell_holdout_compact(args, ec_eval: EpisodeConfig, spec: ControllerSpec,
                           best_genome, seed_list, train_seed: int):
	"""REPORT-ONLY held-out for one adaptive shell. Re-score the during-search WINNER
	(winner only — no pop sample, to keep the per-shell cost low) on each fresh, UNSEEN
	test-seed at the `ec_eval` difficulty, aggregate mean±std. NEVER gates advance/
	regress: gating on it would make it not held-out (it would leak into selection).
	Returns (mean_stable_pct, sd_pp, mean_err_deg, sd_err_deg) or None."""
	import statistics
	if best_genome is None or not seed_list:
		return None
	rep_eps = getattr(args, "test_episodes", None) or args.eval_episodes
	use_score = (getattr(best_genome, "cells", None) is not None
	             or getattr(ec_eval, "geometry", None) is not None)  # residual: score-only
	stbs, errs = [], []
	for rs in seed_list:
		if rs == train_seed:
			continue  # shares the train seed → not held-out
		thresholds = _test_thresholds(args, ec_eval, spec, rs, train_seed, use_score)
		ev = ControllerEvaluator(spec, num_eval_episodes=rep_eps, seed=rs,
		                         episode_config=ec_eval, thresholds=thresholds,
		                         rg_config=_rg_config(args, ec_eval, rs),
		                         max_train_workers=args.train_workers)
		ev.score_mid_window = mid_armed_from_args(args)  # ABI 60: the mid column on the report row
		m = (ev.score_genomes([best_genome]) if use_score else ev.evaluate_batch([best_genome]))[0]
		stbs.append(m.acc * 100.0); errs.append(m.mean_attitude_error_deg)
	if not stbs:
		return None
	sd = lambda xs: statistics.pstdev(xs) if len(xs) > 1 else 0.0
	return statistics.mean(stbs), sd(stbs), statistics.mean(errs), sd(errs)


def _run_adaptive_difficulty_curriculum(args, ec: EpisodeConfig, spec: ControllerSpec,
                                        seed: int, initial_population=None,
                                        tracker=None, experiment_id=None):
	"""Mastery-gated difficulty curriculum with BACKTRACKING (user 21/06). Start at
	d_start; each step runs `dwell_gens` of NEURONS at the current difficulty and reads
	the winner's stable% there. Mastered (>= mastery_threshold) → advance d += step
	toward 1.0; not mastered → regress d -= step to consolidate the easier shell, then
	re-approach (re-attempts accumulate budget on the starving shell). Bounded
	[d_start, 1.0]; total gens capped at neurons_gens. Anti-oscillation: if a level
	fails `max_attempts` times it's the competence frontier → stop. Warm-starts every
	step. Held-out (caller) is always at FULL difficulty."""
	import math as _math
	step   = getattr(args, "difficulty_step", 0.1)
	d_start = getattr(args, "difficulty_start", 0.2)
	thresh = getattr(args, "mastery_threshold", 0.95)
	dwell  = max(1, getattr(args, "dwell_gens", 5))
	max_attempts = max(1, getattr(args, "max_attempts", 4))
	budget = args.neurons_gens
	d, spent = d_start, 0
	carried_pop = initial_population
	last_res, last_ev, total_dt = None, None, 0.0
	attempts: dict = {}
	while spent < budget:
		gens = min(dwell, budget - spent)
		ec_d = _scaled_ec(ec, d)
		bar = "-" * 72
		print(f"\n{bar}\n  STAGE 1: NEURONS [adaptive d={d:.2f}] "
		      f"(tilt≤{_math.degrees(ec_d.max_initial_tilt_rad):.1f}° rate≤{ec_d.max_initial_body_rate:.2f}, "
		      f"{gens} gens, spent {spent}/{budget})\n{bar}", flush=True)
		res, ev, dt = _run_arch_phase(
			args, ec_d, spec, OptimizationDimension.NEURONS, gens, args.neurons_patience,
			seed, initial_population=carried_pop,
			tracker=tracker, experiment_id=experiment_id)
		spent += gens; total_dt += dt; last_res, last_ev = res, ev
		if getattr(res, "final_population", None):
			carried_pop = res.final_population
		stable = _phase_stable(ev, getattr(res, "best_genome", None))
		k = round(d, 2); attempts[k] = attempts.get(k, 0) + 1
		mastered = stable >= thresh
		print(f"    -> d={d:.2f} stable={stable*100:.1f}% (threshold {thresh*100:.0f}%, "
		      f"mastered={mastered}, attempt {attempts[k]}/{max_attempts})", flush=True)
		_log_split_pressure(res, f"d={d:.2f}/a{attempts[k]}")
		# REPORT-ONLY held-out (never gates — gating would un-hold-out it; user 22/06).
		# TEST @d: the honest mirror of the in-search mastery number (gap = overfit).
		# TRANSFER @1.0: the same winner on the full task — a transfer-curve point.
		if getattr(args, "holdout_per_shell", False):
			rseeds = (getattr(args, "test_seeds", None)
			          or ([args.test_seed] if getattr(args, "test_seed", None) is not None else None))
			bg = getattr(res, "best_genome", None)
			if rseeds and bg is not None:
				ht = _shell_holdout_compact(args, ec_d, spec, bg, rseeds, seed)
				if ht is not None:
					print(f"    [held-out TEST @d={d:.2f}] (unseen, NOT gated): "
					      f"stable={ht[0]:.1f}±{ht[1]:.1f}%  err={ht[2]:.2f}±{ht[3]:.2f}°  "
					      f"| overfit gap (in-search−test)={stable*100-ht[0]:+.1f}pp", flush=True)
				hv = _shell_holdout_compact(args, ec, spec, bg, rseeds, seed)
				if hv is not None:
					print(f"    [held-out TRANSFER @d=1.00] (unseen): "
					      f"stable={hv[0]:.1f}±{hv[1]:.1f}%  err={hv[2]:.2f}±{hv[3]:.2f}°", flush=True)
		if mastered:
			if d >= 1.0 - 1e-9:
				print("  [adaptive] mastered FULL difficulty (d=1.0) — done.", flush=True)
				break
			d = min(1.0, round(d + step, 2))
		else:
			if attempts[k] >= max_attempts:
				print(f"  [adaptive] competence frontier at d={d:.2f} "
				      f"({max_attempts} attempts, still <{thresh*100:.0f}%) — stopping.", flush=True)
				break
			if d > d_start + 1e-9:
				d = max(d_start, round(d - step, 2))  # regress to consolidate, then re-approach
	return last_res, last_ev, total_dt


def _run_memory_phase(args, ec: EpisodeConfig, spec: ControllerSpec,
                      gens: int, patience: int, seed: int,
                      initial_population=None,
                      tracker=None, experiment_id=None, refine_latch=None):
	"""Stage 4: arch FROZEN at `spec`; evolve QSR cell VALUES over a recorded
	universe. The strategy auto-records the universe on its own seed arch via
	_ensure_universe (called inside _make_cell_genome).

	initial_population (added 30/05/2026 for Plan B memory-only refinement):
	list of seed genomes injected at the start of the GA. Use with a saved
	Plan A run's final_population to refine the entire evolved pool under a
	new fitness weight schema — strictly stronger than seeding with just the
	single winner because 200 evolved genomes carry more diversity than 1
	winner + 199 random ones."""
	thresholds = fit_thresholds_from_pid_rollouts(spec, calibration=calibration_from_args(args), seed=seed,
		geometry=getattr(ec, "geometry", None), alloc=getattr(ec, "alloc_residual", None),
		episode_config=_calib_ec(args, ec))
	mem_eps = getattr(args, "memory_eval_episodes", None) or args.eval_episodes
	ev = ControllerEvaluator(spec, num_eval_episodes=mem_eps,
	                         seed=seed, episode_config=ec, thresholds=thresholds,
	                         rg_config=_rg_config(args, ec, seed),
	                         max_train_workers=args.train_workers,
	                         num_eval_folds=args.num_eval_folds,
	                         score_crn=args.score_crn,
	                         train_spread=True)  # CTRL-87: a SEARCH evaluator
	arch_cfg = default_controller_arch_config(spec)
	arch_cfg.max_state_neurons = max(arch_cfg.max_state_neurons,
	                                 4 * max(args.grid_state_neurons))
	# Hard ceiling override (E5.2 curriculum): cap state-neuron growth so a
	# warm-started big seed can't balloon (the default 4·spec would let sn=38
	# grow to 152 → address bits explode → per-genome GPU eval blows up and the
	# NEURONS population goes 0/N-viable under harsh weather). The GA may still
	# shrink/explore below the cap.
	# `is not None` (not truthiness): --max-state-neurons 0 is the single-layer
	# recipe (19/07/2026 promotion) and must clamp the box to sn=0, not be ignored.
	if getattr(args, "max_state_neurons", None) is not None:
		arch_cfg.max_state_neurons = min(arch_cfg.max_state_neurons, int(args.max_state_neurons))
		arch_cfg.min_state_neurons = min(arch_cfg.min_state_neurons, arch_cfg.max_state_neurons)
	# Same ceiling on OUTPUT neurons (the other OOM-driving cell layer — see _run_arch_phase).
	apply_output_neuron_ceiling(args, arch_cfg)
	arch_cfg.min_state_neurons = max(arch_cfg.min_state_neurons,
	                                 min(args.grid_state_neurons))
	# Phase-5c damping: route the CLI gain into the mutation config so saturation
	# pressure grows state measuredly instead of force-growing every offspring.
	arch_cfg.saturation_grow_gain = getattr(args, "saturation_grow_gain", 0.02)
	# Per-genome cell budget (23/07/2026): suppress structural grows once a
	# genome's carried cells reach this — stops the wandering-controller cell
	# balloon (QUAD-dfa OOM loop) at the source.
	arch_cfg.max_cells = getattr(args, "max_cells", 1_000_000_000)
	arch_cfg.strict_cell_budget = bool(getattr(args, "max_cells_strict", False))
	if getattr(args, "strategy", "ga") == "ts":
		# TS over cell VALUES (fixed arch): tabu = >50% overlap of changed cells.
		tscfg = _build_ts_config(args, gens, patience)
		strat = ControllerMemoryTSStrategy(
			spec, arch_config=arch_cfg, ts_config=tscfg,
			seed=seed, batch_evaluator=ev, thresholds=thresholds,
			record_episodes=args.universe_episodes, record_steps=args.steps,
		)
	else:
		gacfg = _build_ga_config(args, gens, patience)
		strat = ControllerMemoryGAStrategy(
			spec, arch_config=arch_cfg, ga_config=gacfg,
			seed=seed, batch_evaluator=ev, thresholds=thresholds,
			record_episodes=args.universe_episodes, record_steps=args.steps,
		)
	# Dashboard wiring (no-op for the standalone CLI): per-gen iteration recording
	# under the MEMORY stage's experiment (see _run_arch_phase note).
	if tracker is not None and experiment_id is not None:
		strat.set_tracker(tracker, experiment_id)
	# Shared cooperative-cancel + crash-save core (mirrors arch_phase). MEMORY is
	# always Stage 4.
	_wire_cancel(strat, args, 4, "memory")
	_wire_refine(strat, refine_latch, ev)
	t = time.time()
	# MEMORY paradigm: cells ARE the genome → score_genomes (no training).
	optimize_kwargs = dict(
		evaluate_fn=lambda g: -ev.score_genomes([g])[0].reward,
		batch_evaluate_fn=ev.score_genomes,
	)
	if initial_population is not None:
		optimize_kwargs["initial_population"] = list(initial_population)
	res = strat.optimize(**optimize_kwargs)
	strat._checkpoint_mgr.join()  # flush the last in-stage async crash-save write
	_stop_if_interrupted(res, strat)
	return res, ev, time.time() - t


def _save_winner(path: str, args, spec: ControllerSpec,
                 best_genome, final_population, metrics,
                 stage_num=None, stage_name=None, async_save: bool = False,
                 headline_key: str | None = None,
                 cells_materialized_idx: list | None = None) -> None:
	"""Persist the WINNER + the entire FINAL POPULATION + spec + provenance to
	PATH (schema-2 yaml.gz, cells packed; no pickle).

	Used by Plan A → Plan B chaining: Plan B (run_memory_refinement.py) loads
	the full population as `initial_population=` for the memory-only refinement
	GA — strictly stronger than seeding with just the winner because the evolved
	genomes carry the search's accumulated diversity.

	`stage_num`/`stage_name` are stamped INTO the payload so a stage checkpoint
	is self-identifying for --resume (no load-then-resave annotation needed).
	`async_save=True` writes on a background thread (between-stage dumps are
	resume-only, off the next stage's critical path); the thread is tracked in
	_PENDING_SAVES and joined at run end."""
	payload = {
		"spec":         spec,
		"best_genome":  best_genome,
		"population":   list(final_population) if final_population is not None else [],
		"metrics":      metrics,
		# Provenance: a checkpoint has to say which fitness produced it. Recording
		# only five of the eight weights meant a resumed or re-scored genome could
		# not be attributed to the arm that made it — and in a sweep whose ONLY
		# varying axis is a weight, that is the whole identity of the run.
		"fitness_weights": {
			"err_sq": args.fit_weight_err_sq,
			"stable": args.fit_weight_stable,
			"jerk":   args.fit_weight_jerk,
			"mono":   args.fit_weight_mono,
			"steady": args.fit_weight_steady,
			"effort": getattr(args, "fit_weight_effort", 0.0),
			"alt":    getattr(args, "fit_weight_alt", 0.0),
			"pos":    getattr(args, "fit_weight_pos", 0.0),
			# The aggregation is part of the fitness identity: identical weights
			# under different combines select DIFFERENT genomes (arm 9). A
			# checkpoint that recorded the weights but not the combine would be
			# the 18/08 "5 of 8 weights" omission again, one field over.
			"aggregation_search": _search_aggregation(args),
			"aggregation_select": _select_aggregation(args),
			"zrank_clamp": getattr(args, "zrank_clamp", 3.0),
			"zrank_mad_floor": getattr(args, "zrank_mad_floor", False),
			"zrank_pos_floor": zrank_pos_floor_from_args(args),
			"fit_pos_metric": fit_pos_metric_from_args(args),
		},
		"meta": {
			"saved_at_unix": time.time(),
			"saved_at_iso":  time.strftime("%Y-%m-%dT%H:%M:%S%z"),
			"levels":        args.levels,
			"tilt_deg":      args.tilt,
			"steps":         args.steps,
			"eval_episodes": args.eval_episodes,
			"argv":          getattr(args, "cli_argv", None),   # None = not launched from the CLI
		},
	}
	# CTRL-58: the staged-refinement config is part of the fitness identity; recorded
	# only when on, so every default payload is unchanged.
	_refine = refine_weights_record(args)
	if _refine is not None:
		payload["fitness_weights"]["refine"] = _refine
	# CTRL-117 (ABI 85): the G5 tracking reference is part of the fitness identity (err / steady /
	# stable read it); recorded only when not the default, so every "led" payload is unchanged.
	if getattr(args, "track_att_ref", "led") != "led":
		payload["fitness_weights"]["track_att_ref"] = args.track_att_ref
	# CTRL-121: the stage-select VAL periods picked this winner; recorded only when set.
	if getattr(args, "track_val_T", None):
		payload["meta"]["track_val_T"] = args.track_val_T
	# WNN-11: the winner's FSN telemetry in the marker; recorded only when FSN is on.
	_fsn = fsn_stats(spec, best_genome)
	if _fsn is not None:
		payload.setdefault("meta", {})["fsn"] = _fsn
	# ABI 59: the latch record (fired / stage / generation / reason / streak) in the marker.
	_latch = getattr(args, "_refine_latch", None)
	if _latch is not None:
		payload.setdefault("meta", {})["refine_latch"] = _latch.state()
	if stage_num is not None:
		# The completion marker the resume picker and --resume-mode next require
		# (wnn.control.stage_completion). Only stage FINALS reach here with a
		# stage_num; emergency dumps go through the mixin (emergency_dump: true).
		payload["meta"]["stage_complete"] = True
		payload["stage_num"] = stage_num
	if stage_name is not None:
		payload["stage_name"] = stage_name
	if headline_key is not None:
		# Which published row this file IS (e.g. "NEURONS#2"): best_genome = pop[0] = it.
		payload["meta"]["headline"] = headline_key
	if cells_materialized_idx:
		# CTRL-56: these entries were arch-only in the live run and were trained for the
		# checkpoint only — a resume strips them again (ckpt_cells.strip_materialized_cells).
		payload["meta"]["cells_materialized_idx"] = [int(i) for i in cells_materialized_idx]
	pop_n = len(payload["population"])
	if async_save:
		p, t = _ctl_save_async(path, payload)
		_PENDING_SAVES.append(t)
		print(f"\n[save-winner] writing {p} async  (spec sn={spec.state_neurons} "
		      f"sb={spec.state_bits_per_neuron} ob={spec.output_bits_per_neuron}, "
		      f"population={pop_n} genomes)")
	else:
		p = _ctl_save(Path(path), payload)
		print(f"\n[save-winner] wrote {p}  (spec sn={spec.state_neurons} "
		      f"sb={spec.state_bits_per_neuron} ob={spec.output_bits_per_neuron}, "
		      f"population={pop_n} genomes)")


# -----------------------------------------------------------------------------
# Baselines (PID + reference numbers from prior runs)
# -----------------------------------------------------------------------------

def _pid_baseline(ec: EpisodeConfig, episodes: int, seed: int, folds: int = 5,
                  ctbr_hold: "int | None" = None) -> list:
	"""Reference-baseline rows on the held-out episode set, RIVAL FIRST.

	Row 0 is the comparator the WNN is judged against. Any further rows are
	INFORMATIONAL context printed beside it — never the number a claim rests on.

	Quad: PID twice — estimator-fed (the rival) then oracle-fed (informational),
	per the 13/08/2026 rule. The WNN flies on a raw noisy IMU, so a PID handed
	the true quaternion is an upper bound rather than a rival; the gap between
	the two rows is what state estimation costs the classical controller on this
	plant. Both rows fly the SAME episodes on the SAME aircraft.

	Residual mode (ec.geometry): the allocator-LQR baseline itself — an all-EMPTY
	controller composed on it scores EXACTLY the baseline (residual ≡ 0), via the
	production CPU scorer. label='alloc-LQR' so the summary row is honest. It has
	no estimator twin: that comparator is the ALLOCATOR, not an attitude teacher
	reading a quaternion, so the feed distinction does not apply to it."""
	geo = getattr(ec, "geometry", None)
	if geo is not None:
		from wnn.control._accel import WnnController, score_controllers_cpu
		from wnn.control.training import sample_ics_flat
		ar = getattr(ec, "alloc_residual", None)
		n = len(geo.rows)
		# ANY arch works: residual ≡ 0 for an EMPTY memory ⇒ score IS the baseline.
		c = WnnController(n, 4, 2, 1, 2, 2, 2, [0.0] * 18, [0] * 4, [0] * (n * 4 * 2))
		q0, w0 = sample_ics_flat(seed, episodes, ec)
		nominal = (ar.nominal_rows if ar is not None and ar.nominal_rows is not None
		           else geo.rows)
		row = score_controllers_cpu(
			[c], q0, w0, episodes, ec.steps_per_episode,
			geometry=[[float(x) for x in r] for r in geo.rows],
			rotor_asym=(None if geo.rotor_asym is None else [float(x) for x in geo.rotor_asym]),
			alloc_rows=[[float(x) for x in r] for r in nominal],
			alloc_q_att=float(ar.q_att) if ar else 12.0,
			alloc_q_rate=float(ar.q_rate) if ar else 1.0,
			alloc_r_ctrl=float(ar.r_ctrl) if ar else 1.0,
			alloc_tau_max=float(ar.tau_max) if ar else 0.144,
			alloc_f_hover=(None if ar is None or ar.f_hover is None else float(ar.f_hover)),
			alloc_lambda=float(ar.pinv_lambda) if ar else 1e-6,
			# PURE allocator baseline: force the residual to 0 (scale=0).
			# CORRECTION 12/07: an EMPTY memory decodes 0.75 (QUAD EMPTY=
			# WEAK_TRUE), NOT 0.5 — composing it adds a +clamp collective
			# offset (≈attitude-neutral on symmetric craft, but +~70% effort).
			# The paper's comparison target is the CLASSICAL allocator, so the
			# baseline row must be the scale=0 rollout.
			residual_scale=0.0,
			residual_clamp=float(ar.clamp) if ar else 0.15,
			# AXIS F: the allocator baseline flies the run's lagged plant too.
			**ec.motor_lag_kwargs(),
			**ec.imu_kwargs(),  # ABI 32 (translation-only; empty on this quad path)
		)[0]
		return [{"stable_rate": row[2], "mean_attitude_error_deg": math.degrees(row[1]),
		         "mean_reward": row[0], "label": "alloc-LQR",
		         "mean_effort": (row[12] if len(row) > 12 else None)}]
	# NOT eval_closed_loop_reset: it draws ICs from the RAW seed and redraws motor
	# asymmetry per episode, so it flies episodes no WNN cell ever saw. That printed
	# "vs PID 85.0%" under every cell of this study against a true 90.4±7.5 — the
	# comparison was never on the same aircraft. See classical_baseline's docstring.
	from wnn.control.classical_baseline import HoldoutDraw, TeacherFeed, pid_metrics
	draw = HoldoutDraw(seed=seed, episodes=episodes,
	                   steps=ec.steps_per_episode, eval_folds=folds)
	# RIVAL first. Two rollouts of the same episodes ⇒ ~2x a cost measured in
	# seconds, against a stage measured in hours.
	rows = [pid_metrics(ec, draw, TeacherFeed(use_estimator=True)),
	        pid_metrics(ec, draw, TeacherFeed(use_estimator=False))]
	if ctbr_hold:
		# ABI 38 cascade rivals (informational rows after the PID[est] RIVAL, which IS
		# C2 — the firmware attitude stage over the rate PID at its own 500 Hz): C2 at
		# the student's outer rate and C4, the mpcof label over the same rate PID.
		from wnn.control.classical_baseline import cascade_rival_metrics
		est = TeacherFeed(use_estimator=True)
		for tid, tag in ((0, "C2 at the outer rate"), (4, "C4 — the mpcof teacher's own law")):
			r = cascade_rival_metrics(ec, draw, est, tid, int(ctbr_hold))
			r["role"] = f"cascade rival {tag}, est-fed"
			rows.append(r)
	return rows


def _baseline_row_str(row: dict, is_rival: bool) -> str:
	"""One classical-comparator line. `is_rival` decides the role tag, which is
	the part a future reader needs most: an oracle-fed row is context, and
	saying so in the row itself is the only thing that survives being pasted
	into a table months later."""
	# ABI 38: the cascade rivals carry their own role (est-fed, not an upper bound).
	role = "RIVAL — the comparison" if is_rival else row.get("role", "informational, upper bound")
	sty, eff = row.get("mean_steady_error_deg"), row.get("mean_effort")
	# 14/08/2026 KEY FIX. alt= used to read mean_position_error_m, which chunk D
	# repointed at the Euclidean 3-D error (NaN on the pre-chunk-D wheel) — runs
	# 7-8 printed "alt=nanm" and lost the rival altitude column 35b1328d added.
	# Altitude has its own key now; pos= is the 3-D error, printed only when it
	# was actually flown (NaN/None = not flown, never a fake perfect hold).
	alt_m, pos_m = row.get("mean_altitude_error_m"), row.get("mean_position_error_m")
	_ok = lambda v: v is not None and not math.isnan(v)
	head = f"  vs {row.get('label', 'PID')}  ({role}):"
	return (f"{head:<52}stable={row['stable_rate']*100:.1f}%  "
	        f"err={row['mean_attitude_error_deg']:.2f}°"
	        + (f"  steady={sty:.2f}°" if sty is not None else "")
	        + (f"  alt={alt_m:.3f}m" if _ok(alt_m) else "")
	        + (f"  pos={pos_m:.3f}m" if _ok(pos_m) else "")
	        + (f"  dx={row['mean_dx_m']:.3f}m" if _ok(row.get("mean_dx_m")) else "")
	        + (f"  dy={row['mean_dy_m']:.3f}m" if _ok(row.get("mean_dy_m")) else "")
	        + (f"  pos_hold={row['mean_position_hold_m']:.3f}m" if _ok(row.get("mean_position_hold_m")) else "")
	        + (f"  dz_hold={row['mean_dz_hold_m']:.3f}m" if _ok(row.get("mean_dz_hold_m")) else "")
	        + (f"  effort={eff:.3f}" if eff is not None else ""))


def _print_baseline_rows(rows: list) -> None:
	"""The classical comparator block, RIVAL FIRST (see _pid_baseline)."""
	for i, row in enumerate(rows):
		print(_baseline_row_str(row, is_rival=(i == 0)))
	print("     [pool-seeded, fold 0 — same episodes as the WNN row above]")


# The held-out metric row, in report order: (Metrics attribute, label, unit, decimals).
#
# ONE declaration, read by all three surfaces — the per-seed RESULT line, the
# MULTI-SEED aggregate line, and the namespace the aggregate returns. Adding a
# metric to Metrics means adding ONE entry here.
#
# Why it is a list and not three hand-written format strings: this is the FOURTH
# time a metric that was measured, and carried on Metrics, never reached the
# held-out report because each site kept its own list — steady (fixed 05/08),
# pos and alt (14-15/08, where the sweep's pre-registered "rank by held-out
# altitude error" had nothing to rank), and now jerk, which is 20% of C10's
# fitness and the term that won C10 its own sweep. An allowlist that must be
# re-remembered per metric will keep losing the newest one, which is always the
# one an experiment was just designed around.
_HELDOUT_ROW = (
	("mean_steady_error_deg",  "steady",    "°", 2),
	# ABI 60 (CTRL-58 A2 amendment): the mid-window err. None unless --refine-w-mid > 0 armed
	# it ⇒ omitted, so every other run's lines are unchanged.
	("mean_mid_error_deg",     "mid",       "°", 2),
	("motor_jerk_mean",        "jerk",      "",  4),
	("mono_violations_total",  "mono_viol", "",  0),
	("mean_altitude_error_m",  "alt",       "m", 3),
	("mean_position_error_m",  "pos",       "m", 3),
	# ABI 32 (Luiz 31/10): the horizontal components of pos (alt above is |dz|).
	# None unless the run translates ⇒ omitted, so attitude-only lines are unchanged.
	("mean_dx_m",              "dx",        "m", 3),
	("mean_dy_m",              "dy",        "m", 3),
	# ABI 51 (block 10): the hold-window position and |dz| — transient split off.
	("mean_position_hold_m",   "pos_hold",  "m", 3),
	("mean_dz_hold_m",         "dz_hold",   "m", 3),
	("mean_effort",            "effort",    "",  3),
)


def _heldout_row_str(m) -> str:
	"""Per-seed tail: every metric of the row this scorer actually produced.

	Absent (None) metrics are OMITTED, never printed as 0 — a zero altitude reads
	as a genome holding height perfectly, which is the opposite of not measured."""
	parts = []
	for attr, label, unit, dp in _HELDOUT_ROW:
		value = getattr(m, attr, None)
		if value is not None and not math.isnan(value):
			parts.append(f"  {label}={value:.{dp}f}{unit}")
	return "".join(parts)


def _heldout_row_stats(results) -> dict:
	"""Mean/SD per metric of the row across the test seeds; absent metrics omitted."""
	import statistics
	stats = {}
	for attr, _label, _unit, _dp in _HELDOUT_ROW:
		values = [v for v in (getattr(r, attr, None) for r in results)
		          if v is not None and not math.isnan(v)]
		if values:
			spread = statistics.pstdev(values) if len(values) > 1 else 0.0
			stats[attr] = (statistics.mean(values), spread)
	return stats


def _stable_failure_count(results, args) -> tuple[int, int]:
	"""(failed episodes, total episodes) across the test seeds — R11.

	Each seed scores `test_episodes` (fallback: eval_episodes) episodes and
	`acc` is the pass fraction k/N, so round(acc*N) recovers k exactly. Returns
	counts, never a rate: a rate hides N, and N is what the exact CI needs."""
	n_per_seed = int(getattr(args, "test_episodes", None) or args.eval_episodes)
	passed = sum(int(round(r.acc * n_per_seed)) for r in results)
	total = n_per_seed * len(results)
	return total - passed, total


def _heldout_row_agg_str(stats: dict) -> str:
	"""MULTI-SEED tail: mean±SD for each metric present in stats, in report order."""
	parts = []
	for attr, label, unit, dp in _HELDOUT_ROW:
		if attr in stats:
			mean_v, sd_v = stats[attr]
			parts.append(f"  {label}={mean_v:.{dp}f}±{sd_v:.{dp}f}{unit}")
	return "".join(parts)


def _maybe_holdout(args, ec, spec, res, seeds, label: str):
	"""Per-stage held-out (REPORT ONLY) — fires after each stage if --test-seed is set,
	so we see the held-out N→B→C→M trajectory, not just the final. Never feeds selection.

	Returns the held-out winner metric (with .mean_attitude_error_deg / .acc / .fitness)
	so a caller (the dashboard flow_runner) can record it on the stage's experiment;
	returns None when no test-seed is set or the stage was skipped/failed."""
	if res is None or res.best_genome is None:
		return None
	# Multi-seed (--test-seeds) takes precedence over the single --test-seed:
	# score the winner on EACH fresh seed and aggregate mean±std (robust to the
	# documented single-seed controller-eval variance; see project_controller_eval_variance).
	test_seeds = getattr(args, "test_seeds", None)
	seed_list = test_seeds if test_seeds else (
		[args.test_seed] if getattr(args, "test_seed", None) is not None else None)
	if not seed_list:
		return None
	try:
		results = []
		for rs in seed_list:
			ds = _holdout_report(args, ec, spec, res.best_genome, res.final_population,
			                     rs, seeds.train, stage_label=label)
			if ds is not None:
				results.append(ds)
		if not results:
			return None
		if len(results) == 1:
			return results[0]
		import statistics
		from types import SimpleNamespace
		stbs = [r.acc * 100 for r in results]
		errs = [r.mean_attitude_error_deg for r in results]
		fits = [r.fitness for r in results]
		mean = statistics.mean
		sd = lambda xs: statistics.pstdev(xs) if len(xs) > 1 else 0.0
		# The rest of the row (steady/jerk/mono/alt/pos/effort) comes from the single
		# _HELDOUT_ROW declaration, so the printed line and the returned namespace can
		# never disagree about which metrics exist.
		stats = _heldout_row_stats(results)
		# R11 (multi-axis spec): stable is a bounded pass RATE, so its t-CI is
		# approximate. Export the FAILURE COUNT over all report episodes so a reader
		# can put an exact binomial CI on it. Exact because each seed scores
		# test_episodes episodes and acc is k/N. Appended LAST so every existing
		# regex anchored on "stable=…% err=…°" keeps matching.
		fails, n_eps = _stable_failure_count(results, args)
		print(f"  [test-seeds] {label} MULTI-SEED held-out ({len(results)} seeds {seed_list}): "
		      f"stable={mean(stbs):.1f}±{sd(stbs):.1f}%  err={mean(errs):.2f}±{sd(errs):.2f}°"
		      f"{_heldout_row_agg_str(stats)}  stable_fail={fails}/{n_eps}")
		# Return the seed-mean as the stage held-out (so downstream recording uses the
		# robust number). EVERY row metric is carried, present-or-None: a caller that
		# ranks by a fitness weight needs the whole row, and the old hand-listed
		# namespace silently dropped jerk, mono and effort.
		aggregate = SimpleNamespace(acc=mean(stbs) / 100.0,
		                            mean_attitude_error_deg=mean(errs), fitness=mean(fits),
		                            stable_failures=fails, stable_episodes=n_eps)
		for attr, _label, _unit, _dp in _HELDOUT_ROW:
			setattr(aggregate, attr, stats[attr][0] if attr in stats else None)
		return aggregate
	except HoldoutScoringError:
		raise
	except Exception as e:
		# FAIL FAST (14/08/2026). This used to print and return None. On 14/08 the
		# lam0/s31337003 run hit its first failure here at the GRID stage ~30 min
		# in, logged 34 of them, then completed neurons + memory + every
		# stage-select val draw before dying uncaught 2.5 h later: three hours
		# spent on a result that was already unreportable at minute 30. Killing
		# the run at the first failure turns that into a ~30 min loss, and the
		# stage dump is still on disk for a resume.
		print(f"  [test-seed] {label} held-out failed: {e}")
		raise HoldoutScoringError(f"{label} held-out scoring failed: {e}") from e



def _refit_thresholds_from_student(args, ec, seeds, grid, seed_population) -> bool:
	"""One student-state refit round (option A). Stores the TRAINED grid winner's own
	feature samples on args._threshold_refit_samples (-> the run's ThresholdCalibration)
	and returns True; False when the flag is off. Any failure STOPS the run: a run that
	asked for a refit and silently flew the teacher ladder is not that run (until
	09/11/2026 every failure printed "keeping the teacher fit" and continued).

	WHY A REFIT OBLIGATES A REGRID. The thermometer defines the ADDRESS function,
	so new thresholds invalidate every learned cell — the paper-critical THRESHOLD
	MISALIGNMENT finding. The caller therefore RE-RUNS the grid under the new
	ladder rather than reusing the winner that produced the samples; that winner's
	only job is to be a realistic state generator.

	WHY THE SAMPLES, NOT THE LADDER, ARE CARRIED. Every fit site (GRID, NEURONS,
	MEMORY, every held-out and stage-select) re-fits from calibration_from_args(args);
	carrying the pool there gives all of them the same refit ladder, exactly as the
	outer quantile rides in ThresholdCalibration. Before 09/11 only the regrid saw it.

	WHY ONE ROUND, NOT ITERATION. Each round costs a full grid stage (the cheapest
	stage, but not free) and the fixed point is not guaranteed to exist — the
	student that a wider ladder trains visits different states again. One round
	buys the bulk of the correction (teacher-only -> student-informed); further
	rounds are an open question, not a default.
	"""
	if not getattr(args, "threshold_refit_from_student", False):
		return False
	if not seed_population:
		raise SystemExit("[thr-refit] the grid produced no winner to sample from — the refit cannot run")
	eps = int(getattr(args, "threshold_refit_episodes", 10))
	print(f"  [thr-refit] training the grid winner, then rolling it out for {eps} episodes to collect "
	      f"the STUDENT's own feature distribution (the teacher fit under-covers it)")
	cols = _student_refit_samples(args, ec, seeds, grid, seed_population[0], eps)
	n = len(cols[0]) if cols else 0
	if n == 0:
		raise SystemExit("[thr-refit] the student rollout returned no samples — the refit cannot run")
	args._threshold_refit_samples = tuple(tuple(c) for c in cols)
	print(f"  [thr-refit] {n} student samples per feature ({len(cols)} features) pooled with the teacher "
	      f"pool at EVERY fit site; REGRIDDING (the address function moved, so every cell is stale)")
	return True


def _refuse_refit_without_grid(args, path: str) -> None:
	"""The refit's student pool exists only in the run that collected it (it is not
	in any checkpoint), so a path that skips the grid would fit the TEACHER ladder
	and read cells written under the refit one. Refuse, never degrade."""
	if getattr(args, "threshold_refit_from_student", False):
		raise SystemExit(f"--threshold-refit-from-student cannot run with {path}: the student pool "
		                 "is collected after the grid and is not saved, so the ladder these cells were "
		                 "written under cannot be rebuilt. Re-fly the run from the grid.")


def _student_refit_samples(args, ec, seeds, grid, winner, eps: int) -> list:
	"""The trained grid winner's visited feature values. Grid genomes carry NO cells
	(the grid trains inside evaluate_batch and discards them), so the winner is first
	trained on a copy with the grid's own evaluator — the same K-fold accumulate, ladder
	and train seed the grid scored it under — then materialized and flown. Rolling the
	raw winner out (10/08 to 09/11) flew an EMPTY memory, not the student."""
	from wnn.control.evaluator import controller_genome_from_arch
	student = winner.clone()
	student.cells = None
	try:
		grid._evaluator._evaluate_core([student], write_back=True)
		cg = controller_genome_from_arch(student, grid._probe_spec, grid.thresholds)
		return collect_student_feature_samples(cg, ec, eps, seeds.train)
	except Exception as e:
		raise RuntimeError(f"[thr-refit] student-state collection failed: {e} — the run asked for "
		                   "--threshold-refit-from-student and cannot honour it") from e


def _stage_entry_from_checkpoint(path, top_k: int | None = None, allow_arch_only: bool = False):
	"""(LABEL, spec, res-like, iterations_run) for ONE stage checkpoint, or None
	when the file is not a usable stage checkpoint (no spec / no genome).

	CTRL-56: REFUSES (ArchOnlyEntryError) when a loaded entry carries no trained cells,
	unless `allow_arch_only` — set only by callers that retrain such an entry on the
	train seed (the held-out path: --recalc-headline, resume reload) or merely inspect.
	Every pre-CTRL-56 GRID checkpoint holds them (GRID#2 always, see ckpt_cells).

	The label comes from the checkpoint's own `phase_name` (GRID, NEURONS, ...),
	the res-like carries `final_population` (fitness-sorted, so pop[0] is the
	published genome) and `best_genome` — exactly what `_select_headline_stage`
	and `_maybe_holdout` read. top_k=None loads the whole population; an int
	streams only the first top_k members (bounded memory: a b24 n256 stage file is
	~3.4 GB of YAML text, and stage-select never reads past pop[:K])."""
	from types import SimpleNamespace
	from wnn.control.evaluator import ControllerSpec
	from wnn.ram.strategies.phased.checkpoint import load_checkpoint, load_checkpoint_top_k
	from wnn.ram.strategies.phased.codecs import ControllerGenomeCodec

	codec = ControllerGenomeCodec()
	cp = (load_checkpoint(str(path), codec) if top_k is None
	      else load_checkpoint_top_k(str(path), codec, top_k))
	if cp is None:
		return None
	name = Path(str(path)).name
	spec_d = (cp.extra or {}).get("spec")
	if not isinstance(spec_d, dict):
		print(f"  [stage-ckpt] {name}: no spec in checkpoint — skipped")
		return None
	pop = list(cp.final_population or [])
	if not pop:
		if cp.best_genome is None:
			print(f"  [stage-ckpt] {name}: neither population nor best_genome — skipped")
			return None
		pop = [cp.best_genome]
	label = str(cp.phase_name or name).upper()
	print(f"  [stage-ckpt] {name}: {label} population={len(pop)}"
	      f"{'' if top_k is None else f' (top-{top_k} streamed)'}")
	from wnn.control.ckpt_cells import arch_only_indices, refuse_arch_only
	if not allow_arch_only:
		refuse_arch_only(pop, f"stage checkpoint {path}", [f"{label}#{i}" for i in range(len(pop))])
	elif arch_only_indices(pop):
		print(f"  [stage-ckpt] {name}: ARCH-ONLY entries (no cells) "
		      f"{[f'{label}#{i}' for i in arch_only_indices(pop)][:12]} — the held-out path retrains "
		      f"them on the train seed (CTRL-56: never score them score-only)")
	return (label, ControllerSpec(**spec_d),
	        SimpleNamespace(final_population=pop, best_genome=cp.best_genome),
	        int(cp.iterations_run or 0))


def _stage_entries_from_checkpoints(ckpt_dir, top_k: int | None = None,
                                    allow_arch_only: bool = False) -> list:
	"""Rebuild `stage_entries` from a run's saved stage checkpoints.

	Reads `stageN_<name>.yaml.gz` (emergency dumps ignored — they are mid-stage
	snapshots of a stage that also has a final one) and returns them in stage
	order as (LABEL, spec, res-like). The label comes from the checkpoint's own
	`phase_name`, so this never needs to know which stages a run happened to
	execute. Each entry carries the stage's saved `final_population` (whole, or
	only its first `top_k` members when given — see _stage_entry_from_checkpoint),
	which is exactly what `_select_headline_stage` slices its top-K from."""
	import re

	found = []
	for p in sorted(Path(ckpt_dir).glob("stage*_*.yaml.gz")):
		m = re.match(r"stage(\d+)_", p.name)
		if m is None:
			continue
		e = _stage_entry_from_checkpoint(p, top_k, allow_arch_only=allow_arch_only)
		if e is not None:
			found.append((int(m.group(1)), e[:3]))
	found.sort(key=lambda t: t[0])
	return [e for _sn, e in found]


def _stage_select_top_k(args) -> int:
	"""The K of the union stage-select (top-K genomes of every stage)."""
	from wnn.control.controller_orchestrator import ControllerOrchestrator
	return max(1, int(getattr(args, "stage_select_top_k",
	                          ControllerOrchestrator.STAGE_SELECT_TOP_K)))


def _test_seeds_configured(args) -> bool:
	"""True when the run publishes held-out rows (--test-seeds or --test-seed)."""
	return bool(getattr(args, "test_seeds", None)) or getattr(args, "test_seed", None) is not None


def _resume_completed_stages(args, resume_state: dict, resume_start_stage: int,
                             skip_stages: set) -> list:
	"""Stages an UNINTERRUPTED run would have finished before `resume_start_stage`
	— the ones a resume must reload so its stage-select and per-stage report match
	(13/10/2026, _tw20 s2: a stage-4 resume ranked 3 MEMORY candidates, not 9).

	Returns [(stage_num, name, path-or-None)] in stage order. GRID (0) is listed
	only when test seeds are set, because only then does a fresh run make it a
	candidate (_run_one's `_grid_stage_entry`). --skip-stages members are left out
	(a fresh run produced nothing for them either). Under --resume-mode next the
	DUMPED stage was cut short by choice; its final checkpoint is used when one
	exists, else path=None = "use the emergency snapshot itself" (said loudly).

	FAILS LOUDLY when a required stage checkpoint is missing: a resume that quietly
	ranked fewer candidates is how the 3-candidate headline got banked."""
	from wnn.control.controller_orchestrator import _STAGES
	from wnn.ram.strategies.phased.checkpoint import find_checkpoint_file
	names = {0: "grid"}
	names.update({i: key for i, (key, _n, _k, _d) in enumerate(_STAGES, start=1)})
	want = [0] if _test_seeds_configured(args) else []
	want += [sn for sn in range(1, resume_start_stage) if names[sn] not in skip_stages]
	if not want:
		return []
	ckpt_dir = getattr(args, "save_stage_checkpoints", None)
	_sn = resume_state.get("stage_num")
	dumped = int(_sn) if _sn is not None else None
	mode = (resume_state.get("resume_mode") or "same").lower()
	out, missing = [], []
	for sn in want:
		p = (find_checkpoint_file(Path(ckpt_dir) / f"stage{sn}_{names[sn]}.pkl")
		     if ckpt_dir else None)
		if p is not None:
			# A "final" a shutdown wrote (pre-15/10 code) is not a finished stage —
			# reloading it would rank cancelled-evaluation genomes.
			from wnn.control.stage_completion import checkpoint_is_complete_final
			ok, why = checkpoint_is_complete_final(p)
			if not ok:
				missing.append(f"{p.name} ({why})")
				out.append((sn, names[sn], p))
				continue
		if p is None and mode == "next" and sn == dumped:
			print(f"  [resume] WARNING Stage {sn} ({names[sn].upper()}) has no FINAL checkpoint "
			      f"(--resume-mode next cut it short) — its stage-select candidates are the "
			      f"EMERGENCY SNAPSHOT (gen {resume_state.get('generation')}), not a finished stage")
		elif p is None:
			missing.append(f"stage{sn}_{names[sn]}.yaml.gz")
		out.append((sn, names[sn], p))
	if missing:
		raise SystemExit(
			f"[resume] REFUSING to resume at stage {resume_start_stage}: the finished "
			f"stage checkpoint(s) {missing} are missing from "
			f"{ckpt_dir or '(no --save-stage-checkpoints dir)'}. An uninterrupted run "
			f"ranks the top-{_stage_select_top_k(args)} of EVERY stage and publishes every "
			f"stage's held-out; resuming without them would silently shrink both. "
			f"Re-run from scratch, or restore the checkpoints.")
	return out


def _same_file(a, b) -> bool:
	"""True when both paths exist and name the same file (b may be None)."""
	try:
		return b is not None and os.path.samefile(str(a), str(b))
	except OSError:
		return False


def _reload_completed_stages(args, ec: EpisodeConfig, seeds, resume_state: dict,
                             completed: list) -> list:
	"""Reload each finished stage (top-K only) and re-publish its held-out, in stage
	order, where a fresh run would have published it (before the resumed stage).
	Returns [(LABEL, spec, res-like, held-out-or-None)].

	Identity with an uninterrupted run: the candidates are the stage checkpoint's
	pop[:K] — the genomes `_release_prior_populations` keeps — and the held-out
	RESULT / MULTI-SEED rows score pop[0], the genome a fresh run scores. The
	checkpoint is written before (stages 1-4) or after (GRID) that held-out, and
	both paths train on the train seed under train-seed thresholds, so the rows are
	the ones the killed attempt printed. Only the DESCRIPTIVE "population" line
	differs: it spans the top-K here instead of the fresh run's 8-genome sample.

	The "STAGE n (NAME) done" line keeps the marker's per-stage anchors working
	(controller_arm_lib.sh `held_neurons`)."""
	from types import SimpleNamespace
	k = _stage_select_top_k(args)
	out = []
	for sn, name, path in completed:
		if path is None or _same_file(path, resume_state.get("source_path")):
			# --resume-mode next: the stage the resume file holds. Either the cut-short
			# emergency snapshot (path None) or the stage's FINAL checkpoint, which the
			# lib passes when "stage k-1 finished, stage k never dumped" — already in
			# memory as resume_state, so it is not read a second time.
			pop = list(resume_state.get("population") or [])[:k]
			spec = resume_state.get("spec")
			res = SimpleNamespace(final_population=pop or None,
			                      best_genome=resume_state.get("best_genome"))
			label, iters = name.upper(), resume_state.get("generation")
			src = "the emergency snapshot" if path is None else str(path)
		else:
			# allow_arch_only: _maybe_holdout / stage-select retrain them (CTRL-56).
			e = _stage_entry_from_checkpoint(path, top_k=k, allow_arch_only=True)
			if e is None:
				raise SystemExit(f"[resume] stage checkpoint {path} is unusable (no spec/genome) — "
				                 f"refusing to resume with a shrunken stage-select pool")
			label, spec, res, iters = e
			src = str(path)
		print(f"  STAGE {sn} ({label}) done: reloaded on resume from {src} "
		      f"(gen {iters}; finished by an earlier attempt — not re-run)")
		ho = _maybe_holdout(args, ec, spec, res, seeds, label)
		out.append((label, spec, res, ho))
	return out


def _recalc_headline(args, ec: EpisodeConfig) -> None:
	"""Re-run the headline selection for an ALREADY-FLOWN run, from its checkpoints.

	Nothing is trained and nothing is written: this re-scores the saved candidates
	on the val seeds and prints the same STAGE TABLE / HEADLINE block a live run
	prints. The caller must pass the SAME flags the original run used — the seeds,
	the episodes and the scoring all derive from them, so a mismatched flag would
	silently produce a number that is not comparable with the original."""
	_refuse_refit_without_grid(args, "--recalc-headline (nothing is re-collected)")
	# allow_arch_only: every candidate is scored through _holdout_report, which retrains
	# an arch-only one on the train seed exactly as the live stage-select did (CTRL-56:
	# verified byte-identical VAL rows, a50 s1-s3 GRID#2, live vs 300-unit stress recalc).
	entries = _stage_entries_from_checkpoints(args.recalc_headline,
	                                          top_k=_stage_select_top_k(args), allow_arch_only=True)
	if not entries:
		raise SystemExit(f"--recalc-headline: no usable stage checkpoints in {args.recalc_headline}")
	if hold_pool_full(args) or screen_armed(args):
		# CTRL-159 A2 / CTRL-162: the last stage's WHOLE carried population is the pool (the live run holds it).
		entries[-1] = _stage_entries_from_checkpoints(args.recalc_headline, top_k=None, allow_arch_only=True)[-1]
	base = args.base_seed if args.base_seed is not None else args.seed
	seeds = resolve_seed_set(base=base, run_index=0, train=args.train_seed,
	                         test=args.test_seed, val=args.val_seed)
	log_seed_set(seeds)
	print(val_units_line(args, seeds), flush=True)   # refuses a val unit that is not disjoint
	print(f"\n[recalc] re-selecting the headline over {len(entries)} stages "
	      f"({', '.join(lbl for lbl, _s, _r in entries)}) from {args.recalc_headline}")
	# stage_holdouts is empty: the per-stage report blocks live in the original
	# run's log and are unchanged by re-selection. The selector scores the genome
	# it picks on the test seeds itself, so the headline triple is still the
	# selected genome's own number.
	headline = _select_headline_stage(args, ec, seeds, entries, {})
	_recalc_summary(args, headline)
	_recalc_save_pick(args, headline)


def _recalc_save_pick(args, headline) -> None:
	"""--save-winner with --recalc-headline (CTRL-121, 05/12/2026): persist the RE-PICKED genome exactly as a live
	run's --save-winner persists its headline (best_genome = pop[0] = the pick, the pick's stage top-K behind it,
	under the pick's own spec), so a re-pick is a scorable controller of its own. Unset = nothing is written (the
	historical report-only recalc). An arch-only pick was trained in place on the train seed by the selector."""
	if getattr(args, "save_winner", None) is None:
		return
	if headline is None:
		raise SystemExit("--recalc-headline --save-winner: no headline was picked, nothing to save")
	print(f"\n[save-winner] best_genome = pop[0] = the RE-PICKED headline genome {headline.key}")
	_save_winner(args.save_winner, args, headline.spec, headline.genome, headline.population, None,
	             headline_key=headline.key)


def _recalc_summary(args, headline) -> None:
	"""ONE greppable line per recalc: the pick under this rule and its report-unit row
	(the pre-registered comparison, docs/ctrl_select_tail_prereg.md, reads it straight)."""
	rule = (f"val_units={val_units_count(args)} select={select_tail_token(args).split(',')[0]}"
	        f"{dedupe_token(args).replace(',', ' ')}{track_val_token(args).replace(',', ' ')}"
	        f"{hold_token(args).replace(',', ' ')}{screen_token(args).replace(',', ' ')}")
	if headline is None or getattr(headline, "report", None) is None:
		print(f"[recalc] PICK {args.recalc_headline} {rule} headline=NONE (nothing scored)")
		return
	wh = headline.report
	fails = getattr(wh, "stable_failures", None)
	n_eps = getattr(wh, "stable_episodes", None)
	fail_s = f" fails={fails}/{n_eps}" if fails is not None else " fails=n/a"
	print(f"[recalc] PICK {args.recalc_headline} {rule} headline={headline.key} "
	      f"stage={headline.label} report({len(getattr(args, 'test_seeds', None) or [0])} units): "
	      f"stable={wh.acc * 100:.2f}% err={wh.mean_attitude_error_deg:.3f}°"
	      f"{_heldout_row_str(wh)}{fail_s}", flush=True)


def _select_headline_stage(args, ec: EpisodeConfig, seeds, stage_entries,
                           stage_holdouts: dict) -> str | None:
	"""Publish EVERY stage's held-out triple; headline the stage chosen on `seeds.val`.

	Why this exists (08/08/2026). The run's reported answer used to be hardcoded to
	the MEMORY stage (`--save-winner [-1]`). Across 8 paired runs MEMORY beat NEURONS
	only 2/8, and L4 showed the stages landing within ~0.05° of each other — so a
	fixed stage is arbitrary, and picking the best stage AFTER seeing the test seeds
	is best-of-N inflation (E[max] > max E). Both are fixed by selecting on a draw
	that is disjoint from BOTH the search folds and the test seeds:

	    search folds -> train   |   seeds.val -> picks the stage   |   test seeds -> published

	SELECTION IS A UNION RANKING, NOT PER-STAGE SCORING. Every stage's winner is scored
	on the SAME val draws, then all candidates are ranked together in ONE call to the
	run's own fitness calculator. Why it must be done this way (got wrong 08/08/2026):

	  * `FitnessCalculatorControllerHarmonic` is RANK-based — WHM over per-metric ranks
	    computed WITHIN the list it is handed, and `n == 1 -> 1.0`. A rank means nothing
	    outside the population it came from, so scoring each stage SEPARATELY and
	    comparing the resulting numbers is invalid. It is also perverse: a winner is
	    `pop[0]` of its own population, so it ranks 1 there and every stage scores
	    exactly 1.0 — selection on a constant. Verified empirically.
	  * Handing all candidates to the calculator AS ONE LIST is precisely the case a
	    rank-WHM is valid for: they compete on the same population, so a genome cannot
	    win by having had weaker company.

	MULTI-SEED VAL (--val-units draws, default 5, derived `seeds.val + i`). One val
	draw would make best-of-N selection a lottery — the more candidates screened on a single finite
	draw, the likelier the winner is one that got lucky there. Averaging the metrics
	across 5 val seeds before ranking damps that, exactly as the report block uses 5.
	This is NOT a leak: val is disjoint from both the search folds and the test seeds,
	so the published number stays honestly measured whichever candidate wins.

	    search folds -> train | seeds.val + 0..4 -> ranks the candidates | test seeds -> published

	Only the winner of each stage is scored here (`final_population=None` forces
	`pop=[best_genome]`): the population sample exists for descriptive stats and would
	just multiply cost. Extending this to the full carried populations is a follow-up —
	it needs bounded top-K retention before `_release_prior_populations` frees them.

	`stage_entries` is [(label, spec, res), ...]. Returns the headline pick
	(`_headline_pick`: label, key, spec, genome, population) or None."""
	import itertools
	import statistics
	from types import SimpleNamespace
	from wnn.control.controller_orchestrator import ControllerOrchestrator
	# --val-units N (default 5 = the pre-flag list): unit i = seeds.val + i, checked
	# disjoint from the test units and the train/test seeds (wnn.control.val_units).
	VAL_SEEDS = checked_val_unit_seeds(args, seeds)
	_TOP_K = max(1, int(getattr(args, "stage_select_top_k",
	                            ControllerOrchestrator.STAGE_SELECT_TOP_K)))

	def _mean_metric(ms):
		"""Average the fields the fitness calculator ranks, across val draws."""
		def avg(attr, default=None):
			vals = [getattr(m, attr, None) for m in ms]
			vals = [v for v in vals if v is not None]
			# The hold-window columns are NaN on a val unit where no episode reached the
			# window (cpu_score::hold_mean): average over the units that HAVE a value, the
			# same "reached" convention as inside a unit (all NaN ⇒ None, the calculator's
			# missing-value rule). Every other column is untouched.
			if attr in ("mean_position_hold_m", "mean_dz_hold_m"):
				vals = [v for v in vals if math.isfinite(v)]
			return statistics.mean(vals) if vals else default
		return SimpleNamespace(
			reward=avg("reward", 0.0), stable_rate=avg("stable_rate", 0.0),
			acc=avg("acc", 0.0), mean_attitude_error_deg=avg("mean_attitude_error_deg", 0.0),
			mean_steady_error_deg=avg("mean_steady_error_deg"),
			motor_jerk_mean=avg("motor_jerk_mean"), mono_violations_total=avg("mono_violations_total"),
			mean_effort=avg("mean_effort"),
			# The translation channels are fields the calculator ranks too
			# (17/08/2026). Dropping them here handed the union ranking a None
			# and the alt weight was discarded with a warning — the ONE site
			# noisy enough to notice, which is how the whole gap surfaced.
			mean_altitude_error_m=avg("mean_altitude_error_m"),
			mean_position_error_m=avg("mean_position_error_m"),
			mean_dx_m=avg("mean_dx_m"), mean_dy_m=avg("mean_dy_m"),
			mean_position_hold_m=avg("mean_position_hold_m"), mean_dz_hold_m=avg("mean_dz_hold_m"),
			mean_mid_error_deg=avg("mean_mid_error_deg"))  # ABI 60 (None unless armed)

	# CANDIDATES = the top-K genomes of EVERY stage, ranked together in one population.
	# `final_population` survives the orchestrator's release trimmed to K
	# (_release_prior_populations), so pop[0] — the genome that IS the published
	# result and the exported member — is always a candidate. Falling back to
	# best_genome keeps older checkpoints and resumed runs scoreable.
	cand: list = []          # [(key, label, spec, genome), ...]
	for label, spec, res in stage_entries:
		if res is None:
			continue
		pop = list(getattr(res, "final_population", None) or [])
		if not pop:
			bg = getattr(res, "best_genome", None)
			if bg is None:
				continue
			pop = [bg]
		for i, g in enumerate(pop[:_TOP_K]):
			cand.append((f"{label}#{i}" if len(pop) > 1 else label, label, spec, g))
	# CTRL-118 --stage-select-dedupe on: one genome listed by two stages (a carry the
	# later stage never improved) is scored and ranked ONCE. Off = `cand` untouched.
	cand, twin_of = dedupe_stage_candidates(args, cand)

	scored: dict = {}
	cand_meta: dict = {}
	tails: dict = {}         # --select-tail: key -> tail term over ALL its pooled val episodes
	holds: dict = {}         # --select-hold: key -> (diverged, mean wobble) over ALL its val HOLD episodes
	# CTRL-121 --track-val-T: every val unit flies each listed figure period (pooled below);
	# unset = [("", ec)], the unchanged one call per unit (wnn.control.val_track_periods).
	val_ecs = val_episode_configs(args, ec)

	def _track_read(key, label, spec, genome):
		"""The candidate's VAL tracking read(s) -> scored / cand_meta / tails (unchanged per-candidate body)."""
		per_seed, tail_rows = [], []
		for vs, (t_sfx, vec) in itertools.product(VAL_SEEDS, val_ecs):   # unit-major
			sink = new_episode_sink(args)    # None (tail off) = the unchanged call
			try:
				if screen_armed(args):
					# CTRL-162: no rival rows, ONE threshold fit per (spec, period) — both genome-independent.
					vm = _holdout_report(args, vec, spec, genome, None,
					                     vs, seeds.train, stage_label=f"{key}-VAL{vs}{t_sfx}",
					                     episode_sink=sink, with_rivals=False, thresholds=_thr_of(spec, vec))
				else:
					vm = _holdout_report(args, vec, spec, genome, None,
					                     vs, seeds.train, stage_label=f"{key}-VAL{vs}{t_sfx}",
					                     episode_sink=sink)
			except HoldoutScoringError:
				raise
			except Exception as e:
				# FAIL FAST — same rule as _maybe_holdout above. Swallowing these
				# is how 25 of the 34 failures on 14/08 went unnoticed until the
				# run died: every candidate was "excluded from selection" until
				# nothing was left and the headline silently fell back to MEMORY.
				print(f"  [stage-select] {key}: val seed {vs}{t_sfx} failed ({e})")
				raise HoldoutScoringError(
					f"stage-select {key}: val seed {vs}{t_sfx} failed: {e}") from e
			if vm is not None:
				per_seed.append(vm)
				if sink is not None:
					tail_rows.extend(genome0_rows(sink, f"{key}-VAL{vs}{t_sfx}"))
		if tail_rows:
			# Pooled over every val unit: near_fail's count is the per-unit sum it always
			# was; p99 needs the pool (a percentile of percentiles is not one).
			tails[key] = tail_value(args, tail_rows)
		if per_seed:
			scored[key] = _mean_metric(per_seed)
			cand_meta[key] = (label, spec, genome)
		else:
			print(f"  [stage-select] {key}: no val draw scored — excluded from selection")

	thr_cache: dict = {}

	def _thr_of(spec, vec):
		"""CTRL-162: the train-seed threshold fit _holdout_report computes for (spec, vec), fit ONCE."""
		key = (id(spec), id(vec))
		if key not in thr_cache:
			thr_cache[key] = _test_thresholds(args, vec, spec, VAL_SEEDS[0], seeds.train, use_score=True)
		return thr_cache[key]

	def _screen_rank(labels):
		"""CTRL-162: ({label: fit}, {label: R}) over `labels` under the run's rule (+ rank(hold) for wobble)."""
		fits = dict(zip(labels, _stage_select_calculator(args).fitness([scored[l] for l in labels])))
		if select_hold_mode(args) == "wobble":
			return fits, hold_rank_winner(labels, fits, tails, holds)[1]
		return fits, off_mode_ranks(labels, fits, tails)

	def _screen_store(meta, key, per_seed, rows):
		"""CTRL-162: one screened member's VAL values, exactly as _track_read stores a full read's."""
		if select_tail_mode(args) != "off":
			if not rows:
				raise HoldoutScoringError(f"stage-select screen {key}: no per-episode rows (the export is GPU-scorer "
				                          "only; unset WNN_CONTROLLER_GPU_EVAL=0 or run with --select-tail off)")
			tails[key] = tail_value(args, rows)
		scored[key] = _mean_metric(per_seed)
		cand_meta[key] = meta[key]

	def _screen_reads():
		"""CTRL-162 --select-screen: hold gate (if armed) -> batched screen -> top M full read. Returns
		(labels ranked, top M, screened-only keys, {key: full read == screen}, vetoed)."""
		pool = cand + full_pool_extras(stage_entries, cand, _TOP_K)
		meta = {k: (l, sp, g) for k, l, sp, g in pool}
		for k, l, sp, g in pool:
			if getattr(g, "cells", None) is None and getattr(ec, "geometry", None) is None:
				_track_read(k, l, sp, g)          # stamps the train-seed cells (a full read: no screen needed)
		if hold_armed(args):
			holds.update(_val_hold_terms_by_spec(args, ec, pool, VAL_SEEDS, seeds.train))
		keys = [p[0] for p in pool]
		labels = hold_gate_survivors(keys, holds) if select_hold_mode(args) == "gate" else keys
		todo = [p for p in pool if p[0] in labels and p[0] not in scored]
		for spec, members in _group_by_spec(todo):
			per_seed, rows = _val_track_screen(args, val_ecs, spec, members, VAL_SEEDS, seeds.train, _thr_of)
			for k, _g in members:
				_screen_store(meta, k, per_seed[k], rows[k])
		screened = {p[0] for p in todo}
		fits, comb = _screen_rank(labels)
		top = screen_top_members(labels, fits, comb, screen_top(args))
		agree = {}
		for k in [t for t in top if t in screened]:
			before = _read_repr(scored[k], tails.get(k))
			_track_read(k, *meta[k])
			agree[k] = before == _read_repr(scored[k], tails.get(k))
		print(f"  [stage-select] screen (--select-screen full:{screen_top(args)}): {len(pool)} genomes, "
		      f"{len(labels)} ranked, {len(screened)} screened, top {len(top)} fully read "
		      f"({sum(agree.values())}/{len(agree)} equal to their screen bit for bit)", flush=True)
		return labels, top, screened - set(top), agree, set(holds) - set(labels)

	screen_state = None
	pool_survivors: list = []
	if screen_armed(args):
		screen_state = _screen_reads()
	else:
		for key, label, spec, genome in cand:
			_track_read(key, label, spec, genome)
		if hold_armed(args):
			# CTRL-151: the HOLD read of the SAME val units, after the tracking read(s) (an arch-only candidate
			# carries its train-seed cells by then: score-only), pooled over every unit. CTRL-163: batched, one
			# scorer call per unit per stage spec — each candidate's values are its solo read's (batch invariance).
			holds.update(_val_hold_terms_by_spec(args, ec, cand, VAL_SEEDS, seeds.train))
		# CTRL-159 A2 --select-hold-pool full: the rest of the LAST stage's population joins the gate pool. Each extra
		# member flies the hold read first (an arch-only one gets its tracking read first: it stamps the train-seed
		# cells); only the survivors of the gate fly the tracking read the ranking needs. Off = no extra member.
		extras = full_pool_extras(stage_entries, cand, _TOP_K) if hold_pool_full(args) else []
		for key, label, spec, genome in extras:
			if getattr(genome, "cells", None) is None:
				_track_read(key, label, spec, genome)      # stamps the train-seed cells the hold read needs
		if extras:
			# One batched read per VAL unit over every extra member (they share the last stage's spec).
			holds.update(_val_hold_terms_batched(args, ec, extras[0][2], [(k, g) for k, _l, _s, g in extras],
			                                     VAL_SEEDS, seeds.train))
		if hold_pool_full(args):
			pool_survivors = hold_gate_survivors(list(holds), holds)
			for key, label, spec, genome in extras:
				if key in pool_survivors and key not in scored:
					_track_read(key, label, spec, genome)
			print(f"  [stage-select] hold pool (--select-hold-pool full): {len(holds)} genomes ({len(cand)} top-K union + "
			      f"{len(extras)} more of the last stage), {len(pool_survivors)} pass the hold gate", flush=True)

	# ONE ranking over the union of candidates, using the run's own weights.
	winner, whms, combined = None, {}, {}
	vetoed: set = set()      # --select-hold gate: candidates the hold gate removed
	if screen_state is None and hold_pool_full(args) and not any(l in scored for l in pool_survivors):
		raise HoldoutScoringError("stage-select --select-hold-pool full: no gate survivor was tracking-read")
	if scored:
		labels = list(scored)
		if screen_state is not None:
			labels, vetoed = screen_state[0], screen_state[4]
		elif hold_pool_full(args):
			# CTRL-159 A2: the off-mode selector runs on the gate's SURVIVORS only (the calculator's fit
			# included: a vetoed extra member was never tracking-read).
			labels = [l for l in pool_survivors if l in scored]
			vetoed = set(holds) - set(pool_survivors)
		# Aggregation via _select_aggregation: ARITHMETIC by default (19/08, Luiz —
		# the harmonic combine selected specialists: arm 9's headline won on steady
		# rank-1 ALONE, dead last on jerk at nearly zero cost, 72% of its score from
		# one cell; the weights read as trade-offs, so the selector must honour all
		# of them). When --fit-aggregation is set, the run is coherent under that
		# one mode end-to-end — the fitness A/B's contract.
		calc = _stage_select_calculator(args)
		# No fallback (13/10/2026). A failing calculator used to fall back to "lowest
		# val steady" — a DIFFERENT selection rule whose headline then banked exactly
		# like a ranked one (only the .out said otherwise). It never fired in any log;
		# if it ever does, that is a defect to see, not a rule to swap in silently.
		vals = calc.fitness([scored[l] for l in labels])
		whms = dict(zip(labels, vals))
		winner = min(whms, key=lambda l: whms[l])
		if screen_state is not None:
			# CTRL-162: R over the screened pool (the top M now carry their full-read values), best of the top M.
			whms, combined = _screen_rank(labels)
			winner = screen_winner(labels, whms, combined, screen_state[1])
		elif hold_pool_full(args):
			# CTRL-159 A2: the off-mode R over the survivor pool (gated above).
			winner, combined = survivor_pool_winner(labels, whms, tails)
		elif holds and select_hold_mode(args) == "gate":
			# CTRL-159 --select-hold gate: the off-mode R over the whole pool, argmin over the hold survivors.
			winner, combined, survivors = hold_gate_winner(labels, whms, tails, holds)
			vetoed = set(labels) - set(survivors)
		elif holds:
			# --select-hold wobble: rank(fit) [+ rank(tail)] + rank(hold), see wnn.control.hold_select.
			winner, combined = hold_rank_winner(labels, whms, tails, holds)
		elif tails:
			# --select-tail near_fail|p99: rank(fit) + rank(tail), see wnn.control.select_tail.
			winner, combined = tail_rank_winner(labels, whms, tails)

	print("\n" + "=" * 72)
	print("  STAGE TABLE — every stage published; headline = val-selected (union rank)")
	print("=" * 72)
	win_label = cand_meta[winner][0] if winner in cand_meta else winner
	for label, _spec, _res in stage_entries:
		ho = stage_holdouts.get(label.upper())
		# stable/err lead, then the FULL row from the one _HELDOUT_ROW declaration
		# — steady, jerk, mono, alt, pos, effort. This site used to hand-list
		# stable/err/steady and stop, so every stage but the headline reported no
		# altitude at all: a sweep pre-registered on held-out altitude could not
		# read altitude off its own stage table. Exactly the allowlist disease
		# 352035f4 cured for the per-seed rows, still alive one print site over.
		# _heldout_row_str OMITS absent metrics rather than printing 0.0 — a zero
		# altitude reads as a genome holding height perfectly.
		triple = ("stable=%.1f%% err=%.2f°%s" % (
			ho.acc * 100, ho.mean_attitude_error_deg, _heldout_row_str(ho))
			) if ho is not None else "(no held-out)"
		# The stage row publishes pop[0]; each of its top-K candidates gets its own
		# val/whm line underneath, so a reader can see WHY one of them was chosen.
		print(f"  {label:<9} {triple}")
		for key in [k for k in scored if cand_meta[k][0] == label]:
			v = scored[key]
			val_s = ("val %.1f%%/%.2f°/%s" % (
				v.acc * 100, v.mean_attitude_error_deg,
				("%.2f°" % v.mean_steady_error_deg) if v.mean_steady_error_deg is not None else "n/a"))
			# EVERY ranked dimension must be visible in this line, or the table cannot
			# explain its own winner (first live table: a 0%-stable genome out-ranked
			# healthy ones purely on jerk+mono). alt/pos joined 19/08 — their absence
			# meant the alt-weighted arms' markers recorded candidate rows MISSING a
			# ranked dimension, so re-deriving a headline from the marker alone was
			# impossible. Same allowlist disease as the held-out row; same cure.
			aux = "rw %.2f jrk %s mono %s" % (
				v.reward if v.reward is not None else float("nan"),
				("%.4f" % v.motor_jerk_mean) if v.motor_jerk_mean is not None else "n/a",
				("%.1f" % v.mono_violations_total) if v.mono_violations_total is not None else "n/a")
			if getattr(v, "mean_altitude_error_m", None) is not None:
				aux += " alt %.3fm" % v.mean_altitude_error_m
			if getattr(v, "mean_position_error_m", None) is not None:
				aux += " pos %.3fm" % v.mean_position_error_m
			# "fit=", not "whm=": the combine step is selectable, and a label
			# hardcoding one mean would disguise exactly the change that moves
			# headlines (arm 9: MEMORY#0 under WHM, CONNECTIONS#0 under arithmetic).
			fit_s = ("fit=%.4f" % whms[key]) if key in whms else "fit=n/a"
			if key in combined:
				fit_s += (" %s" % tail_cell(args, tails[key]) if key in tails else "")
				fit_s += (" %s" % hold_cell(holds[key]) if key in holds else "") + " R=%.1f" % combined[key]
				fit_s += " [veto]" if key in vetoed else ""
				fit_s += _screen_tag(screen_state, key)
			mark = "  <- HEADLINE" if key == winner else ""
			print(f"    {key:<14} {val_s:<26} {aux:<44} {fit_s}{mark}")
		for row in twin_rows(twin_of, label):
			print(row)
	# The combine word is READ OFF THE CALCULATOR, never hardcoded. It was
	# hardcoded to "arithmetic" until 20/08/2026, so a --fit-aggregation
	# harmonic run printed "ZRank(...), ONE arithmetic weighted-rank" the moment
	# the flag was honoured end-to-end — a footer contradicting the very name
	# beside it. Same failure class as the 18/08 grid label that printed no
	# `alt=`: a log describing the ranking wrongly is how a silent no-op survives
	# review. If the calculator exposes no aggregation, say so rather than guess.
	combine = {"harmonic": "harmonic", "arithmetic": "arithmetic",
	           "zscore": "z-score",
	           "desirability": "desirability"}.get(getattr(calc, "aggregation", None), "unnamed")
	print(f"  (published triple = REPORT seeds, always pop[0]; 'val' = mean over {len(VAL_SEEDS)} "
	      f"disjoint val seeds {VAL_SEEDS[0]}..{VAL_SEEDS[-1]}; fit = {calc.name if scored else 'n/a'}, "
	      f"ONE {combine} weighted-rank over ALL {len(scored)} candidates — top-{_TOP_K} of every stage together)"
	      f"{dedupe_footer(twin_of)}")
	if combined and tails:
		print(tail_footer(args))
	if holds:
		print(hold_footer(args, len(VAL_SEEDS)))
	if screen_state is not None:
		print(screen_footer(args, len(screen_state[0]) + len(screen_state[4]), len(screen_state[2]) + len(screen_state[3])))
	if track_val_footer(args):
		print(track_val_footer(args))
	if winner is None:
		print("  [stage-select] no stage could be scored on val — headline falls back to MEMORY")
		return None
	headline = _headline_pick(stage_entries, winner, cand_meta)
	print(f"  [stage-select] HEADLINE stage={win_label} genome={winner} (union rank over "
	      f"{len(scored)} candidates = top-{_TOP_K} of every stage, on {len(VAL_SEEDS)} val "
	      f"seeds; NEVER on the test seeds)")
	# The headline triple must describe the genome that was SELECTED. When that is
	# pop[0] the stage's own report block already holds it; when the ranking picked a
	# runner-up, score THAT genome on the test seeds rather than quoting pop[0]'s
	# numbers under its name (one genome x test seeds — cheap, and the alternative
	# is a mislabelled published result).
	wh = stage_holdouts.get(win_label.upper())
	# `wh is None` covers --recalc-headline, where the per-stage report blocks are
	# not re-derived: score the selected genome rather than print no triple at all.
	if winner in cand_meta and (wh is None
	                            or (not winner.endswith("#0") and winner != win_label)):
		_lbl, _spec, _g = cand_meta[winner]
		# No catch (13/10/2026): on failure this used to print pop[0]'s triple as the
		# headline — a published number for a genome that was NOT selected — and it
		# swallowed _maybe_holdout's deliberate HoldoutScoringError. Fail the run.
		wh = _maybe_holdout(args, ec, _spec,
		                    SimpleNamespace(best_genome=_g, final_population=None),
		                    seeds, label=f"HEADLINE-{winner}")
	if wh is not None:
		# 15/08/2026: pos= belongs HERE too. Every other held-out surface carries it
		# (RESULT line, per-stage multi-seed block, rival rows), but the headline —
		# the one row that gets pasted into a table — printed the triple alone, so a
		# reader could not tell whether the selected genome held position or drifted.
		# When the ranking picks a runner-up, `wh` is that genome's own score, so the
		# position number belongs to the same genome as the triple.
		# The full row, from the one _HELDOUT_ROW declaration. This is THE line an
		# analysis reads to rank arms by a fitness formula, so a metric missing here
		# is a weight that silently cannot be applied — jerk is 20% of C10.
		print(f"  [stage-select] HEADLINE held-out: stable={wh.acc * 100:.1f}% "
		      f"err={wh.mean_attitude_error_deg:.2f}°{_heldout_row_str(wh)}")
	headline.report = wh     # the published row of the PICKED genome (--recalc-headline reads it)
	return headline


def _val_hold_terms_by_spec(args, ec: EpisodeConfig, cand: list, val_seeds, train_seed: int) -> dict:
	"""CTRL-163: the --select-hold VAL hold read of the stage-select candidates [(key, label, spec, genome)],
	batched per stage spec through _val_hold_terms_batched (a GRID and a NEURONS candidate never share a
	scorer call). Returns {key: hold_value} in candidate order. Replaces the per-candidate read (CTRL-151,
	one _holdout_report per candidate per unit — it also re-flew the PID rivals and refit the thresholds every
	call): the same evaluator construction, thresholds and fold state, so every value is the solo read's."""
	out: dict = {}
	for spec, members in _group_by_spec(cand):
		out.update(_val_hold_terms_batched(args, ec, spec, members, val_seeds, train_seed))
	return {key: out[key] for key, _l, _s, _g in cand}


def _group_by_spec(cand: list) -> list:
	"""[(spec, [(key, genome), ...])] of stage-select candidates [(key, label, spec, genome)], grouped by stage
	spec (identity) in first-seen order: a batched read never mixes two stages' specs in one evaluator."""
	groups: dict = {}
	for key, _label, spec, genome in cand:
		groups.setdefault(id(spec), (spec, []))[1].append((key, genome))
	return list(groups.values())


def _val_track_screen(args, val_ecs: list, spec, members: list, val_seeds, train_seed: int, thr_of) -> tuple:
	"""CTRL-162 --select-screen: the VAL TRACKING read of MANY carried genomes (one stage spec), batched — per
	(VAL unit, period), unit-major like the per-candidate read, ONE evaluator per HOLD_BATCH chunk (the same
	construction as _holdout_report: thr_of(spec, vec) = its train-seed fit, the same seed / config / fold state)
	scores the chunk in one scorer call; metrics come back per genome and the per-episode rows are split back
	by batch index (evaluator.episode_rows_by_genome). Returns ({key: [Metrics per unit]}, {key: [rows]})."""
	from wnn.control.hold_select import HOLD_BATCH
	per_seed: dict = {k: [] for k, _g in members}
	rows: dict = {k: [] for k, _g in members}
	for vs, (t_sfx, vec) in itertools.product(val_seeds, val_ecs):
		for i in range(0, len(members), HOLD_BATCH):
			chunk = members[i:i + HOLD_BATCH]
			ms, rw = _screen_call(args, vec, spec, [g for _k, g in chunk], vs, thr_of(spec, vec))
			for j, (k, _g) in enumerate(chunk):
				per_seed[k].append(ms[j])
				rows[k].extend(rw.get(j, []))
		print(f"  [stage-select] batched VAL screen, unit {vs}{t_sfx}: {len(members)} genomes in "
		      f"{(len(members) + HOLD_BATCH - 1) // HOLD_BATCH} scorer call(s)", flush=True)
	return per_seed, rows


def _screen_call(args, vec: EpisodeConfig, spec, genomes: list, vs: int, thresholds) -> tuple:
	"""One batched VAL tracking scorer call: (metrics per genome, {batch index: per-episode rows})."""
	from wnn.control.cancel_state import raise_if_interrupted
	rep_eps = getattr(args, "test_episodes", None) or args.eval_episodes
	ev = ControllerEvaluator(spec, num_eval_episodes=rep_eps, seed=vs, episode_config=vec, thresholds=thresholds,
	                         rg_config=_rg_config(args, vec, vs), max_train_workers=args.train_workers,
	                         num_eval_folds=getattr(args, "num_eval_folds", 5))
	ev.episode_rows_by_genome = {} if select_tail_mode(args) != "off" else None
	ev.score_mid_window = mid_armed_from_args(args)
	try:
		ms = ev.score_genomes(genomes)
	except HoldoutScoringError:
		raise
	except Exception as e:
		raise HoldoutScoringError(f"stage-select batched VAL screen, val seed {vs}: {e}") from e
	raise_if_interrupted(f"batched VAL screen on seed {vs}")
	return ms, ev.episode_rows_by_genome or {}


def _read_repr(metrics, tail) -> str:
	"""A bit-exact fingerprint of one candidate's VAL values (repr round-trips floats; nan == nan here)."""
	return repr((sorted(vars(metrics).items()), tail))


def _screen_tag(screen_state, key: str) -> str:
	"""The stage-table tag of a --select-screen member: screen values only, or full read ==/!= its screen."""
	if screen_state is None:
		return ""
	if key in screen_state[2]:
		return " [screen]"
	agree = screen_state[3]
	return (" [=]" if agree[key] else " [!=]") if key in agree else ""


def _val_hold_term(args, ec: EpisodeConfig, spec, genome, val_seeds, train_seed: int, key: str) -> tuple:
	"""CTRL-151 --select-hold: ONE candidate's HOLD term over the VAL units (never a test unit), flown solo:
	each unit flies the hold read (hold_select.val_hold_episode_config = the zero reference table, 10 s) and
	the Rust scorer hands back every episode's 1-10 Hz steady tilt wobble; pooled over all units.
	Returns hold_select.hold_value: (n_diverged, mean wobble deg). Fails fast like the tracking read.
	Since CTRL-163 stage-select flies the batched read (_val_hold_terms_by_spec); this solo read stays as the
	parity REFERENCE the batched one is checked against (control_bench.probes.val_candidates --solo-check)."""
	if getattr(genome, "cells", None) is None and getattr(ec, "geometry", None) is None:
		# The tracking read before it stamped the train-seed cells on an arch-only candidate; training here
		# would train on the 10 s HOLD read instead of the run's episodes. Never silently.
		raise HoldoutScoringError(f"stage-select {key}: the val hold read needs the candidate's train-seed cells "
		                          "(the val tracking read stamps an arch-only candidate first)")
	hec = val_hold_episode_config(ec)
	pool: list = []
	for vs in val_seeds:
		sink = new_wobble_sink(args)
		try:
			_holdout_report(args, hec, spec, genome, None, vs, train_seed,
			                stage_label=f"{key}-VALHOLD{vs}", wobble_sink=sink, threshold_ec=ec)
		except HoldoutScoringError:
			raise
		except Exception as e:
			print(f"  [stage-select] {key}: val hold seed {vs} failed ({e})")
			raise HoldoutScoringError(f"stage-select {key}: val hold seed {vs} failed: {e}") from e
		pool.extend(sink)
	return hold_value(pool, key)


def _val_hold_terms_batched(args, ec: EpisodeConfig, spec, members: list, val_seeds, train_seed: int) -> dict:
	"""CTRL-159 A2: the VAL hold read of MANY carried genomes, batched — per VAL unit ONE evaluator (the same
	construction as _holdout_report: train-seed thresholds fit on the RUN's config, the 10 s hold config, the
	same fold state) scores the members HOLD_BATCH at a time in one scorer call, and the per-genome wobble
	export is split back per member. `members` = [(key, genome)], every genome carrying its cells. Returns
	{key: hold_value} — each member's values are the ones its own _val_hold_term read would produce (the
	scorer rollout is per genome; ctrl159_batched_wobble_tests.rs pins batch-composition invariance)."""
	from wnn.control.hold_select import HOLD_BATCH
	bare = [k for k, g in members if getattr(g, "cells", None) is None]
	if bare and getattr(ec, "geometry", None) is None:
		raise HoldoutScoringError(f"batched hold read: {bare} carry no train-seed cells (tracking-read them first)")
	hec = val_hold_episode_config(ec)
	rep_eps = getattr(args, "test_episodes", None) or args.eval_episodes
	pools: dict = {k: [] for k, _g in members}
	# use_score=True ⇒ the TRAIN-seed fit on the RUN's config: one value for every unit (the per-candidate read
	# refits the same thing per call). Deterministic, so fitting it once changes no address.
	thresholds = _test_thresholds(args, ec, spec, val_seeds[0], train_seed, use_score=True)
	for vs in val_seeds:
		for i in range(0, len(members), HOLD_BATCH):
			chunk = members[i:i + HOLD_BATCH]
			ev = ControllerEvaluator(spec, num_eval_episodes=rep_eps, seed=vs, episode_config=hec,
			                         thresholds=thresholds, rg_config=_rg_config(args, hec, vs),
			                         max_train_workers=args.train_workers,
			                         num_eval_folds=getattr(args, "num_eval_folds", 5))
			ev.tilt_wobble_by_genome = {}
			ev.score_mid_window = mid_armed_from_args(args)
			try:
				ev.score_genomes([g for _k, g in chunk])
			except HoldoutScoringError:
				raise
			except Exception as e:
				raise HoldoutScoringError(f"stage-select batched hold read, val seed {vs}: {e}") from e
			from wnn.control.cancel_state import raise_if_interrupted
			raise_if_interrupted(f"batched hold read on seed {vs}")
			for j, (k, _g) in enumerate(chunk):
				pools[k].extend(ev.tilt_wobble_by_genome.get(j, []))
		print(f"  [stage-select] batched VAL hold read, unit {vs}: {len(members)} genomes in "
		      f"{(len(members) + HOLD_BATCH - 1) // HOLD_BATCH} scorer call(s)", flush=True)
	return {k: hold_value(pools[k], k) for k, _g in members}


def _stage_select_calculator(args):
	"""The stage-select union-ranking calculator. Default: the run's own weights under
	_select_aggregation. --refine-select (CTRL-58): the refinement calculator WITHOUT
	its tail column — the tail enters once, as rank(p99) through --select-tail p99."""
	cfg = refine_config_from_args(args)
	if cfg is not None and cfg.select:
		from wnn.control.refine_fitness import build_refine_calculator
		return build_refine_calculator(cfg, args, with_tail=False)
	from wnn.ram.fitness import FitnessCalculatorControllerHarmonic
	return FitnessCalculatorControllerHarmonic(
		weight_err_sq=args.fit_weight_err_sq, weight_stable=args.fit_weight_stable,
		weight_jerk=args.fit_weight_jerk, weight_mono=args.fit_weight_mono,
		weight_steady=getattr(args, "fit_weight_steady", 0.0),
		weight_effort=getattr(args, "fit_weight_effort", 0.0),
		weight_alt=getattr(args, "fit_weight_alt", 0.0),
		weight_pos=getattr(args, "fit_weight_pos", 0.0),
		aggregation=_select_aggregation(args),
		zrank_clamp=getattr(args, "zrank_clamp", 3.0),
		zrank_mad_floor=getattr(args, "zrank_mad_floor", False),
		zrank_pos_floor=zrank_pos_floor_from_args(args),  # CTRL-48: stage-select too
		pos_metric=fit_pos_metric_from_args(args),         # CTRL-48 block 10b: stage-select too
		gate_stable_min=_gate_args(args)[0],
		gate_err_max=_gate_args(args)[1])


def _headline_pick(stage_entries, winner: str, cand_meta: dict):
	"""The selected genome as --save-winner must write it (09/11/2026).

	Returns SimpleNamespace(label, key, spec, genome, population): `population` is the
	headline STAGE's carried population re-ordered so the headline genome is pop[0] —
	every consumer reads either best_genome or pop[0] (ensemble_teachers.load_winner),
	so both must name the published genome. The population is the headline stage's own
	(its spec), never MEMORY's, so a NEURONS headline is not saved under a foreign spec."""
	from types import SimpleNamespace
	label, spec, genome = cand_meta[winner]
	stage_pop = []
	for lbl, _spec, res in stage_entries:
		if lbl == label and res is not None:
			stage_pop = list(getattr(res, "final_population", None) or [])
			break
	population = [genome] + [g for g in stage_pop if g is not genome]
	return SimpleNamespace(label=label, key=winner, spec=spec, genome=genome, population=population)


def _train_arch_only(args, ec: EpisodeConfig, spec, genomes: list, train_seed: int, thresholds,
                     solo_seeds: bool = False) -> None:
	"""Train `genomes` IN PLACE on the TRAIN seed the way the held-out trains an arch-only
	winner: --test-episodes per fold, K=num_eval_folds accumulate, write-back, under the
	train-seed thresholds the scorer then reads with.

	solo_seeds=False is `_holdout_report`'s batch: genome i trains on the legacy
	positional seeds (train*100 + i*K). solo_seeds=True gives EVERY genome the seeds of
	a one-genome batch (train*100 + k) — what stage-select / --recalc-headline produce
	when they retrain ONE arch-only candidate — so a checkpoint-materialized entry holds
	the cells those paths would compute for it (CTRL-56)."""
	rep_eps = getattr(args, "test_episodes", None) or args.eval_episodes
	train_ev = ControllerEvaluator(spec, num_eval_episodes=rep_eps, seed=train_seed,
	                               episode_config=ec, thresholds=thresholds,
	                               rg_config=_rg_config(args, ec, train_seed),
	                               max_train_workers=args.train_workers,
	                               num_eval_folds=getattr(args, "num_eval_folds", 5))
	train_ev._evaluate_core(genomes, write_back=True,
	                        _global_idx=[0] * len(genomes) if solo_seeds else None)


def _scoreable_population(pop: list, ec: EpisodeConfig, stage_label: str) -> list:
	"""pop[0] plus every later member that carries cells. Residual mode (ec.geometry)
	scores empty memories by design (empty = neutral), so it keeps everyone."""
	if getattr(ec, "geometry", None) is not None:
		return pop
	keep = pop[:1] + [g for g in pop[1:] if getattr(g, "cells", None) is not None]
	if len(keep) < len(pop):
		print(f"  [held-out] {stage_label}: {len(pop) - len(keep)} arch-only member(s) of the "
		      f"descriptive sample left out (no trained cells — scoring them would score an "
		      f"EMPTY controller; CTRL-56)")
	return keep


def _materialize_arch_only_cells(args, ec: EpisodeConfig, spec, population: list,
                                 train_seed: int) -> tuple:
	"""(population', idx): population' = `population` with every arch-only entry replaced
	by a TRAINED COPY (solo seeds, see _train_arch_only); idx = the replaced indices.

	For the stage-0 checkpoint (CTRL-56). The live genomes are NOT touched: the NEURONS
	stage seeds from them, and which of them carry cells is part of the run as flown.
	Trains in chunks of --holdout-pop-sample (the batch the held-out already trains).
	Thresholds: the train-seed fit (_test_thresholds use_score=True ignores the test seed)."""
	import copy
	from wnn.control.ckpt_cells import arch_only_indices
	idx = arch_only_indices(population)
	if not idx:
		return list(population), []
	thresholds = _test_thresholds(args, ec, spec, train_seed, train_seed, use_score=True)
	copies = {i: copy.copy(population[i]) for i in idx}
	chunk = max(1, int(getattr(args, "holdout_pop_sample", 8) or 8))
	t0 = time.time()
	for s in range(0, len(idx), chunk):
		_train_arch_only(args, ec, spec, [copies[i] for i in idx[s:s + chunk]], train_seed,
		                 thresholds, solo_seeds=True)
	from wnn.control.cancel_state import raise_if_interrupted
	raise_if_interrupted("stage-0 checkpoint cell materialization")
	print(f"[ckpt-cells] GRID checkpoint: trained {len(idx)} arch-only entr"
	      f"{'y' if len(idx) == 1 else 'ies'} on the train seed for the checkpoint only "
	      f"({time.time() - t0:.0f}s; live population unchanged; CTRL-56)", flush=True)
	return [copies.get(i, g) for i, g in enumerate(population)], idx


def _holdout_report(args, ec: EpisodeConfig, spec, best_genome, final_population,
                    test_seed: int, train_seed: int, stage_label: str = "final",
                    episode_sink: list | None = None, wobble_sink: list | None = None,
                    threshold_ec: EpisodeConfig | None = None, with_rivals: bool = True, thresholds=None):
	"""TRUE held-out — REPORT ONLY. Re-eval the whole final population on a FRESH
	test_seed for DESCRIPTIVE statistics. The held-out is NEVER used to select a
	genome or feed any phase — selecting on it would leak val into the population
	(overfitting to the held-out draw). The reported RESULT is the during-search
	winner (selected on train/val) measured ONCE here; pop mean±std is context only.

	The per-stage/per-gen metric is K-fold on the TRAIN seed (the GA's OPTIMISTIC
	selection metric — doesn't reproduce, see project_controller_eval_variance), so
	this fresh-seed measurement of the chosen winner is the honest paper number.

	`episode_sink` (--select-tail, stage-select VAL draws only): armed on the SCORING
	evaluator, it collects the GPU scorer's per-episode rows; None = the unchanged call.
	`wobble_sink` (--select-hold, the stage-select VAL HOLD read only): armed on the SCORING evaluator,
	it collects genome 0's per-episode 1-10 Hz tilt wobble (rad); None = the unchanged call.
	`threshold_ec` (the same hold read): the episode config the address thresholds are fit on — the RUN's,
	so a read flown at another horizon reads the memory at the addresses it was written to. None = `ec`.
	`with_rivals` / `thresholds` (CTRL-162, --select-screen's stage-select VAL reads only): False skips the
	genome-independent PID / C2 / C4 rival rows (printed, never ranked); `thresholds` = the caller's ONE fit of
	exactly the set computed below (train seed, the same calibration config), so it is not refit per call."""
	import statistics
	if test_seed == train_seed:
		print(f"  [test-seed] WARNING: test_seed == train_seed ({train_seed}) — NOT a held-out.")
	# The scorer's thresholds are the TRAIN-seed fit in BOTH branches below (14/09/2026):
	# a winner that carries cells had them written under train-seed thresholds during
	# the search, and an arch-only winner has them written under train-seed thresholds
	# by `train_ev` right below — either way `ev` reads a memory that was written under
	# the train-seed address function. From 15/07 to 14/09 this line passed
	# use_score=False for the arch-only case, so `ev` was built on the REPORT-seed fit
	# while `train_ev` wrote the cells under the train-seed fit — the misalignment
	# `_test_thresholds` describes, on every arch-only stage's FIRST test seed only
	# (from the second seed on, the genome carried the written-back cells and took the
	# score-only path). Measured on s31337003_bd GRID#0, test seed 99990101:
	# 80.0%/4.24° misaligned vs 87.0%/2.02° aligned (scripts/probe_episode_failures.py);
	# across 40 b24 n256 runs the first-seed GRID row sat 4.3 pp / 1.4° below the
	# other four. The K=1 undertraining fix (0ab05a35) introduced it by replacing
	# evaluate_batch — which trains and scores under ONE threshold set — with a
	# train-then-score pair that used two.
	if thresholds is None:
		thresholds = _test_thresholds(args, ec if threshold_ec is None else threshold_ec, spec, test_seed, train_seed,
		                              use_score=True)
	# Held-out episode count decoupled from the GA's --eval-episodes (10/06/2026):
	# the search eval runs every generation (cost ∝ episodes), but the held-out is
	# scored ONCE per stage — so it can afford many more episodes to de-quantize
	# the reported stable% (8 eps = 12.5pp steps; 50 eps = 2pp).
	rep_eps = getattr(args, "test_episodes", None) or args.eval_episodes
	ev = ControllerEvaluator(spec, num_eval_episodes=rep_eps,
	                         seed=test_seed, episode_config=ec, thresholds=thresholds,
	                         rg_config=_rg_config(args, ec, test_seed),
	                         max_train_workers=args.train_workers,
	                         num_eval_folds=getattr(args, "num_eval_folds", 5))  # K=1 is NEVER an option
	ev.per_episode_sink = episode_sink
	ev.tilt_wobble_sink = wobble_sink                # CTRL-151: the VAL hold read only
	ev.score_mid_window = mid_armed_from_args(args)  # ABI 60: the mid column on the report row
	pop = list(final_population) if final_population else [best_genome]
	# A (13/06): the held-out RESULT is pop[0] (the during-search winner); the
	# rest are scored ONLY for a descriptive population stat that is explicitly
	# NOT selected (leak-guard). Scoring the whole population is ~Nx waste at the
	# big report-episode count, so cap to the winner + a deterministic sample.
	# --holdout-pop-sample 0 restores full-population descriptive stats.
	ho_sample = getattr(args, "holdout_pop_sample", 8)
	if ho_sample and ho_sample > 0 and len(pop) > ho_sample:
		import random
		rng = random.Random(test_seed)
		pop = [pop[0]] + rng.sample(pop[1:], ho_sample - 1)  # winner FIRST (= RESULT)
	# MEMORY-stage / Lamarckian winners carry cells → score-only on the fresh seed (a
	# TRUE held-out: the cells were trained on train_seed during the search). Residual
	# mode (ec.geometry): ALWAYS score-only (no DAGGER; empty = neutral).
	use_score = (getattr(best_genome, "cells", None) is not None
	             or getattr(ec, "geometry", None) is not None)
	if use_score:
		# CTRL-56: the GRID's 2nd..Nth test seed lands here with a NEW descriptive sample,
		# whose members the first seed never trained — they used to be scored as EMPTY
		# controllers (Y s1 GRID line: 37.5±48.4% vs 100.0±0.0% on the first seed).
		pop = _scoreable_population(pop, ec, stage_label)
		metrics = ev.score_genomes(pop)
	else:
		# Arch-only winner (e.g. a raw grid winner — no cells). Do NOT retrain on the
		# test seed (train==test, not a held-out) and NEVER at K=1: the ctor default
		# num_eval_folds=1 badly undertrains → the controller diverges (measured TERNARY
		# grid winner 90%→8% stable / 24.7°, a pure K=1 artifact — 15/07/2026). Instead
		# train on the TRAIN seed EXACTLY as the search did (K=num_eval_folds accumulate),
		# THEN score those cells on the fresh test seed → train-on-A → score-on-B.
		# Same fit as `thresholds` above (train seed, same calibration ec) — ONE threshold
		# set for the write and the read, which is the whole point.
		for _g in pop:
			_g.cells = None
		_train_arch_only(args, ec, spec, pop, train_seed, thresholds)  # stamp train-seed cells
		metrics = ev.score_genomes(pop)                 # held-out: score on test seed, no retrain
	# A score taken after a SIGTERM is a cancelled evaluation (zeros / sentinels),
	# never a measurement: do not print it, return it, or let stage-select rank it.
	from wnn.control.cancel_state import raise_if_interrupted
	raise_if_interrupted(f"held-out [{stage_label}] on seed {test_seed}")
	stables = [m.acc * 100 for m in metrics]
	errs = [m.mean_attitude_error_deg for m in metrics]
	ds = metrics[0]            # final_population[0] = the during-search winner = THE RESULT
	pop_max = max(stables)     # descriptive only — NOT selected (would leak)
	pid_rows = (_pid_baseline(ec, rep_eps, test_seed, getattr(args, "num_eval_folds", 5),
	                          ctbr_hold=_ctbr_rival_hold(args)) if with_rivals else [])
	def _ms(xs):
		return (statistics.mean(xs), statistics.pstdev(xs) if len(xs) > 1 else 0.0)
	ms_s, ms_e = _ms(stables), _ms(errs)
	bar = "=" * 72
	print(f"\n{bar}\n  HELD-OUT REPORT [{stage_label}] (report-only) — population ({len(pop)} genomes) on "
	      f"FRESH seed {test_seed}, train/select seed {train_seed}\n{bar}")
	# Steadiness (Luiz 08/07): steady-state error + monotonicity violations are
	# computed by the eval + weighted in the fitness — surface them here too.
	# Every metric of _HELDOUT_ROW that this scorer produced — see the note on that
	# declaration for why this is no longer a hand-written list per site.
	print(f"  RESULT — during-search winner (held-out):  stable={ds.acc*100:.1f}%  "
	      f"err={ds.mean_attitude_error_deg:.2f}°{_heldout_row_str(ds)}  reward={ds.fitness:.2f}")
	print(f"  population (held-out, descriptive):        stable={ms_s[0]:.1f}±{ms_s[1]:.1f}%  "
	      f"err={ms_e[0]:.2f}±{ms_e[1]:.2f}°   (pop max stable={pop_max:.1f}% — NOT selected, would leak)")
	if with_rivals:
		_print_baseline_rows(pid_rows)
	print(bar)
	return ds


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def _save_stage_checkpoint(args, stage_num: int, stage_name: str,
                            spec: ControllerSpec, res, metrics,
                            cells_materialized_idx: list | None = None) -> None:
	"""Per-stage checkpoint: pickle the stage's winner + final population if
	--save-stage-checkpoints DIR is set. Lets a future reboot resume from the
	last finished stage instead of restarting from scratch (added 30/05/2026
	after Plan A v1 lost ~5.5h in an OOM-triggered reboot mid-Stage-3).

	Called for stage_num 0 (GRID, from _run_one) and 1-4 (from
	ControllerOrchestrator.run_phase), so the checkpoint pool covers EVERY stage
	a run produces a winner for — that is what makes cross-stage member analysis
	(e.g. scoring grid/neurons/memory winners against each other) possible
	without re-flying the cohort.

	No-op when --save-stage-checkpoints unset, so existing runs are unaffected."""
	if not getattr(args, "save_stage_checkpoints", None):
		return
	if res is None or res.best_genome is None:
		return
	# Last line of defence (15/10/2026): a stage-final checkpoint CLAIMS the stage
	# finished — the resume picker and --resume-mode next both trust it. Never
	# write one once a shutdown signal has arrived.
	from wnn.control.cancel_state import raise_if_interrupted
	raise_if_interrupted(f"stage-final checkpoint stage{stage_num}_{stage_name.lower()} NOT written")
	out_dir = Path(args.save_stage_checkpoints)
	out_dir.mkdir(parents=True, exist_ok=True)
	path = out_dir / f"stage{stage_num}_{stage_name.lower()}.pkl"
	# Stage identity is stamped into the payload (self-identifying for --resume),
	# so there's no load-then-resave annotation — which used to re-read the whole
	# checkpoint (the 3-min/1.6GB hit pre-packing).
	#
	# SYNC since 11/08/2026 (was async). Async paid for its race-free snapshot by
	# eagerly encoding the WHOLE population on the main thread — a multi-GB
	# transient that landed at the exact moment the box is fullest, and is what
	# pushed avail under the watchdog floor and SIGKILLed the sn=8 run ONE SECOND
	# into writing its FINISHED NEURONS stage (stage1_neurons.yaml.gz.tmp.91742).
	# This call sits BETWEEN stages — sequential code, nothing mutates the
	# population while we write — so the snapshot bought nothing here, and the
	# sync path streams the encode one genome at a time (peak = 1 genome instead
	# of ~50). Cost: a few minutes of wall-clock once per stage, on the stage
	# boundary. (The in-stage crash manager went sync too, later the same day —
	# the sampler MEASURED its eager encode spiking +14 GB at a gen boundary; see
	# `_wire_cancel`.)
	from wnn.control.ckpt_cells import arch_only_indices
	_arch = arch_only_indices(res.final_population or [res.best_genome])
	if _arch:
		# Never silent (CTRL-56): loaders refuse these entries. The GRID path trains them
		# first (_materialize_arch_only_cells), so this fires only for a residual-mode run
		# (empty = neutral by design) or a GA stage that kept a cell-less child.
		print(f"[ckpt-cells] WARNING stage{stage_num}_{stage_name.lower()}: {len(_arch)} arch-only "
		      f"entr{'y' if len(_arch) == 1 else 'ies'} saved without cells {_arch[:12]} — "
		      f"score-only loaders will refuse them", flush=True)
	_save_winner(str(path), args, spec, res.best_genome, res.final_population, metrics,
	             stage_num=stage_num, stage_name=stage_name, async_save=False,
	             cells_materialized_idx=cells_materialized_idx)


def _run_one(args, ec: EpisodeConfig, seeds, resume_state: dict | None = None,
             tracker=None, stage_experiment_ids=None, stage_holdouts=None):
	"""One full phased run for a SeedSet. Returns the per-stage metrics + final
	best genome for the multi-run aggregator (when --runs>1).

	resume_state (added 31/05/2026): when set, skip earlier stages and start
	from the resume point. Schema mirrors the emergency-dump pickle plus a
	`resume_mode` field:
	  * "same" — continue the dumped stage from its population (most common)
	  * "next" — skip the dumped stage; warm-start the next stage from the
	            dumped best_genome
	Skipped stages get None placeholders in the result list.

	Dashboard hooks (all optional — the standalone CLI passes none, so behaviour
	is unchanged):
	  * tracker — an ExperimentTracker; attached to each GA stage's strategy so
	    the loop records per-generation iterations (incl. mean_attitude_error_deg).
	  * stage_experiment_ids — indexed [0=grid,1=neurons,2=bits,3=connections,
	    4=memory]; the per-stage experiment row the tracker writes under.
	  * stage_holdouts — an out-dict the caller pre-allocates; populated with the
	    per-stage held-out winner metric keyed by stage label (NEURONS/BITS/...).
	"""
	# Use the train seed for everything inside the run; the test/val seeds are
	# only for the final report (PID baseline + held-out reference).
	seed = seeds.train

	def _eid(stage_idx: int):
		"""Experiment id for a stage (or None when not running under a tracker)."""
		if stage_experiment_ids is None:
			return None
		try:
			return stage_experiment_ids[stage_idx]
		except (IndexError, KeyError, TypeError):
			return None

	# Arch stages to skip (--skip-stages bits,connections). A skipped stage leaves
	# the carried population + prev_best untouched, so they flow to the next stage.
	skip_stages = {s.strip().lower() for s in (getattr(args, "skip_stages", "") or "").split(",") if s.strip()}
	if getattr(args, "eval_mem_budget", None):
		_b = str(args.eval_mem_budget).strip().lower()
		try:
			_ok = _b == "auto" or float(_b) > 0
		except ValueError:
			_ok = False
		if not _ok:
			raise SystemExit(f"--eval-mem-budget must be 'auto' or a positive size in GB, got {args.eval_mem_budget!r}")
		# Read by ControllerEvaluator._eval_budget_bytes at every packing (same
		# env-override channel as WNN_CTRL_EVAL_BATCH).
		os.environ["WNN_CTRL_EVAL_BUDGET"] = str(args.eval_mem_budget)
	_unknown_skip = skip_stages - {"neurons", "bits", "connections", "memory"}
	if _unknown_skip:
		# A typo used to be dropped silently, exactly as `memory` was before 31/10/2026.
		raise SystemExit(f"--skip-stages: unknown stage(s) {sorted(_unknown_skip)} — "
		                 "valid: neurons, bits, connections, memory")
	if skip_stages >= {"neurons", "bits", "connections", "memory"}:
		raise SystemExit("--skip-stages skips every GA stage — nothing would run after the grid.")

	# Resume planning.
	resume_start_stage = 1
	resume_population  = None
	resume_spec        = None
	resume_warm_genome = None
	resume_mode        = "same"
	if resume_state is not None:
		# stage_num 0 is legitimate ("before Stage 1" — the --seed-winner
		# curriculum path forces it so mode='next' starts at Stage 1/NEURONS).
		# `or 1` would coerce a valid 0 to 1 (0 is falsy), so handle None explicitly.
		_sn = resume_state.get("stage_num")
		dumped_stage = int(_sn) if _sn is not None else 1
		resume_mode = (resume_state.get("resume_mode") or "same").lower()
		if resume_mode == "same":
			resume_start_stage = dumped_stage
			resume_population  = resume_state.get("population") or None
			resume_spec        = resume_state.get("spec")
			resume_warm_genome = resume_state.get("best_genome")
		elif resume_mode == "next":
			# dumped_stage 4 → 5 = PUBLISH-ONLY: every GA stage is finished (the lib
			# passes MEMORY's final checkpoint when the kill landed after it was
			# written — held-out / stage-select / winner save). It used to clamp to 4
			# and re-run the whole MEMORY stage. The reload below publishes it.
			resume_start_stage = dumped_stage + 1
			# Carry the FULL dumped population forward: one phase FEEDS the next —
			# the next stage continues evolving the previous stage's whole population,
			# NOT a rebuild from the single winner. best_genome/spec set the seed spec.
			resume_population  = resume_state.get("population") or None
			resume_warm_genome = resume_state.get("best_genome")
			resume_spec        = resume_state.get("spec")  # falls back to dumped spec
		else:
			raise ValueError(f"unknown resume_mode {resume_mode!r}; expected 'same' or 'next'")
		print(f"\n[resume] dumped stage={dumped_stage} mode={resume_mode!r} → starting at "
		      f"stage {resume_start_stage} (pop={len(resume_state.get('population') or [])} genomes)")
	# A RESUME (not a --seed-winner curriculum start, whose earlier stages never ran
	# in this run) must reproduce the uninterrupted run's stage-select pool and
	# per-stage report, so the stages finished by the killed attempt are reloaded
	# from their stage checkpoints. Resolved HERE, before any work, so a missing
	# checkpoint refuses the resume in seconds instead of after the resumed stage.
	# (13/10/2026: _tw20 s2 resumed at MEMORY and ranked 3 candidates, not 9.)
	if resume_state is not None:
		_refuse_refit_without_grid(args, "--resume / --seed-winner (the grid is skipped)")
	_completed = []
	if resume_state is not None and resume_state.get("resume_source") != "seed_winner":
		_completed = _resume_completed_stages(args, resume_state, resume_start_stage, skip_stages)
		if _completed:
			print(f"[resume] reloading finished stage(s) "
			      f"{[n.upper() for _sn, n, _p in _completed]} for stage-select + held-out")

	# Stage 0 — grid. Skipped on resume (only its winner_spec matters and the
	# resume's captured `spec` carries that forward).
	if resume_state is None:
		# STUDENT-STATE THRESHOLD REFIT (option A) rides inside _stage0_with_refit: the
		# ladder is fitted on teacher rollouts — a BETTER controller than the student —
		# so it under-covers the excursions the student actually makes. The trained grid
		# winner is rolled out, its states join the run's calibration (every later fit
		# site), and the grid is RE-RUN under the new ladder (the paper-critical
		# THRESHOLD MISALIGNMENT finding: every cell under the old ladder is stale).
		winner_spec, seed_pop0, m0, dt0, _thr = _stage0_with_refit(args, ec, seeds, seed)
		stage_results = [("Grid", winner_spec, m0, dt0, grid_point_count(args))]
		# GRID held-out (REPORT ONLY, same contract as every other stage). The grid
		# winner is what you would ship if you stopped before the GA, so it needs the
		# SAME test-seed measurement — without it the Grid row carried during-search
		# numbers while every later row carried held-out ones, and "does the GA earn
		# its ~7000s over a ~1500s grid?" could not even be asked.
		# `seed_population[0]` is documented (stage0_grid) as the fitness-best genome.
		from types import SimpleNamespace as _SNS
		grid_res = _SNS(best_genome=(seed_pop0[0] if seed_pop0 else None),
		                final_population=seed_pop0)
		grid_ho = _maybe_holdout(args, ec, winner_spec, grid_res, seeds, "GRID")
		if grid_ho is not None:
			# Keep it LOCALLY too: `stage_holdouts` is the flow_runner's out-dict and is
			# None on a standalone run, so guarding the store on it dropped GRID's triple
			# and the stage table printed "(no held-out)" for a stage it had just measured.
			if stage_holdouts is not None:
				stage_holdouts["GRID"] = grid_ho
			_grid_stage_entry = ("GRID", winner_spec, grid_res)
			_grid_holdout = grid_ho
		else:
			_grid_stage_entry = None
			_grid_holdout = None
		# Stage-0 checkpoint (added 08/08/2026). Stages 1-4 dump through the
		# orchestrator's _save_stage_checkpoint; Stage 0 runs BEFORE the orchestrator
		# and had no dump at all, so a cohort's checkpoint pool held NEURONS + MEMORY
		# members but no GRID ones — the "score stage winners from grid, neurons and
		# memory" follow-up was silently impossible without re-flying every run.
		#
		# DELIBERATELY AFTER _maybe_holdout, not before. A raw grid winner is
		# arch-only (cells=None) and an arch-only checkpoint cannot be scored — it is
		# resume-fodder, not a committee member. _holdout_report's arch-only branch
		# stamps train-seed cells INTO these same genome objects (K-fold accumulate)
		# before scoring them on the test seeds — but ONLY the ones it scores: pop[0]
		# plus the --holdout-pop-sample draw of the FIRST test seed (8 of 50). Until
		# CTRL-56 (17/11/2026) the other 42, GRID#2 among them in every run, were saved
		# arch-only and reloaded as EMPTY controllers in score-only tools. Now COPIES of
		# them are trained for the checkpoint (solo seeds = what stage-select computes
		# for a lone arch-only candidate); the live genomes stay as flown, because the
		# NEURONS stage seeds from them. Same with no test seed set (then all 50).
		# Caveat for anyone comparing it: those cells were trained with
		# --test-episodes, not --eval-episodes, so this is the grid winner as the
		# HELD-OUT measured it, not as the search saw it mid-selection.
		if getattr(args, "save_stage_checkpoints", None) and grid_res.final_population:
			_ck_pop, _ck_idx = _materialize_arch_only_cells(args, ec, winner_spec,
			                                                grid_res.final_population, seeds.train)
			_save_stage_checkpoint(args, 0, "grid", winner_spec,
			                       _SNS(best_genome=_ck_pop[0], final_population=_ck_pop), m0,
			                       cells_materialized_idx=_ck_idx)
		else:
			_save_stage_checkpoint(args, 0, "grid", winner_spec, grid_res, m0)
	else:
		seed_pop0 = None
		_grid_stage_entry = None   # resume skips the grid — nothing to score or publish
		_grid_holdout = None
		winner_spec = resume_spec
		if winner_spec is None:
			raise ValueError("resume_state missing both spec and best_genome — cannot determine winner_spec")
		stage_results = [("Grid (skipped on resume)", winner_spec, None, 0.0, 0)]

	# Finished stages of the killed attempt: their top-K rejoin the stage-select
	# pool and their held-out is re-published, in stage order, before the resumed
	# stage runs — the same place an uninterrupted run publishes them.
	_reloaded_entries, _reloaded_holdouts = [], {}
	for _lbl, _spec, _res, _ho in _reload_completed_stages(args, ec, seeds, resume_state, _completed):
		if _ho is not None:
			_reloaded_holdouts[_lbl] = _ho
		if _lbl == "GRID":
			# Fresh-run rule: GRID is a candidate only when its held-out was scored.
			if _ho is not None:
				_grid_stage_entry, _grid_holdout = (_lbl, _spec, _res), _ho
			continue
		_reloaded_entries.append((_lbl, _spec, _res))
	if stage_holdouts is not None:
		stage_holdouts.update(_reloaded_holdouts)

	# ---- Stages 1-4 via the shared PhasedOrchestrator ----------------------
	# The controller's phase sequencing lives ONCE in ControllerOrchestrator (on
	# the same PhasedOrchestrator skeleton IDS uses). The hand-rolled Stage 1-4
	# loop / carry / skip / spec-derivation / per-stage checkpoint+holdout that
	# used to be spelled out inline here now lives in orchestrator.run_phase.
	from wnn.control.controller_orchestrator import ControllerOrchestrator
	from wnn.ram.strategies.phased.carry import CarryState

	orch = ControllerOrchestrator(args, ec, seed, seeds, tracker,
	                              base_spec=winner_spec, skip_stages=skip_stages,
	                              eid_fn=_eid)
	# Seed the carry: the starting population + spec for the first stage that runs.
	#   fresh          → grid top-K pool + grid-winner spec
	#   resume "same"  → the dumped stage's population + spec (re-run that stage)
	#   resume "next"  → the dumped population carried forward + spec derived from
	#                    the dumped winner (the next stage continues the pool)
	if resume_state is None:
		start_spec, start_pop = winner_spec, seed_pop0
	elif resume_mode == "next" and resume_warm_genome is not None:
		start_spec, start_pop = _spec_from_best(resume_warm_genome, winner_spec), resume_population
	else:  # "same" — winner_spec IS resume_spec here (set in the resume block)
		start_spec, start_pop = winner_spec, resume_population
	carry = CarryState(genome=resume_warm_genome, population=start_pop,
	                   extra={"base": winner_spec, "spec": start_spec})
	# Resume slices the phase specs to start at resume_start_stage — the controller
	# owns its checkpoints (emergency dump + _save_stage_checkpoint), so we do NOT
	# use the base run_all resume_from (which reloads base per-phase checkpoints).
	specs = orch.phase_specs()[resume_start_stage - 1:]
	orch.run_all(specs, carry)

	# Fold the orchestrator's per-stage held-outs back into the caller's out-dict.
	if stage_holdouts is not None:
		stage_holdouts.update(orch.stage_holdouts)
	res4 = orch.best_result()
	if res4 is None and resume_start_stage > 4:
		# Publish-only resume: the MEMORY result IS the loaded final checkpoint (its
		# FULL population, for --save-winner — the reload kept only the top-K).
		from types import SimpleNamespace as _SNS
		res4 = _SNS(best_genome=resume_warm_genome, final_population=resume_population)

	# Publish every stage; headline the val-selected one (see _select_headline_stage).
	# Report-only for the search and the carry; --save-winner writes the pick (09/11/2026).
	_all_ho = dict(orch.stage_holdouts)
	if stage_holdouts is not None:
		_all_ho.update(stage_holdouts)
	if _grid_holdout is not None:
		_all_ho.setdefault("GRID", _grid_holdout)
	for _lbl, _ho in _reloaded_holdouts.items():
		_all_ho.setdefault(_lbl, _ho)
	# GRID + every stage the orchestrator actually ran. The stage list comes from
	# the orchestrator's own registry (see ControllerOrchestrator.stage_entries) —
	# naming stages here is what dropped BITS and CONNECTIONS from selection.
	# On a resume, the stages finished by the killed attempt (reloaded above) sit
	# between GRID and the orchestrator's stages: all < resume_start_stage, so the
	# concatenation keeps stage order.
	_entries = [e for e in [_grid_stage_entry] if e is not None]
	_entries.extend(_reloaded_entries)
	_entries.extend(orch.stage_entries())
	# NO catch here (13/10/2026). This used to be `except Exception: print("skipped")`,
	# which swallowed the HoldoutScoringError _select_headline_stage raises ON PURPOSE
	# (the 14/08 fail-fast rule) and any other defect: the run exited rc=0 with no
	# headline, the marker banked a hole, and nobody saw why. A failure here now
	# kills the run (rc!=0 -> controller_arm_lib R2: no marker, a human looks); every
	# stage checkpoint is already on disk, so --recalc-headline re-selects without a
	# re-fly. The one recoverable case — the union ranking itself failing — keeps its
	# own narrow fallback inside _select_headline_stage.
	headline = _select_headline_stage(args, ec, seeds, _entries, _all_ho) if _entries else None

	# PID baseline on the val seed (the held-out reference).
	pid_rows = _pid_baseline(ec, args.eval_episodes, seeds.val,
	                      getattr(args, "num_eval_folds", 5), ctbr_hold=_ctbr_rival_hold(args))

	# Assemble the ordered 5-row result [Grid, Neurons, Bits, Connections, Memory].
	# Stages the orchestrator ran (or skipped via --skip-stages) recorded their row;
	# resume-sliced-out stages (< resume_start_stage) get a None-metrics placeholder
	# so the final-summary + --save-winner ([-1] = Memory) degrade gracefully.
	_LABELS = {1: "Neurons", 2: "Bits", 3: "Connections", 4: "Memory"}
	for sn in (1, 2, 3, 4):
		stage_results.append(orch.row_for_stage(sn)
		                     or (_LABELS[sn], winner_spec, None, 0.0, 0))
	# final_population: memory-stage population, sorted by fitness. Used by
	# --save-winner so Plan B can warm-start its GA from Plan A's evolved pool.
	if res4 is None:
		return stage_results, None, None, pid_rows, headline
	return stage_results, res4.best_genome, res4.final_population, pid_rows, headline


def _winner_payload(stage_results, final_population, headline):
	"""(spec, genome, population, metrics, stage_label) for --save-winner.

	Until 09/11/2026 --save-winner wrote MEMORY's `best_genome` — the K-fold
	lucky-fold snapshot, which differs from pop[0] in most checkpoints — under
	MEMORY's spec, whatever the stage-select HEADLINE was. The file therefore named
	a genome no published row describes (CTRL-48 s1: headline NEURONS#2). It now
	writes the HEADLINE genome as best_genome AND pop[0]. A MEMORY headline keeps
	MEMORY's full population behind it (the Plan B warm-start pool); another stage
	saves its own carried top-K under its own spec. No headline (no stage could be
	scored on val) = the MEMORY fallback the log announces: pop[0], not best_genome."""
	mem_spec, mem_metrics = stage_results[-1][1], stage_results[-1][2]
	mem_pop = list(final_population or [])
	if headline is None:
		return mem_spec, (mem_pop[0] if mem_pop else None), mem_pop, mem_metrics, "MEMORY"
	src = mem_pop if headline.label == "MEMORY" and mem_pop else headline.population
	population = [headline.genome] + [g for g in src if g is not headline.genome]
	metrics = next((row[2] for row in stage_results
	                if str(row[0]).upper().startswith(headline.label)), None)
	return headline.spec, headline.genome, population, metrics, headline.key


def _save_published_winner(args, stage_results, final_population, headline) -> None:
	"""--save-winner: persist the genome the HEADLINE row reports (see _winner_payload)."""
	spec, genome, population, metrics, key = _winner_payload(stage_results, final_population, headline)
	if genome is None:
		print("\n[save-winner] no published genome to save (empty MEMORY population, no headline)")
		return
	print(f"\n[save-winner] best_genome = pop[0] = the published HEADLINE genome {key}")
	_save_winner(args.save_winner, args, spec, genome, population, metrics,
	             headline_key=key)


def _print_final_summary(args, stage_results, best_final, pid_rows, total_dt: float):
	"""Final report block: per-stage outcomes + baselines + reference numbers."""
	bar = "=" * 72
	print(f"\n{bar}\n  PHASED-GA RESULT (5 stages, target "
	      f"{args.neurons_gens+args.bits_gens+args.conns_gens+args.memory_gens} GA gens "
	      f"+ {grid_point_count(args)} grid)\n{bar}")
	# Stage rows.
	labels = ["Grid", "Neurons", "Bits", "Conns", "Memory"]
	target_gens = [None, args.neurons_gens, args.bits_gens, args.conns_gens, args.memory_gens]
	for (label, spec, m, dt, iters), target in zip(stage_results, target_gens):
		sn = spec.state_neurons
		b_s = spec.state_bits_per_neuron
		b_o = spec.output_bits_per_neuron
		if label == "Grid":
			print(f"  Stage 0 (Grid):    winner sn={sn} b={b_s} levels={spec.levels_per_motor}  "
			      f"steady={_steady_str(m)}  err={m.mean_attitude_error_deg:.2f}°  "
			      f"stable={m.acc*100:.1f}%  ({dt:.0f}s)")
		else:
			steady = "n/a" if m is None else _steady_str(m)
			err = "n/a" if m is None else f"{m.mean_attitude_error_deg:.2f}°"
			stab = "n/a" if m is None else f"{m.acc*100:.1f}%"
			gens_str = f"{iters}/{target}" if target else f"{iters}"
			print(f"  Stage   ({label:<11}): gen {gens_str:<10}  "
			      f"steady={steady:<8}  err={err:<8} stable={stab:<6} "
			      f"arch sn={sn} sb={b_s} ob={b_o} on={best_final.output_neurons if best_final else '?'}  ({dt:.0f}s)")

	# Final winner (= memory stage).
	final_label, final_spec, final_m, _, _ = stage_results[-1]
	print("  " + "─" * 60)
	if final_m is not None:
		print(f"  FINAL: err={final_m.mean_attitude_error_deg:.2f}°  "
		      f"stable={final_m.acc*100:.0f}%  reward={final_m.fitness:.2f}")
	# Baselines.
	# rows[0] is the RIVAL; the rest are informational (see _pid_baseline).
	for _i, _row in enumerate(pid_rows):
		# reward is None for the pool-seeded scorer (it returns stability/error/steady,
		# and a fabricated reward in a comparison row is worse than an absent one).
		_rw = _row.get("mean_reward")
		_tag = "" if _i == 0 else "   (informational)"
		print(f"  vs {_row.get('label', 'PID')}:  {_row['mean_attitude_error_deg']:.2f}° / "
		      f"{_row['stable_rate']*100:.0f}% / "
		      f"{'—' if _rw is None else format(_rw, '.2f')}{_tag}")
	print(f"  vs MLP:  9.66° / 26.7% / -59.17  (run_mlp_ga.py 3-way held-out baseline)")
	print(f"  vs prior ga_memory: 7.14° / 30% / -32.19  (frozen-arch baseline)")
	print(f"  vs C-mix-3:        13.69°  (mixed-GA partial result, killed at gen 599)")
	print(f"\n  Total wall time: {total_dt/60:.1f} min ({total_dt:.0f}s)")


def build_arg_parser() -> argparse.ArgumentParser:
	"""Build the phased-GA CLI parser. Factored out of main() so the dashboard
	flow_runner can obtain the full set of defaults via parse_args([]) and then
	override per-flow — keeping the CLI defaults the single source of truth."""
	ap = argparse.ArgumentParser()
	# Grid (Stage 0).
	ap.add_argument("--grid-state-neurons", type=int, nargs="+",
	                default=[8, 12, 16, 20, 24],
	                help="state_neurons axis for Stage 0 grid")
	ap.add_argument("--grid-bits", type=int, nargs="+",
	                default=[18, 24, 30, 36],
	                help="bits-per-neuron axis for Stage 0 grid")
	ap.add_argument("--grid-output-neurons", type=int, nargs="+", default=None,
	                help="output_neurons axis for Stage 0 grid (third axis). "
	                     "output_neurons = num_motors·levels_per_motor, so these ARE "
	                     "PWM decode resolutions: 64 96 128 = 16/24/32 levels on a quad. "
	                     "Each value must be a multiple of num_motors. Omitted (default) "
	                     "= one point at num_motors·--levels, i.e. today's behaviour.")
	ap.add_argument("--output-decode", choices=["cumulative", "antagonist"], default=None,
	                help="Output decode TOPOLOGY, independent of --memory-mode. Omitted "
	                     "(default) = the mode's historical choice, so every prior cohort "
	                     "reproduces: BINARY→antagonist, everything else→cumulative. "
	                     "'antagonist' splits each motor's levels into excitatory/inhibitory "
	                     "halves decoded 0.5+(ΣE−ΣI)/levels, which puts the untrained neutral "
	                     "at exactly 0.5 with symmetric authority — QUAD's cumulative neutral "
	                     "is 0.75, a 3:1 asymmetry around hover. 'cumulative' is refused for "
	                     "BINARY (its untrained bank would decode to the floor).")
	ap.add_argument("--input-window-k", type=int, default=4,
	                help="Timesteps of sensor history in the address window (default 4). "
	                     "Grows the input POOL linearly (k·num_features·bits_per_feature); "
	                     "the address space 2^(prefix+suffix) is UNCHANGED, so the cost is "
	                     "sampling coverage, not memory — pair a raise with more neurons.")
	ap.add_argument("--grid-top-k", type=int, default=15,
	                help="Seed Stage 1 from the top-K grid architectures (mixed shape, "
	                     "expanded to --pop), not the single winner. Ranked by the "
	                     "controller fitness calculator (not raw CE). Auto-clamps to the "
	                     "number of valid grid points. Default 15 (matches IDS).")
	ap.add_argument("--grid-min-suffix", type=int, default=4,
	                help="minimum sampled-input-bit suffix per neuron — pre-filter "
	                     "grid (sn, b) pairs to skip configurations where "
	                     "(b − 2·sn) < this value. Default 4 ensures each neuron has "
	                     "at least 4 input bits to sample patterns from, not just the "
	                     "forced QSR state prefix. Use 1 to allow any positive suffix.")
	ap.add_argument("--levels", type=int, default=16, help="PWM levels per motor (fixed dim)")
	# Delta-control: output decodes to a per-step PWM delta with a leaky accumulator
	# = a structural integrator (offloads PID's I-term out of the untrained state).
	# Banked 08/06/2026: +5pp stability vs the old hardcoded False. PARTIAL fix.
	ap.add_argument("--delta-control", action=argparse.BooleanOptionalAction, default=True,
	                help="Output decodes to a leaky-accumulator PWM delta (structural integrator). Default ON. "
	                     "Ignored under --output-mode ctbr, whose decode is ABSOLUTE unless --ctbr-delta-law.")
	ap.add_argument("--delta-leak", type=float, default=0.95,
	                help="Leak on the delta accumulator (1.0=pure integrator/can run away; <1.0 bounds offset). Default 0.95.")
	# L3 (07/08/2026). delta_max was a ControllerSpec field the CLI never passed, so it
	# was UNREACHABLE from a run — not merely unsearched. Together with --delta-leak it
	# sets the smallest sustainable throttle offset, (delta_max/8)/(1-delta_leak), which
	# is 0.25 pwm at the defaults: the actuation-resolution candidate for the hold floor.
	# See docs/hold_floor_levers_spec.md section L3.
	ap.add_argument("--delta-max", type=float, default=0.1,
	                help="Largest single PWM delta the output alphabet can emit; the "
	                     "alphabet step is delta_max/8. With --delta-leak it sets the "
	                     "smallest sustainable offset (delta_max/8)/(1-delta_leak) — "
	                     "0.25 pwm at the defaults. Default 0.1.")
	# L4 — magnitude-priority output writes (07/08/2026). BINARY is last-writer-
	# wins; the legacy backward walk hands contested cells to the window's
	# EARLIEST record, arbitrary w.r.t. error magnitude. Rust trainer, sn=0 only.
	ap.add_argument("--yaw-trim-ff", action="store_true",
	                help="ABI 58 (Luiz 17/11/2026): yaw-rate FEED-FORWARD of the rate loop's unabsorbed trim: "
	                     "the CTBR yaw setpoint becomes clamp(bank + cT*cresid_z, +/-range_r), cT = K_I*L derived "
	                     "from the teacher's own gain row (cf21 n_o 10: -0.399 rad/s per unit cresid_z); the "
	                     "bank keeps its own value (the delta law's leak never bleeds the FF) and its DAgger "
	                     "label is recorded as sp_T - FF (it learns the remainder). Needs --output-mode ctbr "
	                     "and --obs-cascade-dhat-residual; refused with --obs-yaw-trim-err[-p]. Stacks on "
	                     "--delta-max-yaw. Off (default) = byte-identical. A new lineage.")
	ap.add_argument("--delta-max-yaw", type=float, default=None,
	                help="ABI 57 (Luiz 17/11/2026): delta_max for the YAW bank only (m = 3: r under "
	                     "--output-mode ctbr, tau_yaw under --decouple-outputs); every other bank keeps "
	                     "--delta-max. Changes the yaw bank's decode AND its DAgger label encoding (one "
	                     "alphabet). Needs the delta law (--ctbr-delta-law under ctbr). Unset (default) = "
	                     "--delta-max on every bank, byte-identical. A new lineage.")
	ap.add_argument("--obs-yaw-lead", action=argparse.BooleanOptionalAction, default=False,
	                help="ABI 64 (Luiz 26/11/2026, CTRL-80): add the yaw LEAD input yaw_lead = yaw_err - "
	                     "tau * gyro_z (1 feature, directly after the yaw-anchor pair): where the yaw error "
	                     "will be in tau seconds at the present rate — the time-to-go a (yaw_err code x "
	                     "gyro_z code) cell cannot give. A fixed linear combination of two inputs the "
	                     "student already reads (no observer, no plant model). It takes its OWN fixed "
	                     "centred ladder, +-0.40 / 0.80 / 1.35 / 2.25 deg; no other feature's ladder moves. "
	                     "Needs --obs-yaw-err and --bits-per-feature 8. Default OFF = byte-identical. "
	                     "A new lineage (the layout grows by one feature).")
	ap.add_argument("--obs-yaw-lead-tau", type=float, default=0.10,
	                help="CTRL-80: tau (s) of --obs-yaw-lead, in (0, 1]. Default 0.10 (the measured "
	                     "setpoint -> yaw-rate lag of the G+T base). Read only with --obs-yaw-lead.")
	ap.add_argument("--delta-leak-yaw", type=float, default=None,
	                help="ABI 63 (Luiz 25/11/2026, CTRL-74 lever L1): the output-accumulator leak of the "
	                     "YAW bank only (m = 3: r under --output-mode ctbr, tau_yaw under "
	                     "--decouple-outputs); every other bank keeps --delta-leak. Lets the WNN HOLD a "
	                     "yaw-rate trim instead of rebuilding it every action (e.g. 0.95 under a global "
	                     "0.7). Changes the yaw bank's decode AND its DAgger label baseline (one leak). "
	                     "Needs the delta law (--ctbr-delta-law under ctbr); in (0, 1]. Unset (default) = "
	                     "--delta-leak on every bank, byte-identical. A new lineage.")
	ap.add_argument("--write-priority-err", action="store_true",
	                help="L4 arm A: commit each BPTT window's records in ascending-|err| "
	                     "order so the HIGHEST-attitude-error record writes last and owns "
	                     "contested cells (default: earliest record wins, arbitrarily).")
	ap.add_argument("--write-err-floor", type=float, default=0.0,
	                help="L4 arm B: skip output commits for records with |attitude err| "
	                     "below this floor (degrees) — the near-hover mass cannot "
	                     "overwrite rare large corrections. 0 = off (default).")
	# H2 observation features (Sajus-inspired, attacks the 5° gap = perception/integral,
	# NOT authority per H1). num_features = 9 + tilt_p + tilt_i + 3·peraxis_p + 3·peraxis_i.
	ap.add_argument("--obs-tilt-p", action=argparse.BooleanOptionalAction, default=False,
	                help="H2: add tilt-to-vertical error feature (gravity ref, accel-only). Default OFF.")
	ap.add_argument("--obs-tilt-i", action=argparse.BooleanOptionalAction, default=False,
	                help="H2: add leaky-integral-of-tilt-error feature (the steady-state killer). Default OFF.")
	ap.add_argument("--obs-peraxis-p", action=argparse.BooleanOptionalAction, default=False,
	                help="H2: add per-axis roll/pitch/yaw error features (3). Default OFF.")
	ap.add_argument("--obs-peraxis-i", action=argparse.BooleanOptionalAction, default=False,
	                help="H2: add leaky-integral per-axis error features (3). Default OFF.")
	ap.add_argument("--obs-peraxis-yaw", action=argparse.BooleanOptionalAction, default=True,
	                help="Include yaw in per-axis features (default ON). --no-obs-peraxis-yaw drops "
	                     "yaw → roll+pitch only (gravity-observable; avoids drifting dead-reckoned-yaw poison).")
	ap.add_argument("--obs-pwm", action=argparse.BooleanOptionalAction, default=False,
	                help="Expose the throttle accumulator's deviation from its anchor (num_motors feats) as "
	                     "obs — the DIRECT fix for delta's hidden state (∫error was only a proxy). "
	                     "ABI 36: under motor lag (--motor-lag-s > 0, incl. the --translation airframe "
	                     "default) the feature IS the DELIVERED actuator — the student's first-order "
	                     "estimate u_a of what the rotors deliver, filtered from its own applied commands "
	                     "with the plant's T — minus the anchor, not the command (a memoryless student "
	                     "cannot recover u_a from the command; lag-aware teachers label on it). Lag off: "
	                     "the command, bit-identical to ABI 35. Provenance token obs_pwm=delivered|command|off. "
	                     "Default OFF.")
	ap.add_argument("--obs-yaw-err", action=argparse.BooleanOptionalAction, default=False,
	                help="Yaw-anchor (Phase A): add a CLEAN scalar yaw-error feature "
	                     "(target_yaw − anchored heading). yaw_heading is seeded to the episode's "
	                     "true initial yaw (from q0) + dt-integrated → absolute yaw ref. Default OFF.")
	ap.add_argument("--obs-yaw-err-i", action=argparse.BooleanOptionalAction, default=False,
	                help="Yaw-anchor: add the leaky integral of the yaw error (1 feature). Default OFF.")
	# --- SCOPE C STAGE 1 (13/08/2026): the vertical channel. All default OFF, so
	#     every pre-stage-1 recipe reproduces bit-identically.
	#     docs/scope_c_full_controller_spec.md
	ap.add_argument("--obs-collective-cmd", action=argparse.BooleanOptionalAction, default=False,
	                help="Stage 1: feed the controller the COMMANDED COLLECTIVE from the outer "
	                     "loop (1 feature). This is what makes the controller composable — any "
	                     "outer loop, including pybullet's DSLPID, can drive it. Default OFF.")
	ap.add_argument("--obs-alt-err", action=argparse.BooleanOptionalAction, default=False,
	                help="Stage 1: feed the controller its ALTITUDE ERROR (target − z, 1 feature). "
	                     "It cannot hold what it cannot see. Requires --translation. Default OFF.")
	ap.add_argument("--obs-vz", action=argparse.BooleanOptionalAction, default=False,
	                help="Stage 1: feed the controller its VERTICAL VELOCITY (1 feature) — the "
	                     "damping channel. Requires --translation. Default OFF.")
	ap.add_argument("--translation", action=argparse.BooleanOptionalAction, default=False,
	                help="Stage 1: integrate vertical translation in the sim "
	                     "(v̇z = (ΣT·cosθ)/m − g). Mass comes from the airframe and is a PLANT "
	                     "parameter — randomized, never a feature. Default OFF (bit-identical to "
	                     "every attitude-only result).")
	ap.add_argument("--calib-airframe", action=argparse.BooleanOptionalAction, default=False,
	                help="Fit the thermometer ladder on the AIRFRAME (and its firmware "
	                     "cascade) instead of the historical synthetic plant. Default OFF "
	                     "= every banked run reproduces. Adopting this is a LINEAGE BREAK "
	                     "(~85%% of addresses move) — see task #11's paired A/B.")
	ap.add_argument("--motor-lag-s", type=float, default=None,
	                help="AXIS F (multi-axis spec §3-F): first-order motor lag (Molchanov eq. 7) "
	                     "as the 2%% SETTLING TIME T in seconds, NOT the time constant "
	                     "(tau = T/4). ONE value for every plant step: DAgger training + per-round "
	                     "eval, both batch scorers, the classical baselines, the MEMORY-phase "
	                     "address recorder and the thermometer calibration. DEFAULT (ABI 35, "
	                     "item I): with --translation the AIRFRAME's measured lag "
	                     "(cf21_brushless 0.20, cf2x_firmware 0.26 — see AIRFRAME_MOTOR_LAG_S; "
	                     "other airframes must pass it); without --translation 0 = OFF. "
	                     "0 = explicit opt-out. Under an asymmetric airframe lag (x500_sitl) "
	                     "this is the SPIN-UP time; see --motor-lag-down-s.")
	ap.add_argument("--motor-lag-down-s", type=float, default=None,
	                help="CTRL-86 S1 (ABI 65): the motor lag's SPIN-DOWN 2%% settling time T_down "
	                     "(s); --motor-lag-s is then the spin-up time. Per motor per step the "
	                     "plant uses T_up when the command is above the filtered value, T_down "
	                     "otherwise. DEFAULT: the airframe's measured value when the lag itself "
	                     "is airframe-bound (x500_sitl 0.10 vs up 0.05, PX4 v1.16.0 gz "
	                     "timeConstantDown/Up x 4), else symmetric. Needs --translation and a "
	                     "lag > 0.")
	ap.add_argument("--pwm-min", type=float, default=None,
	                help="CTRL-86 S2 (ABI 65): the armed-idle floor of every motor command — the "
	                     "plant clamps to [pwm_min, 1] before the lag, so no controller (WNN or "
	                     "raw-pwm rival) commands a rotor below idle. DEFAULT under --translation: "
	                     "the airframe's value (x500_sitl 0.15 = SIM_GZ_EC_MIN 150 / "
	                     "SIM_GZ_EC_MAX 1000), else 0 = none (cf21). Needs --translation.")
	ap.add_argument("--bptt-device", choices=("cpu", "gpu"), default=None,
	                help="ABI 35: where the sn>0 EDRA-BPTT DAgger trainer walks — 'cpu' (rayon) "
	                     "or 'gpu' (the resident Metal walk, controller_bptt_walk; bit-identical "
	                     "to the CPU walk). Default: the wheel's BPTT_DEVICE_DEFAULT. Sets "
	                     "WNN_CONTROLLER_GPU_BPTT for the Rust trainer. sn=0 always trains on the "
	                     "CPU (direct write, nothing to solve). The IDS worker shares the GPU.")
	ap.add_argument("--no-motor-lag", action="store_true", default=False,
	                help="ABI 35: fly lag-free under --translation (same as --motor-lag-s 0) — "
	                     "axis F's lag-off arm.")
	# --- ABI 32 (31/10/2026, Luiz option A): the REAL-LIFE plant. Luiz: "we have
	# the rotor drag in real life; make it off only if we actually do not want
	# it" — so with --translation the specific-force IMU, rotor drag and the
	# estimator-fed attitude features are the DEFAULTS. ABI-31 reproductions:
	# pass --imu-inclinometer --no-rotor-drag (the estimator then defaults off).
	ap.add_argument("--imu-specific-force", action="store_true", default=None,
	                help="ABI 32: the accelerometer reads SPECIFIC FORCE (thrust + drag over "
	                     "mass, body frame) — what a free-flying IMU reads. DEFAULT with "
	                     "--translation; requires it. Mutually exclusive with --imu-inclinometer.")
	ap.add_argument("--imu-inclinometer", action="store_true", default=False,
	                help="ABI 32: LEGACY accelerometer = ideal inclinometer −g_body (every ABI "
	                     "<= 31 run). Use with --no-rotor-drag to reproduce an ABI-31 run.")
	ap.add_argument("--rotor-drag", type=float, default=None, metavar="K_D",
	                help="ABI 32: linear rotor-drag coefficient k_d (1/s): body-frame horizontal "
	                     "force −k_d·m·v_body_xy, translation only. Default with --translation: "
	                     f"{DEFAULT_ROTOR_DRAG} 1/s (see DEFAULT_ROTOR_DRAG for the source and "
	                     "its caveat). 0 = off. Requires --translation when > 0.")
	ap.add_argument("--no-rotor-drag", action="store_true", default=False,
	                help="ABI 32: turn rotor drag OFF (k_d = 0, the ABI <= 31 plant).")
	ap.add_argument("--obs-att-estimator", action=argparse.BooleanOptionalAction, default=None,
	                help="ABI 32: the WNN's attitude features (tilt / per-axis roll-pitch) read a "
	                     "Mahony estimate (kp 2.0, ki 0.1 — the rivals' estimator, warm-started "
	                     "from the episode's initial attitude like them) instead of the raw "
	                     "accelerometer. DEFAULT ON whenever the specific-force IMU is on (the "
	                     "accelerometer then carries no tilt); --no-obs-att-estimator with "
	                     "specific force is REFUSED unless --force-blind-attitude.")
	# CTRL-46 (ABI 46). Every default reproduces ABI 45 bit-identically.
	ap.add_argument("--write-rule", choices=list(CONTROLLER_WRITE_RULES), default="last",
	                help="CTRL-46: how the DAgger walk writes a cell (memory mode = what a cell IS). "
	                     "last = today's last-write-wins direct set (BINARY/TERNARY/PLN; QUAD keeps its "
	                     "nudge). vote = the IDS-56 min-share vote: every visit of a DAgger round adds "
	                     "+(1-θ) toward TRUE / -θ toward FALSE to a per-(neuron, address) tally, committed "
	                     "once per round (>0 TRUE, <0 FALSE, 0 untrained). Order-independent. "
	                     "BINARY/TERNARY/PLN only (QUAD refused: its nudge already tallies).")
	ap.add_argument("--vote-share", type=float, default=None, metavar="THETA",
	                help="CTRL-46: the vote's min-share θ in (0, 0.5] on the 1/100 grid (a cell commits "
	                     "TRUE iff its TRUE visits are not a clear minority, p_true > θ). Only with "
	                     "--write-rule vote; default (unset) = 0.5, the plain majority.")
	ap.add_argument("--dagger-label-attitude", choices=list(DAGGER_LABEL_ATTITUDES), default="true",
	                help="CTRL-46: the attitude the DAgger LABEL is built from. true = the simulator's "
	                     "quaternion (default, ABI 45). estimate = the student's own Mahony estimate (what "
	                     "it observes), so the label carries no estimator-bias term the student cannot "
	                     "see. Only the label: rival/scoring rows are untouched. Needs --obs-att-estimator; "
	                     "refuses --expert-drives.")
	ap.add_argument("--obs-att-bias-pred", action="store_true", default=False,
	                help="CTRL-46: +2 input features (roll, pitch) = the ONBOARD prediction of the Mahony "
	                     "estimator's specific-force bias: the filter's own linearised error dynamics "
	                     "(kp, ki) driven by the change of the horizontal velocity estimate, rotated into "
	                     "the body by the estimate's quaternion. Uses no simulator truth. Needs "
	                     "--obs-att-estimator and --obs-vel-xy. Default OFF.")
	ap.add_argument("--force-blind-attitude", action="store_true", default=False,
	                help="ABI 32: allow a specific-force run whose attitude features read the "
	                     "raw accelerometer (or that has none). Refused by default — it flies a "
	                     "controller that cannot see its own tilt.")
	ap.add_argument("--att-err-ref", choices=("level", "tilt"), default="level",
	                help="CTRL-17 G5 (ABI 32): what every scorer's per-step attitude error "
	                     "(err/stable/steady, the DAgger gate + checkpoint, the rivals) is "
	                     "measured against. level (default) = identity, the ABI <= 31 metric; "
	                     "tilt = the position loop's tilt reference (the teacher's own loop) — "
	                     "with displaced starts, tilting toward the target is CORRECT. Requires "
	                     "--translation --xy-offset > 0.")
	ap.add_argument("--alt-offset", type=float, default=0.3,
	                help="Stage 1: initial altitude offset bound (m); z0 ~ U(-x, x).")
	ap.add_argument("--init-vz", type=float, default=0.2,
	                help="Stage 1: initial vertical-velocity bound (m/s).")
	ap.add_argument("--collective-jitter", type=float, default=0.1,
	                help="Stage 1: commanded-collective variation as a fraction of hover.")
	ap.add_argument("--mass-jitter", type=float, default=0.15,
	                help="Stage 1: per-episode mass randomization fraction. A PLANT "
	                     "parameter — randomized, never observed (Molchanov randomizes "
	                     "thrust-to-weight and never inputs it).")
	ap.add_argument("--anchor-mass", choices=("true", "nominal"), default="true",
	                help="CTRL-83 D2 (ABI 66): the mass the collective anchor (and the coll_cmd "
	                     "input) is computed at — 'true' (default) = each episode's TRUE mass draw, "
	                     "the lineage up to ABI 65; 'nominal' = the airframe's nominal mass, the "
	                     "information a real outer loop and the classical rivals have. A LINEAGE "
	                     "switch: it changes training and scoring together.")
	ap.add_argument("--train-motor-asym-mag", type=float, default=None, metavar="M",
	                help="CTRL-87 (prereg Amendment 1): the TRAINING motor-wear spread — every "
	                     "training episode (DAgger rollouts + per-round eval, calibration sampler, "
	                     "MEMORY recorder) AND every GA-search scoring pool flies wear ±M instead of "
	                     "the --disturbance preset's; the TEST units, VAL stage-select and every "
	                     "held-out row keep the preset (±0.20 under L4C). Unset = the preset (off).")
	ap.add_argument("--train-motor-lag-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
	                help="CTRL-87 (ABI 68): the TRAINING motor-lag spread — every training episode "
	                     "and every GA-search scoring episode flies its own plant lag T ~ U(LO, HI) s "
	                     "(2%% settling time, drawn from the episode's weather seed); the teachers and "
	                     "the WNN's actuator twin keep the nominal --motor-lag-s, and TEST / VAL / "
	                     "held-out fly --motor-lag-s. Needs --translation, a --disturbance and a "
	                     "symmetric lag. Unset = the fixed lag (off).")
	ap.add_argument("--train-inertia-jitter", type=float, default=None, metavar="J",
	                help="CTRL-89 (ABI 70): the TRAINING inertia spread — every training episode and "
	                     "every GA-search scoring episode flies the plant's whole inertia diagonal × s, "
	                     "s ~ U(1-J, 1+J) (one joint draw from the episode's weather seed); every design "
	                     "model (teachers, MPCOF/LQI, the cascade d-hat constants) keeps the nominal "
	                     "inertia, and TEST / VAL / held-out fly the nominal plant. Needs --translation "
	                     "and a --disturbance. Unset = the nominal inertia (off).")
	ap.add_argument("--train-latency-range", type=float, nargs=2, default=None, metavar=("LO_MS", "HI_MS"),
	                help="CTRL-89 (ABI 70): the TRAINING control-latency spread — every training and "
	                     "GA-search episode's plant receives each command n steps late, n uniform over "
	                     "the integer physics steps in [round(LO/dt), round(HI/dt)] (ms; <= 32 steps), "
	                     "drawn from the episode's weather seed, the same for every controller and told "
	                     "to none; TEST / VAL / held-out fly no added delay. Needs --translation and a "
	                     "--disturbance. Unset = no added delay (off).")
	ap.add_argument("--teacher-privileged", action="store_true", default=False,
	                help="CTRL-92 (ABI 72): the PRIVILEGED DAgger teacher (learning by cheating) — the mpcof "
	                     "cascade teacher reads each TRAINING episode's true plant (per-motor wear, mass, "
	                     "lag, inertia), anchors its collective at the true hover and, under saturation, "
	                     "allocates roll/pitch first, then collective, then yaw — labelled in the same "
	                     "CTBR banks. Teacher-only: the student, TEST / VAL / held-out and the rivals are "
	                     "unchanged. Needs --teacher mpcof, --output-mode ctbr, --translation, a --disturbance.")
	ap.add_argument("--teacher-drop-infeasible", action="store_true", default=False,
	                help="CTRL-92 (with --teacher-privileged): train on no episode whose yaw-sacrificing "
	                     "hover thrust-to-weight is below 1 (physically infeasible for any allocator).")
	_add_pos_sensor_args(ap)
	from wnn.control.tracking import add_track_args
	add_track_args(ap)  # CTRL-101 (ABI 78)
	ap.add_argument("--train-mass-jitter", type=float, default=None, metavar="M",
	                help="ABI 70 (golden-cell training ranges): the TRAINING mass spread — every "
	                     "training episode (DAgger rollouts + per-round eval, calibration sampler, "
	                     "MEMORY recorder) and every GA-search scoring pool flies mass x (1 + U(-M, M)) "
	                     "instead of --mass-jitter's; TEST / VAL stage-select / held-out keep "
	                     "--mass-jitter. Needs --translation. Unset = --mass-jitter everywhere (off).")
	ap.add_argument("--train-noise-scale", type=float, default=None, metavar="S",
	                help="ABI 70: the TRAINING sensor-noise multiplier — training + GA-search pools fly "
	                     "the --disturbance preset's gyro_sigma / gyro_bias_walk / accel_sigma x S "
	                     "(the stress cell's noise axis); TEST / VAL / held-out keep the preset. Needs "
	                     "a --disturbance. Unset = the preset (off).")
	ap.add_argument("--train-motor-asym-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
	                help="ABI 70: an ASYMMETRIC training wear spread — training + GA-search pools fly "
	                     "per-motor factor U(LO, HI) x the preset base (spelled base x (LO+HI)/2 x "
	                     "(1 +/- (HI-LO)/(HI+LO)), the stress cell's construction); TEST / VAL / held-out "
	                     "keep the preset. Exclusive with --train-motor-asym-mag. Unset = off.")
	ap.add_argument("--train-tw-tail-mix", type=_tw_tail_arg, default=None, metavar="PLO:LO:PHI:HI",
	                help="ABI 89 (T/W-tail training): a TRAINING-only sampler — per training episode (DAgger "
	                     "rollouts + per-round eval, calibration sampler, MEMORY recorder) a coin sends it to "
	                     "the low thrust-to-weight tail (share PLO, T/W < LO), the high tail (share PHI, "
	                     "T/W > HI) or its ordinary draw; a tail plant (mass + per-motor wear) is "
	                     "rejection-sampled from the training prior itself (--mass-jitter / --train-mass-jitter, "
	                     "the training wear), T/W = 4 k min(wear) / (m g). TEST / VAL / every scorer (GA-search "
	                     "pools included) are unchanged. A tail the prior cannot reach is refused. Needs "
	                     "--translation and a --disturbance. Unset = off (byte-identical).")
	ap.add_argument("--teacher-pos-omega", type=float, default=None, metavar="W",
	                help="CTRL-152 (ABI 97, 'stiff teacher'): the position-loop omega_n (rad/s) the TEACHER "
	                     "flies in every training host (DAgger label cascade + tracking law, calibration "
	                     "sampler, MEMORY recorder); the student's --obs-tilt-ref-err law carries the same "
	                     "omega_n. The G5 attitude-error reference every scorer reports against (GA search, "
	                     "VAL, TEST) keeps 1 rad/s, so err / steady stay comparable across rows. Needs "
	                     "--translation with the horizontal channel. Unset = the 1 rad/s teacher (byte-identical).")
	ap.add_argument("--train-err-ref", choices=("fixed", "teacher"), default="fixed",
	                help="CTRL-152 D1 option B (ABI 97): the G5 attitude-error reference of THIS run's training and "
	                     "selection — DAgger gate + checkpoint, GA-search, VAL stage-select and in-run scorers. "
	                     "'fixed' = the 1 rad/s law (default, byte-identical); 'teacher' = the teacher's law "
	                     "(--teacher-pos-omega), computed in Rust from that omega. The control_bench READ always "
	                     "reports on the fixed law (+ an own-law column under ALLIN_ERR_REF=own).")
	ap.add_argument("--target-altitude", type=float, default=0.0,
	                help="Stage 1: the altitude every episode holds (m).")
	ap.add_argument("--reward-lambda-alt", type=float, default=None,
	                help="Stage 1 REWARD SHAPING (λ_alt): weight on the altitude-error term "
	                     "INSIDE the per-step reward, -λ_alt·alt_err² — the scorer's reward AND "
	                     "(CTRL-17 G4) the DAgger gate + per-round checkpoint. UNSET (default): "
	                     "scorer term 0, gate λ DERIVED from the rank weights "
	                     "(wnn/control/gate_lambdas.py; 0 when --fit-weight-alt is 0). An "
	                     "explicit value, 0 included, is used as given for both. ⚠️ This λ "
	                     "carries the metres↔radians unit conversion — see the rename note on "
	                     "--fit-weight-alt. Prefer the rank weight."),
	ap.add_argument("--obs-pos-err-xy", action=argparse.BooleanOptionalAction, default=False,
	                help="Stage 2: feed the controller its HORIZONTAL POSITION ERROR "
	                     "(e_x, e_y — 2 features; one flag carries BOTH axes, x and y are "
	                     "the same physics rotated 90°). Requires --translation and "
	                     "--xy-offset > 0. Default OFF.")
	ap.add_argument("--obs-vel-xy", action=argparse.BooleanOptionalAction, default=False,
	                help="Stage 2: feed the controller its HORIZONTAL VELOCITY (v_x, v_y — "
	                     "2 features), the damping channel. Same gating. Default OFF.")
	ap.add_argument("--xy-offset", type=float, default=0.0,
	                help="Stage 2: initial horizontal offset bound (m) per axis; episodes "
	                     "start displaced AT REST. 0.0 = the horizontal channel is unarmed "
	                     "(bit-identical to stage 1, and the trainer draws NOTHING so the "
	                     "rng sequence of stage-1 runs is untouched).")
	ap.add_argument("--reward-lambda-pos", type=float, default=None,
	                help="Stage 2 REWARD SHAPING (λ_pos): weight on the RADIAL horizontal "
	                     "position error λ_pos·(e_x²+e_y²) INSIDE the per-step reward — the "
	                     "scorer's reward AND (CTRL-17 G4) the DAgger gate + checkpoint. UNSET "
	                     "(default): scorer term 0, gate λ DERIVED from the rank weights "
	                     "(0 when --fit-weight-pos is 0). Radial, not per-axis — per-axis "
	                     "weights would let the GA learn a compass direction that exists only in "
	                     "the reward. Same unit-carrying caveat as λ_alt; prefer --fit-weight-pos.")
	ap.add_argument("--obs-dhat", action=argparse.BooleanOptionalAction, default=False,
	                help="L1 (06/08/2026): add the mpcof teacher's DISTURBANCE ESTIMATE d̂ as 3 "
	                     "input features (roll/pitch/yaw estimated external angular accel). The "
	                     "observer runs inside the controller from its OWN throttle accumulator "
	                     "and the gyro finite-difference; the plant constant b comes from "
	                     "ram_controller.calibrate_control_gains on --airframe. Motivation: the D2 "
	                     "decomposition showed students are teacher-grade in RECOVERY but hit an "
	                     "absolute HOLD floor set by disturbance observability "
	                     "(docs/hold_floor_levers_spec.md). REQUIRES --airframe. Default OFF.")
	ap.add_argument("--dhat-l-gain", type=float, default=0.05,
	                help="Observer gain for --obs-dhat (mpcof teacher default 0.05). Not searched.")
	ap.add_argument("--feature-balance-ratio", type=float, default=0.0,
	                help="Feature-balance cap: no input feature may capture more than this ratio × "
	                     "the least-wired feature's connection count (e.g. 1.5). Forbids a salient "
	                     "feature dominating the wiring AND floors under-wired ones (fair share). 0/≤1 = off.")
	ap.add_argument("--output-full-window", action=__import__("argparse").BooleanOptionalAction, default=False,
	                help="ARM D (14/08): the OUTPUT layer samples the full K-frame window "
	                     "(same layout the state layer reads) instead of frame t-0 only. "
	                     "Requires sn=0 (--grid-state-neurons 0 --max-state-neurons 0).")
	ap.add_argument("--frame-stride", type=int, default=1,
	                help="Frame stride (15/08): the K-window shifts once every N pushes, so it "
	                     "spans N*K steps instead of K. At dt=1ms, k=4/stride=1 is a 4 ms lookback "
	                     "where t-1 barely differs from t-0 (the rate gyro already carries that "
	                     "derivative); stride=10 gives 40 ms. Newest slot always holds the CURRENT "
	                     "frame (sample-and-hold), so reactivity is never traded away. 1 = legacy.")
	ap.add_argument("--target-levels", type=int, default=0,
	                help="TARGET-LEVELS redundancy (arm R, 16/08/2026): output neurons per motor "
	                     "share this many distinct thermometer thresholds (proportional map; the "
	                     "sum decode is unchanged, so redundant-group errors average out while "
	                     "thresholds stay learnable). 0 = legacy. Requires the >=16/08 wheel — "
	                     "the evaluator fails loudly on an older one rather than train legacy targets.")
	ap.add_argument("--conn-policy", choices=list(CONN_POLICY_NAMES), default="spread",
	                help="Connection-creation policy for fresh OUTPUT maps (14/08 specialist "
	                     "programme): spread = legacy uniform; min1 = full FEATURE COVERAGE (every "
	                     "feature gets >=1 threshold — at b=num_features, exactly one each); "
	                     "framed1 = each neuron picks ONE frame "
	                     "(recency weights 2^slot, so 8:4:2:1 at k=4) and min1-covers it; requires "
	                     "--output-full-window. min2/min3 = MIN_PER_CLUSTER(m) — "
	                     "every touched feature gets >= m thresholds (m=2 makes interval "
	                     "detection the floor), unaffordable features dropped, remainder donated.")
	ap.add_argument("--receptive-fields", choices=["off", "axis"], default="off",
	                help="CTRL-45 axis receptive fields: 'axis' keeps every OUTPUT neuron's "
	                     "connections inside its bank's control-axis family (CTBR banks "
	                     "[T, p, q, r] -> thrust/roll/pitch/yaw features, feature_layout.py) except "
	                     "a cross-family budget of floor(--rf-cross x width). An invariant re-applied "
	                     "after init, mutation, crossover and genesis. off = bit-identical. Needs "
	                     "--output-mode ctbr or --decouple-outputs; refuses min*/framed1 policies and "
	                     "--feature-balance-ratio > 1.")
	add_fsn_args(ap)   # WNN-11 (ABI 87): --feature-specialisation / --fs-* (fsn_settings.py)
	ap.add_argument("--rf-cross", type=float, default=0.2,
	                help="CTRL-45: fraction of an output neuron's connections allowed OUTSIDE its "
	                     "bank's axis family (a COUNT budget, floor(c x width); 24 bits at 0.2 -> 4). "
	                     "In [0, 1]; 1 = no constraint, 0 = pure family.")
	ap.add_argument("--rf-twin-share", default=None, metavar="F|BANK=F,..",
	                help="CTRL-150 (ABI 96): only the first ceil(F x n_bank) output neurons of each axis bank may "
	                     "wire the outer-twin rows (--obs-outer-twins / --obs-accz-twin); for the rest the twins are "
	                     "excluded (base rows only). 'F' = every bank, 'R=0.5,P=0.5' = per bank over T/R/P/Y (an "
	                     "unnamed bank keeps 1). Needs --receptive-fields axis. Unset or all 1 = bit-identical "
	                     "(wnn/control/rf_twin_share.py).")
	# CTRL-48 (ABI 45): thermometer calibration (docs/ctrl44b_thermometer_encoding_audit.md)
	# and excluded features. Every default reproduces ABI 44 bit-identically.
	ap.add_argument("--calib-episodes", type=int, default=10,
	                help="CTRL-48: calibration episodes the thermometer ladder is fitted on (default 10 = "
	                     "the ABI-44 fit exactly: episodes 0-9 of the stream). Per-episode-constant features "
	                     "(d-hat, rate-I, coll_cmd, alt_err, e_x/e_y, yaw_err) get one independent value per "
	                     "episode, so 10 makes their ladder a per-seed draw; the audit recommends 200.")
	ap.add_argument("--calib-regime", choices=list(CALIB_REGIMES), default="flown",
	                help="CTRL-48: flown = the run's own episode config (legacy); train_mix = the flown "
	                     "episodes POOLED with as many again spread over the DAgger curriculum tilts "
	                     "(--rg-easy-tilt-deg .. --rg-full-tilt-deg); self (CTRL-147, teacher-free) = the "
	                     "UNTRAINED student flies the training draws itself. Needs the training-cascade sampler "
	                     "(--translation with an --airframe).")
	ap.add_argument("--calib-ladder", choices=list(CALIB_LADDERS), default="quantile",
	                help="CTRL-48: quantile (legacy) or centred = symmetric +-Q_|x|(p) thresholds, p on a "
	                     "^1.5 curve (finer near 0), for the zero-referenced features only "
	                     "(feature_layout.ZERO_REFERENCED); the rest keep quantile.")
	ap.add_argument("--obs-tilt-ref-err", action="store_true",
	                help="Block 10 L1 (ABI 51, docs/ctrl48_block10_levers_spec.md): roll_err / pitch_err (and so "
	                     "roll_i / pitch_i) become the BIAS-CORRECTED attitude error against the position loop's "
	                     "TILT REFERENCE: (target + tilt_ref(e, v) + abp) - estimate, computed before the ladder "
	                     "from signals the student already reads. No input is added or moved. Needs "
	                     "--obs-peraxis-p, --obs-att-bias-pred, --obs-pos-err-xy, --obs-vel-xy and --xy-offset > 0. "
	                     "Off (default) = byte-identical. A new lineage.")
	ap.add_argument("--obs-yaw-trim-err", action="store_true",
	                help="Block 10 L2y (ABI 51, docs/ctrl48_block10_levers_spec.md): the yaw-error inputs (and so "
	                     "their integrals) are measured against the yaw target shifted by the TRIM the cascade's "
	                     "yaw rate loop rides on: target - kappa*cresid_z, kappa = K_I*L/K_theta of the MPCOF "
	                     "teacher's own yaw law (derived in Rust from the airframe's rate loop, not fitted). One "
	                     "input then carries the label's trim AND its proportional term. No input is added or "
	                     "moved. The proportional yaw inputs take the L2y dense ladder (fixed +-0.25, +-0.75, "
	                     "+-1.50 deg). Needs --output-mode ctbr, --obs-cascade-dhat-residual and a yaw-error input "
	                     "(--obs-yaw-err, or --obs-peraxis-p with --obs-peraxis-yaw). Off (default) = "
	                     "byte-identical. A new lineage.")
	ap.add_argument("--obs-yaw-trim-err-p", action="store_true",
	                help="Block 10 L2y' (ABI 52, Luiz 15/11/2026): like --obs-yaw-trim-err, but ONLY the "
	                     "proportional yaw input(s) carry the trim shift yaw_err - kappa*cresid_z; the yaw "
	                     "integrals (yaw_err_i, yaw_i_pa) keep integrating the RAW heading error, exactly as "
	                     "without the option (L2y's integral of the shifted error was its defect, "
	                     "docs/ctrl48_block10_2x2_s1_diagnosis.md). Same kappa, same requirements, same L2y "
	                     "dense ladder on the proportional input; mutually exclusive with --obs-yaw-trim-err. "
	                     "Off (default) = byte-identical. A new lineage.")
	ap.add_argument("--obs-yaw-from-att-est", action="store_true",
	                help="Lever 1 (ABI 55, Luiz 16/11/2026): the anchored yaw heading the yaw inputs "
	                     "(yaw_err / yaw_err_i) read is the Euler yaw of the student's OWN Mahony estimate "
	                     "(gyro + accel only, seeded from q0 like the dead-reckon) instead of the body-rate "
	                     "sum gyro_z*dt, which is not the Euler yaw rate under tilt (measured: 0.166 deg hold "
	                     "drift on arm C VAL, 0.165 of it kinematic; logs/controller/ctrl48/yaw_floor). No input "
	                     "added or moved; the rollout records the heading and every replay applies it. Needs "
	                     "the attitude estimator (on by default under --translation) and --obs-yaw-err or "
	                     "--obs-yaw-err-i. Off (default) = byte-identical. A new lineage.")
	ap.add_argument("--alt-integral", choices=["off", "pi", "pole3"], default="off",
	                help="Block 10 L3 (ABI 51): an integrator on the altitude error in the collective law, removing "
	                     "the PD's droop under mass / thrust error. pi = PD poles kept, k_i = omega^3/4; pole3 = "
	                     "all three poles at -omega (zeta 1). Applied identically to the DAgger label, every "
	                     "classical rival row and the student's alt_err input (which becomes the reshaped error). "
	                     "The task (episodes, starts, position loop, scorer) is unchanged. Needs --translation. "
	                     "Off (default) = byte-identical. Labels AND rival rows change: a new lineage, and "
	                     "controls / rivals must be re-flown with the same setting.")
	ap.add_argument("--tilt-err-ladder", choices=["quantile", "dense"], default="dense",
	                help="Block 10 L1 (with --obs-tilt-ref-err only): the ladder of roll_err / pitch_err. dense "
	                     "(default) = symmetric pairs with FIXED inner cuts at +-0.08, +-0.20, +-0.45 deg and the "
	                     "remaining pair(s) at |x| quantiles; quantile = the feature's usual ladder.")
	ap.add_argument("--yaw-centred-ladder", nargs="?", const="quantile", default=None, choices=["quantile", "dense"],
	                help="ARM 2 (Luiz 12/11/2026, docs/ctrl_steady_gap_block6.md §3-4): the yaw-ERROR inputs "
	                     "ONLY (yaw_err, yaw_err_i, and yaw_err_pa / yaw_i_pa when present) take a centred "
	                     "ladder with 0 ALWAYS a bin edge: symmetric +-Q_|x|(p) pairs on the ^1.5 curve (finest "
	                     "near 0), a second 0 threshold filling the even-bpf slot. Every other feature keeps "
	                     "its ladder (--calib-ladder). Block 10 L2: `--yaw-centred-ladder dense` replaces the "
	                     "quantile pairs near 0 by FIXED cuts at +-0.10, +-0.25 deg (integral inputs: scaled by "
	                     "their steady-state gain) and spends no cut on 0; no value = quantile = the ARM-2 ladder. "
	                     "Applies to every fit: grid, held-out/test refits and the "
	                     "student refit. Off (default) = byte-identical. A new lineage: thresholds are part of "
	                     "the address function.")
	ap.add_argument("--gyro-z-ladder", choices=["dense"], default=None,
	                help="CTRL-71 (Luiz 23/11/2026, docs/ctrl71_72_levers_prereg.md): the yaw-RATE input gyro_z "
	                     "ONLY takes the dense ladder with FIXED symmetric cuts at +-0.011, +-0.05, +-0.15, "
	                     "+-0.45 rad/s (any further pairs at |x| quantiles beyond the last cut), replacing the "
	                     "PID-calibration quantile fit (+-0.03 rad/s, saturated on most flown ticks). gyro_x / "
	                     "gyro_y and every other feature keep their ladder. Applies to every fit (grid, "
	                     "held-out/test refits, the student refit). Off (default) = byte-identical. A new "
	                     "lineage: thresholds are part of the address function.")
	ap.add_argument("--gyro-xy-ladder", choices=["dense", "dense_hold"], default=None,
	                help="CTRL-75 (L2, docs/ctrl73_gap_analysis_gt.md §6): the roll/pitch RATE inputs gyro_x / "
	                     "gyro_y ONLY take the dense ladder with FIXED symmetric cuts at +-0.004, +-0.013, "
	                     "+-0.05, +-0.80 rad/s (the inner two keep today's hold resolution; 0.80 ends the "
	                     "transient saturation of the quantile fit's +-0.07-0.09 outer cut), replacing the "
	                     "PID-calibration quantile fit. dense_hold (L2-b) = +-0.004, +-0.013, +-0.026, +-0.80: "
	                     "keeps today's 0.026 hold cut, one bin over 0.026-0.80 in the transient. "
	                     "Every other feature keeps its ladder. Applies to every "
	                     "fit. Off (default) = byte-identical. A new lineage: thresholds are part of the "
	                     "address function.")
	ap.add_argument("--yaw-err-outer-cut", type=float, default=None, metavar="DEG",
	                help="CTRL-76 (L3, docs/ctrl73_gap_analysis_gt.md §6): on the dense yaw ladder "
	                     "(--yaw-centred-ladder dense) the proportional yaw-error inputs' OUTERMOST pair (a "
	                     "quantile pair, +-2.62 deg on G+T) becomes a fixed +-DEG (e.g. 4.5); every other cut, "
	                     "the yaw integral inputs included, is unchanged. Needs --yaw-centred-ladder dense. "
	                     "Off (default) = byte-identical. A new lineage.")
	ap.add_argument("--yaw-integral-ladder", choices=["quantile", "dense"], default="quantile",
	                help="CTRL-79: the anchored yaw INTEGRAL input yaw_err_i ONLY takes a fully FIXED symmetric "
	                     "ladder, cuts at +-1.5, +-3.5, +-6.5, +-12.0 in the feature's own units (the leaky "
	                     "integral as the student reads it), replacing its fitted ladder (G+T: +-3.49, +-8.73 "
	                     "gain-scaled dense cuts and +-20.6, +-40.5 quantile pairs). Every other feature keeps "
	                     "its ladder. Applies to every fit (grid, held-out/test refits, the student refit). "
	                     "Needs --obs-yaw-err-i and --bits-per-feature 8 (4 fixed pairs). quantile (default) = "
	                     "byte-identical. A new lineage: thresholds are part of the address function.")
	ap.add_argument("--drop-features", type=str, default="",
	                help="CTRL-48: comma-separated feature-layout names no connection may land on (e.g. "
	                     "acc_x,acc_y under the specific-force IMU). Connection space only: the frame, "
	                     "thresholds and kernels are unchanged. Unknown names are refused.")
	ap.add_argument("--drop-constant-features", action="store_true",
	                help="CTRL-48: exclude every feature whose calibration samples have ZERO spread, "
	                     "MEASURED at the grid's threshold fit (never a name list).")
	ap.add_argument("--conn-mutation-scope", choices=["free", "window", "feature"], default="free",
	                help="GA-connectivity mutation scope (16/08, Luiz's connectivity types): where a "
	                     "CONNECTIONS-stage rewire may land. free = legacy (anywhere — can leave the "
	                     "feature and even the window); window = never crosses time (at k=1 this "
	                     "degenerates to free); feature = only WHERE on the feature moves, the "
	                     "feature map is frozen at what grid/init chose. Output maps only.")
	ap.add_argument("--suffix-coverage", type=float, default=0.0,
	                help="PER-LAYER suffix sizing: set each layer's sampled-suffix width to this fraction "
	                     "of its feature-input span (output=1 frame ⇒ 0.8×80≈64; state=windowed ⇒ capped). "
	                     "Gives more bits/feature so the GA need not starve features. 0 = off (use --grid-bits).")
	ap.add_argument("--suffix-cap", type=int, default=100,
	                help="Max state-suffix width under --suffix-coverage (the state windowed span is large; "
	                     "cap keeps the u64-hashed address sane). Default 100.")
	ap.add_argument("--decouple-outputs", action=argparse.BooleanOptionalAction, default=False,
	                help="H3: output 4 CONTROLS [T, τ_roll, τ_pitch, τ_yaw] mixed to motors instead of "
	                     "4 raw motor PWMs — orthogonal action space, one knob per axis. Default OFF.")
	ap.add_argument("--axis-curriculum", action=argparse.BooleanOptionalAction, default=False,
	                help="H4: ramp the NEURONS-stage episode axes roll → roll+pitch → all over the "
	                     "neurons-gens (warm-start free; held-out stays full 3-axis). Default OFF.")
	ap.add_argument("--difficulty-curriculum", action=argparse.BooleanOptionalAction, default=False,
	                help="H4-v2 (WNN-correct 'easier first'): ramp the NEURONS-stage IC MAGNITUDE "
	                     "(tilt/rate) d_start×full → full over neurons-gens, ALL 3 axes throughout. "
	                     "Easy-phase addresses are a SUBSET of full (hover=centre) so cells transfer "
	                     "(unlike the axis curriculum). Held-out stays full. Default OFF.")
	ap.add_argument("--difficulty-phases", type=int, default=5,
	                help="Difficulty-curriculum phase count (default 5 → d=0.2,0.4,0.6,0.8,1.0).")
	ap.add_argument("--difficulty-start", type=float, default=0.2,
	                help="Starting difficulty as a fraction of full IC magnitude (default 0.2 ≈ tilt1°/rate0.1).")
	ap.add_argument("--bits-per-feature", type=int, default=8,
	                help="Input thermometer resolution per sensor feature (default 8). Higher = finer "
	                     "address resolution → can sense/correct smaller attitude deviations (attacks the "
	                     "~0.94° hover floor + the high-tilt degradation). The encoding-resolution lever.")
	from wnn.control.input_outer_range import add_input_outer_range_arg
	add_input_outer_range_arg(ap)  # CTRL-128
	from wnn.control.dense_inner_cuts import add_dense_inner_cuts_arg
	add_dense_inner_cuts_arg(ap)  # CTRL-149
	ap.add_argument("--difficulty-adaptive", action=argparse.BooleanOptionalAction, default=False,
	                help="Mastery-gated difficulty curriculum with BACKTRACKING (vs the fixed-phase ramp): "
	                     "advance d+=step when the level is mastered (stable ≥ --mastery-threshold), regress "
	                     "d-=step to consolidate when it isn't, re-approach. Pours budget into the starving "
	                     "shell. Stops at d=1.0 mastered, neurons-gens budget, or a competence frontier.")
	ap.add_argument("--difficulty-step", type=float, default=0.1,
	                help="Adaptive curriculum step (default 0.1).")
	ap.add_argument("--mastery-threshold", type=float, default=0.95,
	                help="Stable fraction counted as 'mastered' in the adaptive curriculum (default 0.95; "
	                     "set 1.0 for strict below-100%%-regresses).")
	ap.add_argument("--dwell-gens", type=int, default=5,
	                help="Gens per adaptive-curriculum mini-phase before re-checking mastery (default 5).")
	ap.add_argument("--max-attempts", type=int, default=4,
	                help="Adaptive curriculum: failures at one difficulty level before declaring it the "
	                     "competence frontier and stopping (anti-oscillation guard, default 4).")
	ap.add_argument("--holdout-per-shell", action="store_true",
	                help="Adaptive curriculum: after each shell, REPORT (never gate) the winner's held-out "
	                     "stable%%/err on unseen --test-seeds — at the shell difficulty d (TEST: the overfit "
	                     "gap vs the in-search mastery number) and at full d=1.0 (TRANSFER: a transfer-curve "
	                     "point). Report-only; never feeds selection (gating would un-hold-out it).")
	ap.add_argument("--integral-leak", type=float, default=0.99,
	                help="H2: leaky-integral decay for the _i obs features (distinct from --delta-leak). Default 0.99.")
	ap.add_argument("--yaw-integral-leak", type=float, default=None, metavar="LEAK",
	                help="ARM 3 (Luiz 12/11/2026, docs/ctrl_steady_gap_block6.md §3-4): a SEPARATE leak for the "
	                     "yaw integral inputs only (yaw_err_i, and yaw_i_pa with --obs-peraxis-yaw), e.g. 0.9995 "
	                     "(~2 s memory at 1 kHz: a true integrator against a per-unit yaw-torque trim). "
	                     "roll_i / pitch_i / tilt_i keep --integral-leak. In (0, 1]. Unset (default) = "
	                     "--integral-leak for yaw too, byte-identical. CPU and GPU.")
	ap.add_argument("--integral-scale", type=float, default=1.0,
	                help="H2: pre-threshold scale for the integral obs features. Default 1.0.")
	# Option A: train the recurrent STATE as a LEARNED integrator (direct thermo-
	# encoded PID-integral target). Sets WNN_STATE_INTEGRAL_TARGET=1 for the Rust
	# trainer. Best paired with SMALL state_neurons (3-9) — the forced prefix is
	# 2·sn, so big sn makes the state memory huge + slow. Off by default.
	ap.add_argument("--state-integral", action="store_true",
	                help="Train the recurrent state as a learned integrator (direct PID-integral target). Use with small --grid-state-neurons.")
	# DAGGER teacher — the expert the WNN imitates during reward-gated training.
	ap.add_argument("--teacher", choices=["pid", "lqr", "mpc", "lqi", "mpcof"], default="pid",
	                help="DAGGER expert: pid (hand-tuned), lqr (optimal linear, continuous CARE), "
	                     "mpc (constrained receding-horizon), lqi (integral-augmented LQR — LQR's "
	                     "optimal gains + PID's integral channel; STATEFUL, rejects constant torque "
	                     "bias, feeds the Option-A integral target), mpcof (offset-free MPC — MPC + "
	                     "input-disturbance observer; STATEFUL, needs the loop's observe() feed). "
	                     "All in Rust (controller/optimal.rs); LQR/MPC are memoryless so no "
	                     "Option-A integral target.")
	ap.add_argument("--teacher-hover", choices=["legacy", "derived"], default="derived",
	                help="D0: hover the lqr/mpc/lqi/mpcof TRAINING teachers are built at under "
	                     "--translation. legacy = the hard-coded 0.5 (trainer and scorer rival "
	                     "differ in law; PidFw / --dagger-label-delta label +12 levels at level). "
	                     "derived = sqrt(m*g/4k), the scorer's own derivation, with every label "
	                     "re-based on the teacher's hover so level labels neutral. Default legacy "
	                     "= bit-identical to every banked run. Inert without --translation.")
	ap.add_argument("--expert-drives", action="store_true",
	                help="Pure behavior cloning: the TEACHER's pwm drives the training rollouts "
	                     "(labels unchanged). With --rg-rounds 1 this is classic one-pass BC — "
	                     "the fastest trainer + the covariate-shift baseline. Default off = DAGGER.")
	# Hybrid teachers (both empty = plain --teacher, bit-exact legacy path).
	ap.add_argument("--teacher-schedule", type=str, default="",
	                help="Hybrid curriculum: comma list of per-ROUND teachers (pid|lqr|mpc), e.g. "
	                     "'lqr,lqr,lqr,lqr,pid,pid,pid,pid' (last entry extends past the list). "
	                     "Empty = constant --teacher.")
	ap.add_argument("--teacher-blend", type=str, default="",
	                help="Hybrid blended labels: comma list cycled per-EPISODE within every round, "
	                     "e.g. 'lqr,pid' alternates labels in each gated batch (repeat a name for "
	                     "other ratios: 'lqr,lqr,pid'). Overrides --teacher-schedule when set.")
	# Stages 1-4.
	ap.add_argument("--neurons-gens", type=int, default=400)
	ap.add_argument("--neurons-patience", type=int, default=20)
	ap.add_argument("--bits-gens", type=int, default=400)
	ap.add_argument("--bits-patience", type=int, default=20)
	ap.add_argument("--conns-gens", type=int, default=400)
	ap.add_argument("--conns-patience", type=int, default=20)
	ap.add_argument("--memory-gens", type=int, default=800)
	ap.add_argument("--memory-patience", type=int, default=40)
	# Skip arch stages by name (e.g. "bits,connections"). A skipped stage passes
	# its incoming population + best straight through to the next stage — so
	# `--skip-stages bits,connections` runs grid → NEURONS → MEMORY, carrying the
	# Neurons population into Memory. Motivated by the 07/06 finding that under
	# --lamarckian the NEURONS stage already optimizes neurons+connections+memory
	# jointly (grid covers bits), making BITS/CONNECTIONS ~28h of dead weight.
	ap.add_argument("--eval-mem-budget", type=str, default="auto",
	                help="Memory budget for packing genomes into parallel train+score sub-batches: "
	                     "'auto' (50%% of the memory available at each generation, 2-32 GB — shrinks "
	                     "when the IDS worker grows) or a fixed size in GB (6 = the legacy budget). Results are identical for any budget; only speed and peak memory change. "
	                     "WNN_CTRL_EVAL_BATCH (fixed width) still overrides it. Default auto (Luiz 01/11/2026).")
	ap.add_argument("--skip-stages", type=str, default="",
	                help="Comma-separated stages to SKIP: any of neurons,bits,connections,memory "
	                     "(grid always runs; it skips only via --resume). Unknown names are refused. "
	                     "e.g. --skip-stages bits,connections → grid→neurons→memory; "
	                     "--skip-stages bits,connections,memory → grid→neurons (the run's result = NEURONS).")
	# Shared GA hyperparams.
	ap.add_argument("--pop", type=int, default=200, help="per-stage population")
	# elitism = fraction kept as elites (0.2 = 20%); formula int(pop*elitism), no hidden ×2.
	ap.add_argument("--elitism", type=float, default=0.2)
	# Lamarckian: arch phases carry learned cells across generations (warm-start +
	# write-back) instead of re-training from scratch — preserves the WNN's memory
	# through N/B/C mutations. 1-seed eval (write-back needs one canonical state).
	ap.add_argument("--lamarckian", action="store_true",
	                help="Carry learned cells across arch-phase generations (memory preservation).")
	# Optimizer strategy (19/07/2026 single-layer promotion): GA (default) or Tabu
	# Search — the same phase-isolated mutation, local search + tabu list instead
	# of a population. Applies to every stage (arch phases + MEMORY). TS ignores
	# --lamarckian (GA-only) and the GA-mixin crash-save (cooperative cancel works).
	ap.add_argument("--strategy", type=str, default="ga", choices=("ga", "ts"),
	                help="Per-stage optimizer: ga (population GA, default) or ts (tabu search).")
	ap.add_argument("--crossover-rate", type=float, default=0.5)
	# Per-TAP connection resample probability for the CONNECTIONS GA (07/09/2026).
	# None = the canonical 0.1, bit-identical to every run before this flag existed.
	# At 0.1 with 32 taps/neuron, P(a neuron is untouched) = 0.9^32 = 3.4%: every child
	# rewires essentially every neuron, so a "child" shares little with its parent.
	# 1/bits (0.03125 at b=32) is the one-tap-per-neuron step the A/B tests.
	ap.add_argument("--conn-mutation-rate", type=float, default=None)
	# E1 random immigrants (plan controller_break_90_v2): probability each offspring
	# slot is a FRESH random genome instead of a bred child. Diversity preservation
	# against premature convergence (seed-bimodal 70-90% held-out). 0.0 = off.
	ap.add_argument("--immigrants", type=float, default=0.0,
	                help="Random-immigrant fraction of each generation's offspring (0.0-0.5 sensible; default off).")
	ap.add_argument("--max-output-neurons", type=int, default=None,
	                help="Hard ceiling on output-neuron count (= num_motors·levels_per_motor) "
	                     "in the NEURONS/MEMORY GA. Bounds output-cell memory (the other half "
	                     "of the per-genome footprint that balloons NEURONS into OOM). E.g. 128 "
	                     "= 32 levels × 4 motors. Overrides the default 4·levels·num_motors.")
	ap.add_argument("--max-state-neurons", type=int, default=None,
	                help="Hard ceiling on state-neuron count in the NEURONS/MEMORY GA "
	                     "(overrides the default 4·seed). Caps address-bit growth too "
	                     "(total state_bits = prefix·sn + suffix). Use with --seed-winner "
	                     "so a big warm-start seed can't balloon into GPU-eval blowups.")
	# E3 threshold-density warp: gamma>1 densifies thermometer thresholds near each
	# feature's hover/median region (finer decode where soft-fails settle). 1.0 = off.
	ap.add_argument("--threshold-gamma", type=float, default=1.0,
	                help="Warp thermometer quantiles toward the median (gamma>1 = denser near hover; 1.0 = uniform/off).")
	# Arm R (action-repeat / Sajus frame-skip): decide every Nth physical step,
	# HOLD the PWM in between. Temporal abstraction for the memoryless controller
	# (the 4-frame window then spans 4N steps; jerk drops). 1 = off (bit-identical).
	ap.add_argument("--action-repeat", type=int, default=1,
	                help="Hold each WNN decision for N physical steps (Sajus frame-skip). 1 = every step (default). "
	                     "Under --output-mode ctbr this is the OUTER-loop period (10 = 100 Hz, the cascade "
	                     "default); the inner rate loop keeps its own 500 Hz.")
	# ABI 38 (CTRL-27, Luiz 06/11/2026): the CASCADE controller.
	ap.add_argument("--output-mode", choices=["pwm", "ctbr"], default="pwm",
	                help="What the WNN outputs. pwm (default) = 4 motor commands, the ABI-37 lineage, "
	                     "bit-identical. ctbr = the CASCADE (docs/ctrl_cascade_design.md): the WNN is the "
	                     "outer attitude loop and emits [collective deviation, p, q, r] (body rates, rad/s), "
	                     "decoded absolutely and held for --action-repeat ticks; the airframe's firmware RATE "
	                     "PID (sourced gains, 500 Hz, measured gyro) flies them. Needs a cascade airframe "
	                     "(cf21_brushless); refuses --obs-pwm, --decouple-outputs, --obs-dhat; teacher pid "
	                     "(the firmware attitude stage) or mpcof (its planned body rate one outer period "
	                     "ahead). Rivals: C2 = PID[est] over the rate PID, C4 = MPCOF label over it. "
	                     "Provenance arch=cascade|motor; marker suffix _ct38.")
	ap.add_argument("--ctbr-rate-max", type=float, nargs=3, default=None, metavar=("P", "Q", "R"),
	                help="ctbr: per-axis body-rate range (rad/s) of the p/q/r banks (default 4.2 4.2 2.0: "
	                     "p/q = attitude kp 6 x 30 deg + ki x i_limit (design §1.3); r from the R6 label "
	                     "histogram — the PID teacher's yaw labels reach p99 1.89 rad/s).")
	ap.add_argument("--ctbr-coll-max", type=float, default=None,
	                help="ctbr: collective-deviation range (pwm) of the thrust bank (default: the altitude "
	                     "PD's own bound --alt-pd-max-delta).")
	ap.add_argument("--ctbr-delta-law", action="store_true",
	                help="ctbr ABLATION: decode each bank as a leaky per-step increment (delta_max = a FRACTION "
	                     "of the bank range, --delta-leak, the bank gamma) instead of the absolute setpoint "
	                     "(design §2.4). Off by default; --delta-control is ignored under ctbr.")
	ap.add_argument("--ctbr-absolute-banks", type=str, default=None, metavar="BANKS",
	                help="CTRL-155 A1 (controller ABI 101): comma list of CTBR banks T,R,P,Y that decode ABSOLUTELY "
	                     "(the setpoint = the bank's absolute alphabet, as without --ctbr-delta-law) while the others "
	                     "keep the delta law; their DAgger label is the absolute target (as today). Removes the "
	                     "delta_max/(1-leak) gain on the absolute label from those banks. Needs --ctbr-delta-law. "
	                     "Unset (default) = byte-identical. A new lineage.")
	ap.add_argument("--ctbr-gamma", type=float, nargs=4, default=None, metavar=("T", "P", "Q", "R"),
	                help="ctbr: per-bank |t|^gamma alphabet (default 1 2 2 2 — gamma 2 on the rate banks keeps "
	                     "the finest rate step at 0.004 rad/s at 64 levels; gamma 1 would be a 1.25 deg dead band).")
	# CTRL-38 (ABI 41, Luiz 07/11/2026): the cascade's hidden-disturbance inputs, an A/B of two
	# independent blocks. Both default OFF (the ABI-40 cascade, bit-identical).
	ap.add_argument("--obs-ctbr-sp-prev", action="store_true",
	                help="ctbr CTRL-155 A2 (controller ABI 101): +4 input features = the student's OWN previous "
	                     "setpoint per bank [T, p, q, r] / the bank range (in [-1, 1]) — the accumulator the "
	                     "delta law adds to, first in the cascade block (the CTBR twin of --obs-pwm). Pair with "
	                     "--dagger-label-delta (label u* - leak*sp_prev). Requires --output-mode ctbr "
	                     "--ctbr-delta-law. Default OFF (byte-identical).")
	ap.add_argument("--obs-rate-i", action="store_true",
	                help="ctbr CTRL-38 a1: +3 input features = the inner firmware rate PID's own integrator "
	                     "I per axis, normalised by its integral clamp (I/i_limit, in [-1, 1]) — the state the "
	                     "real vehicle holds onboard; at trim it reads the disturbance as a fraction of the "
	                     "integrator's authority. Requires --output-mode ctbr. Default OFF.")
	ap.add_argument("--obs-rate-i-axes", type=str, default=None, metavar="AXES",
	                help="ctbr ABI 62: the axis subset --obs-rate-i emits, comma list of roll,pitch,yaw "
	                     "(default all three = the ABI-61 block). CTRL-69 first arm: yaw.")
	# ABI 62 (CTRL-69, Luiz 22/11/2026): the MODEL-FREE disturbance input.
	ap.add_argument("--obs-rate-err", action="store_true",
	                help="ctbr CTRL-69 a4: +1 input feature per axis = the FLOWN firmware rate PID's tracking "
	                     "error e = rate_sp - gyro (the value its P-term uses), divided by the bank's rate range "
	                     "and one-pole low-passed (--obs-rate-err-tau). No observer, no plant model. Default OFF.")
	ap.add_argument("--obs-rate-err-tau", type=float, default=None, metavar="SECONDS",
	                help=f"--obs-rate-err low-pass time constant (default {OBS_RATE_ERR_TAU_DEFAULT:g} s = E50, "
	                     "the CTRL-69 precheck's best variant).")
	ap.add_argument("--obs-rate-err-axes", type=str, default=None, metavar="AXES",
	                help="--obs-rate-err axis subset, comma list of roll,pitch,yaw (default all three). "
	                     "CTRL-69 first arm: roll,pitch.")
	ap.add_argument("--obs-cascade-dhat", action="store_true",
	                help="ctbr CTRL-38 a2: +3 input features = d̂ (estimated external angular acceleration "
	                     "roll/pitch/yaw, rad/s^2) from the cascade MPCOF teacher's own offset-free observer "
	                     "(same law and gain, ctrl cascade_dhat.rs) run inside the student on the APPLIED motor "
	                     "command (post rate loop, the plant's motor lag modelled) and the gyro; the airframe "
	                     "constants come from --airframe. Requires --output-mode ctbr. Default OFF.")
	ap.add_argument("--obs-cascade-dhat-residual", action="store_true",
	                help="ctbr CTRL-48 a3: +3 input features = the UNABSORBED disturbance the teacher plans "
	                     "on, (d̂ + c·ki·I)/(c·ki·i_limit) per axis (≡ I − I_ss(d̂) in integrator-authority "
	                     "units): decays to 0 as the rate loop absorbs d, so a held vehicle reads ~0 on "
	                     "roll/pitch while yaw keeps its deficit. Independent of --obs-rate-i / "
	                     "--obs-cascade-dhat. Requires --output-mode ctbr. Default OFF.")
	# ABI 12 granularity ablation (Luiz 12/07/2026): the controller cell format.
	# TERNARY runs empty_value=0.5 (PLN convention); BINARY decodes antagonist-
	# pair E/I output halves (effective neutral 0.5). QUAD is bit-identical to
	# pre-12. The WNN_STATE_SPLIT split-trainer is mode-aware too (12/07/2026:
	# plants hard TRUE/FALSE on TERNARY/BINARY — cell_mode::plant_cell).
	ap.add_argument("--memory-mode", type=str, default="QUAD_WEIGHTED",
	                choices=["QUAD_WEIGHTED", "QUAD_BINARY", "TERNARY", "BINARY", "QSR", "PLN"],
	                help="Controller cell format (default QUAD_WEIGHTED; TERNARY/BINARY = deterministic "
	                     "granularity ablation arms; QSR/PLN = stochastic decode arms — QSR is a per-timestep "
	                     "coin sampler of QUAD, PLN of TERNARY).")
	# Phase-5c saturation→grow damping (§11b). Lower = gentler state growth under
	# splitting-trainer saturation pressure (default 0.02 ≈ old aggressive behavior
	# at high saturation; 0.005 damps hard so sn grows measuredly, not every gen).
	ap.add_argument("--saturation-grow-gain", type=float, default=0.02,
	                help="5c saturation→state-growth probability gain (lower=gentler; default 0.02).")
	# Per-genome cell budget (23/07/2026). A wandering (poor) controller writes a
	# cell per distinct visited input pattern, and bits-grow replicates cells ×2^d
	# — unbounded, this OOM-looped the QUAD-dfa study cells (200k+ cells/genome).
	# Once a genome's carried Lamarckian cells reach the budget, bits/neuron GROW
	# mutations clamp to shrink-only. Default effectively off.
	ap.add_argument("--max-cells", type=int, default=1_000_000_000,
	                help="per-genome carried-cell budget: structural grows are suppressed at/above "
	                     "this many populated cells (default 1e9 = off).")
	# --max-cells is a THRESHOLD, not a ceiling: a genome under it may still take a
	# legal bits-grow, which replicates its layer x2^delta. Measured overshoot on the
	# dfa1l study: 579,115 cells against a 180,000 budget = 3.22x (suffix_delta=2 => x4).
	# All 8 overshooting cells were QUAD; no BINARY cell tripped 180k at all, so the
	# granularity ablation was not budget-matched. This makes the budget behave like
	# its name by clamping a grow to the largest delta that still fits post-grow.
	# Default off: historical runs stay bit-for-bit reproducible.
	ap.add_argument("--max-cells-strict", action="store_true",
	                help="enforce --max-cells on the POST-grow count (clamp the grow) instead of "
	                     "only suppressing grows once already at/over budget (default: off).")
	# Held-out scoring refits the INPUT thermometer thresholds on the test seed, but
	# a trained genome's cells were written at addresses computed under the TRAIN seed's
	# thresholds — connections + thresholds ARE the address function. Refitting reads the
	# memory at addresses it was never written to. Measured on frozen winners over 5 report
	# seeds: 1layer_9feat_BINARY_s31337003 48.0+-13.8 -> 86.8+-1.7 (docs/threshold_misalignment_finding.md).
	# Default OFF so an in-flight campaign stays internally consistent; completed work is
	# better re-measured with scripts/rescore_winners.py than re-run.
	# Evaluation / episode.
	ap.add_argument("--eval-episodes", type=int, default=20)
	ap.add_argument("--memory-eval-episodes", type=int, default=None,
		help="During-search eval episodes for the MEMORY stage ONLY (default: --eval-episodes). "
		     "MEMORY is the stability-lift stage AND cheap per-gen (shapes collapse), so it can "
		     "afford more episodes for a clean stability gradient while NEURONS stays cheaper. "
		     "13/06/2026: 16-ep eval can't resolve stability → GA optimizes blind; raise this.")
	ap.add_argument("--steps", type=int, default=2000,
	                help="Rollout steps per episode (2 s @ 1 kHz). 2000 is the measured "
	                     "sweet spot + the reward_gated default; trajectory memory scales "
	                     "~linearly with this, so pair large values with --max-*-neurons caps.")
	ap.add_argument("--tilt", type=float, default=15.0)
	# W2.3 train-under-weather: arm the calibrated disturbance ladder in ALL
	# rollouts of this run (training + in-search eval + report). OFF = clean
	# (bit-identical legacy). Anchors @2000/L2: PID+ 99.8 / PD 84.0; every
	# clean-trained WNN scored 0 at L2 (W2.2 brittleness audit, 06/07).
	# AIRFRAME. Omit for the legacy synthetic plant (bit-identical). Presets
	# live in wnn/control/airframe.py and each carries its citation:
	# cf21_brushless (Bitcraze firmware, the focus), cf2x_urdf
	# (gym-pybullet-drones), cf2x_firmware (cross-check).
	ap.add_argument("--airframe", type=str, default=None,
	                help="airframe preset name; omit for the legacy plant")
	ap.add_argument("--disturbance", type=str, default="OFF",
	                choices=["OFF", "L4A", "L4B", "L4C",
	                         "L1", "L2", "L3", "L2D", "L3D"],
	                help="disturbance level for all rollouts (default OFF). USE THE "
	                     "L4* RUNG: every value is cited to a paper or datasheet "
	                     "(docs/disturbance_param_sources.md) — sensor noise fixed at "
	                     "the ADIS16448 datasheet, plant uncertainty as the axis "
	                     "(L4A none / L4B 10%% / L4C 20%%, Molchanov's measured "
	                     "ceiling; 30%% is known-harmful). L1/L2/L3/L2D/L3D are "
	                     "DEPRECATED: unsourced magnitudes, and L2D/L3D add sensor "
	                     "dropout + observation latency that NO surveyed simulator "
	                     "models. Nothing measured on them is submission-grade")
	# Motor-fault experiment (docs/motor_fault_experiment.md): fixed single-motor
	# effectiveness loss, e.g. "1:0.3" = motor 2 at 30% effectiveness. Applied to
	# the disturbance's FIXED multiplier via evaluator.apply_motor_fault, so BOTH
	# training rollouts and scoring see the faulted plant. Requires a disturbance
	# level (the fault rides on the DisturbanceConfig).
	ap.add_argument("--motor-fault", type=str, default=None,
	                help="'idx:factor' fixed motor-effectiveness fault (needs --disturbance != OFF)")
	# Overactuated residual mode (Phase 2 — docs/OVERACTUATED_RESIDUAL_DESIGN.md).
	# Setting --geometry switches the run to N-rotor residual search: the sim
	# flies the (optionally perturbed) TRUE table via step_n, the WNN output is
	# a clamped residual on the allocator-LQR baseline, and ALL stages score
	# WITHOUT DAGGER training (empty memory = neutral residual; the GA learns
	# the mismatch through fitness). --lamarckian/--teacher* are unsupported here.
	ap.add_argument("--geometry", type=str, default=None,
	                choices=["octo-x", "canted-hex", "quad-plus"],
	                help="overactuated airframe preset (enables residual mode)")
	ap.add_argument("--geometry-cant", type=float, default=20.0,
	                help="canted-hex tilt (deg) about each arm")
	ap.add_argument("--geometry-tilt-err", type=float, default=0.0,
	                help="per-rotor tilt-error magnitude (deg, U(-m,m) seeded draws) on the TRUE table")
	ap.add_argument("--geometry-pos-err", type=float, default=0.0,
	                help="per-rotor position-error magnitude (m) on the TRUE table")
	ap.add_argument("--rotor-asym", type=float, default=0.0,
	                help="per-rotor thrust multiplier magnitude (1±m seeded draws) on the TRUE table")
	ap.add_argument("--alloc-scale", type=float, default=1.0,
	                help="residual gain on (wnn-0.5)")
	ap.add_argument("--alloc-clamp", type=float, default=0.15,
	                help="|residual| bound (the safety clamp)")
	ap.add_argument("--alloc-tau-max", type=float, default=0.144,
	                help="allocator-LQR per-axis torque authority (N*m)")
	# Initial-condition severity (match a curriculum stage, e.g. Stage A = 5/0.5/0.3).
	ap.add_argument("--body-rate", type=float, default=0.5, help="max initial body rate (rad/s)")
	ap.add_argument("--yaw-rate", type=float, default=0.3, help="max initial yaw rate (rad/s)")
	# Early-stop cadence: patience checks every check_interval gens (per-phase patience
	# set via --*-patience). Faster pace = smaller check_interval + smaller patience.
	ap.add_argument("--check-interval", type=int, default=10, help="gens between patience checks")
	# Magnitude-aware patience (controller fitness redesign (a),
	# docs/controller_fitness_patience_redesign.md). Default OFF → the early-stopper
	# watches the rank-WHM (comparable with the existing cohort + C10 sweep). When
	# set, it watches err°/stable% MAGNITUDE and recovers patience proportional to
	# real improvement, fixing the premature early-stop where a genuine
	# stable 20%→70% jump barely moved the rank objective. Selection is unchanged.
	# DEFAULT ON for the controller (01/07/2026): magnitude-aware is the right patience
	# for physical err°/stable% metrics; every driver already passed it. --no-... to opt out.
	ap.add_argument("--magnitude-aware-patience", action=argparse.BooleanOptionalAction, default=True,
	                help="Patience watches err°/stable° magnitude (not rank-WHM); recovers ∝ real gain. Default ON.")
	# 20/09/2026: patience watches pool[0] (rank 1 of the current pool = the
	# published genome) instead of the frozen `best`, whose z-score is not
	# comparable across generations. DEFAULT OFF = legacy, so a banked lineage
	# stays bit-comparable; turn on at a lineage boundary (both arms of an A/B).
	ap.add_argument("--patience-track-pool0", action=argparse.BooleanOptionalAction, default=False,
	                help="Magnitude patience watches pool[0]'s err/stable, not the frozen best's. Default OFF (legacy).")
	ap.add_argument("--universe-episodes", type=int, default=8)
	# Inner reward-gated train knobs (production: leave None → 8 rounds × 24 eps);
	# smoke tests pass tiny values to keep per-genome training under a few seconds.
	ap.add_argument("--rg-gate", choices=["improvement", "quantile", "off"], default="improvement",
	                help="DAgger episode gate (which student episodes are written): improvement = the "
	                     "legacy ratchet (reward >= running mean, default); quantile = reward >= the running "
	                     "--rg-gate-quantile; off = every episode. Under DAgger the labels are the teacher's, "
	                     "so the gate only picks which STATES are learned (cascade diagnosis 06/11/2026).")
	ap.add_argument("--rg-gate-quantile", type=float, default=0.5,
	                help="--rg-gate quantile: train on episodes at or above this running reward quantile.")
	ap.add_argument("--rg-rounds", type=int, default=None,
	                help="Reward-gated inner-train rounds (default: 8)")
	ap.add_argument("--rg-episodes-per-round", type=int, default=None,
	                help="Episodes per reward-gated round (default: 24)")
	ap.add_argument("--rg-eval-episodes", type=int, default=None,
	                help="Eval episodes within reward-gated (default: 20)")
	# Tilt curriculum of the DAgger TRAINER (27/09/2026). RewardGatedConfig ramps the
	# initial-tilt bound easy→full across rounds (8°→30°), and the per-round checkpoint
	# eval draws at full — while the scorer flies --tilt. These were never set from the
	# CLI; the defaults ARE the historical 8/30, so every recipe is unchanged unless it
	# passes them (a matched-regime arm sets 5/5).
	ap.add_argument("--rg-easy-tilt-deg", type=float, default=8.0,
	                help="DAgger trainer: round-0 initial-tilt bound (deg). Default 8 (historical).")
	ap.add_argument("--rg-full-tilt-deg", type=float, default=30.0,
	                help="DAgger trainer: last-round initial-tilt bound AND the per-round "
	                     "checkpoint eval's tilt (deg). Default 30 (historical).")
	# Training-only horizontal episode regime (09/11/2026, docs/ctrl_dres_failures.md idea
	# #4) — the --rg-*-tilt-deg pattern for the horizontal draw: the DAgger trainer (its
	# rollouts and per-round checkpoint eval) flies these; the GA fitness, held-out,
	# stage-select, threshold calibration and MEMORY recorder keep --xy-offset at rest.
	ap.add_argument("--train-xy-offset", type=float, default=None,
	                help="DAgger trainer: initial horizontal offset bound (m) per axis. Default "
	                     "None = --xy-offset (unchanged). Needs --translation --xy-offset > 0.")
	ap.add_argument("--train-init-vxy", type=float, default=0.0,
	                help="DAgger trainer: initial horizontal VELOCITY bound (m/s) per axis, "
	                     "U(-v, v) on vx and vy (controller ABI 48). Default 0 = at rest "
	                     "(unchanged; draws nothing). Needs --translation --xy-offset > 0.")
	ap.add_argument("--topk-per-neuron", type=int, default=None,
	                help="Beam-search top-K candidate addresses per neuron in the "
	                     "per-motor EDRA solve (default 4). ONLY bites at sn>0: a "
	                     "memoryless controller skips the solve entirely "
	                     "(controller.rs solve_motors=0), which is ~100%% of the "
	                     "measured 150x sn=8/sn=0 runtime gap. Lower = faster but "
	                     "considers fewer addresses per neuron, so it trades solve "
	                     "QUALITY for speed — a science knob, not a free one. "
	                     "Omitted leaves the default, so prior cohorts reproduce.")
	# Multi-objective fitness weights (29/05/2026). Defaults (err_sq=1.0, others=0)
	# reproduce single-objective behavior on integrated err². Setting any of
	# stable/jerk/mono > 0 switches to the harmonic-rank calculator (rank-based
	# weighted harmonic mean — mirrors IDS HARMONIC_RANK). Use --fit-weight-stable
	# to add stability ranking; --fit-weight-jerk and --fit-weight-mono are
	# RESERVED (metrics not yet populated by the eval path — calculator will
	# warn-once and ignore if used).
	ap.add_argument("--fit-weight-err-sq", type=float, default=1.0,
	                help="Weight on integrated err² in the harmonic-rank fitness (default 1.0).")
	ap.add_argument("--fit-weight-stable", type=float, default=0.0,
	                help="Weight on stable_rate (acc) in the harmonic-rank fitness (default 0). >0 activates multi-objective.")
	ap.add_argument("--fit-weight-jerk", type=float, default=0.0,
	                help="Weight on motor_jerk_mean. RESERVED (Metrics field not yet populated).")
	ap.add_argument("--fit-weight-mono", type=float, default=0.0,
	                help="Weight on mono_violations_total. RESERVED (Metrics field not yet populated).")
	ap.add_argument("--dob", dest="dhat_ff", action="store_true",
	                help="OUTPUT-SIDE disturbance observer: subtract clamp(d-hat/b) from the "
	                     "policy's motors each step, exactly as the mpcof teacher does "
	                     "(u = policy - d-hat/b) — the one line that makes it post 0.00 steady. "
	                     "The LUT is unchanged; the trim is downstream, which is why L1 "
	                     "(d-hat as an INPUT feature, refuted 4/4) does not settle this. "
	                     "Requires --dhat-b. ~6 flops/axis/step. Report as 'WNN + DOB'.")
	ap.add_argument("--dob-clamp", dest="dhat_ff_clamp", type=float, default=0.30,
	                help="Per-axis bound on the DOB feedforward d-hat/b (teacher default 0.30). "
	                     "b can be small, so an unclamped ratio could peg the actuator.")
	ap.add_argument("--delta-gamma", type=float, default=1.0,
	                help="Non-uniform delta alphabet: the decode's normalized offset t is "
	                     "shaped |t|^gamma before scaling to +/-delta_max. Same range, "
	                     "neutral, level count and FOOTPRINT — resolution concentrated near "
	                     "zero where the hold window lives. gamma=2 makes the finest step ~8x "
	                     "finer at 16 levels with no extra neurons (raising --levels to 64 "
	                     "costs 3x cells for an unreliable gain). 1.0 = the original "
	                     "piecewise-linear map, bit-identical.")
	ap.add_argument("--delta-label-scale", type=float, default=1.0,
	                help="DAgger LABEL SCALE (08/09/2026). The live trainer labels the output "
	                     "layer with the teacher's ABSOLUTE pwm floored to the 1/levels grid, "
	                     "so deviations under 0.0625 pwm (L=16) are labelled neutral (~85%% of "
	                     "mpcof's steps). s widens the deviation before flooring; pair with "
	                     "--delta-max delta_max/s to hold the loop gain 2*delta_max/(1-leak). "
	                     "1.0 = legacy label, bit-identical.")
	ap.add_argument("--dagger-label-delta", action=argparse.BooleanOptionalAction, default=False,
	                help="TRUE-DELTA DAgger label (08/09/2026): label the DELTA the teacher's "
	                     "target needs from the accumulator step() adds to (recorded per step "
	                     "at rollout), on the delta alphabet — no absolute-space dead zone. The "
	                     "label then depends on the accumulator: pair with --obs-pwm. sn=0 only. "
	                     "Default OFF = legacy absolute label, bit-identical.")
	ap.add_argument("--threshold-refit-from-student", action="store_true",
	                help="After the first GRID pass, roll out the grid winner, refit the "
	                     "thermometer on the STUDENT's own visited states (concatenated "
	                     "with the teacher pool), and RE-RUN the grid under the new "
	                     "ladder. The fitter otherwise rolls out PID, a better controller "
	                     "than the student, so the ladder under-covers the excursions the "
	                     "student actually makes — DAgger covariate shift in the input "
	                     "encoding, where training cannot repair it. Costs one extra GRID "
	                     "stage; the regrid is MANDATORY because a refit moves the address "
	                     "function and staleness every learned cell.")
	ap.add_argument("--threshold-refit-episodes", type=int, default=10,
	                help="Student rollout episodes for the refit (default 10, matching the "
	                     "teacher pool). Too few and the student's samples are swamped by "
	                     "the teacher's — measured, 2 samples/feature moved the ladder "
	                     "1.00x, i.e. the refit becomes a placebo that looks implemented.")
	ap.add_argument("--threshold-outer-quantile", type=float, default=None,
	                help="Coverage margin: outermost thermometer quantiles span "
	                     "[q, 1-q]. Default (None) keeps 1/(b+1), b/(b+1) — 0.111/0.889 at "
	                     "b=8, so ~22%% of the operating distribution saturates to an "
	                     "all-0/all-1 code BY CONSTRUCTION. 0.02 reaches into the tails "
	                     "(measured 1.35x wider ladder). Saturation costs recovery, not "
	                     "just precision: calib=5deg lost stable as well as steady, 2/2 seeds.")
	ap.add_argument("--threshold-calib-tilt", type=float, default=None,
	                help="Initial tilt (DEGREES) for the PID rollouts that calibrate the "
	                     "thermometer thresholds. Default: the run's own --tilt (calibrate on "
	                     "the regime you fly). Set NARROWER than --tilt to concentrate bins "
	                     "near zero where the hold/steady metric lives, at the cost of "
	                     "saturating the transient. Measured saturation vs a flown 5deg "
	                     "distribution: 30deg=11.3%% outside the ladder, 5deg=31.0%%, "
	                     "2.5deg=39.6%%, 1deg=59.1%% (1deg is over the cliff).")
	ap.add_argument("--stage-select-top-k", type=int, default=3,
	                help="How many genomes per stage enter the headline union ranking (default 3). "
	                     "All K x stages candidates are ranked in ONE population, so pop[0] — the "
	                     "genome that IS the published result — always competes, and the ranking is "
	                     "not compressed onto 3 rank slots. K also bounds what survives the "
	                     "orchestrator's population release (~120-330 MB/genome).")
	# Tail-aware stage-select (09/11/2026, docs/ctrl_dres_failures.md idea #3). Selection
	# only: never the GA fitness, never the test seeds (wnn.control.select_tail).
	ap.add_argument("--select-tail", choices=SELECT_TAIL_MODES, default="off",
	                help="Stage-select tail term. near_fail: count each candidate's val episodes "
	                     "that diverged or whose per-episode mean attitude error exceeds "
	                     "--select-tail-deg (GPU per-episode rows), and pick the headline by "
	                     "rank(fit) + rank(tail) — a near-miss proxy for the 1-in-1000 fails the "
	                     "mean-based fitness cannot see. p99 (pre-registered, "
	                     "docs/ctrl_select_tail_prereg.md): tail = 99th percentile (numpy "
	                     "inverted_cdf) of the per-episode error over ALL pooled val episodes, "
	                     "diverged = +inf, combined the same way. off (default) = unchanged selection.")
	ap.add_argument("--select-tail-deg", type=float, default=4.0,
	                help="near_fail bound (deg), in (0, 5): below the 5° stable bound so the "
	                     "count sees near-misses, not only fails. Default 4.0.")
	# CTRL-151 A3 (13/12/2026, wnn.control.hold_select, controller ABI 98): selection only, VAL only.
	ap.add_argument("--select-hold", choices=SELECT_HOLD_MODES, default="off",
	                help="Stage-select HOLD term (docs/ctrl151_hold_select_prereg.md). wobble: every val unit "
	                     "also flies the HOLD read (zero reference table, same unit seed), the Rust scorer "
	                     "returns each episode's 1-10 Hz steady tilt wobble (tilt_wobble_out), and the "
	                     "headline is picked by rank(fit) [+ rank(tail)] + rank(hold), hold = (diverged, "
	                     "mean wobble). gate (CTRL-159, docs/ctrl159_hold_gate_prereg.md): the same read as a VETO — "
	                     "the off-mode rank(fit) [+ rank(tail)] over the whole pool, the headline = its best "
	                     "candidate among those with no hover crash and wobble <= the median of the non-crashed "
	                     "(identical to off whenever the off-mode winner passes). Never the GA fitness, never "
	                     "the test seeds. off (default) = unchanged.")
	# CTRL-159 A2 (14/12/2026): the gate's pool.
	ap.add_argument("--select-hold-pool", choices=SELECT_HOLD_POOLS, default="topk",
	                help="CTRL-159 A2 (docs/ctrl159_hold_gate_prereg.md Amendment 1), with --select-hold gate only: "
	                     "full = the gate pool is the stage-select top-K union PLUS the rest of the LAST stage's "
	                     "carried population; every member flies the VAL hold read, the gate runs over the whole "
	                     "pool, and the off-mode selector (fit + rank(p99)) runs on the survivors (a vetoed extra "
	                     "member flies no tracking read). topk (default) = the top-K union (A1 / unchanged).")
	ap.add_argument("--select-screen", type=str, default="off", metavar="off|full[:M]",
	                help="CTRL-162 (wnn.control.select_screen), selection only: full:M = the pool is the stage-select "
	                     "top-K union PLUS the rest of the LAST stage's population; every member flies ONE batched "
	                     "VAL tracking read per unit, the pool is ranked by the run's rule (rank(fit) [+ rank(p99)]; "
	                     "with --select-hold gate over the gate's survivors), and only the top M (default 5) fly the "
	                     "full per-candidate read; headline = the best-R of those M. off (default) = unchanged.")
	# CTRL-118 (05/12/2026, wnn.control.stage_select_dedupe): selection only.
	ap.add_argument("--stage-select-dedupe", choices=STAGE_SELECT_DEDUPE_MODES, default="off",
	                help="Stage-select candidate pool: on = a genome listed by more than one "
	                     "stage (or twice in one stage's top-K) is scored and ranked ONCE, "
	                     "identity = genome.fingerprint() (shape + connectivity + cells digest); "
	                     "the first listed copy is kept. Copies otherwise enter the z-score "
	                     "median/MAD and the rank(fit)+rank(tail) sum twice. off (default) = "
	                     "unchanged selection.")
	# CTRL-121 (05/12/2026, wnn.control.val_track_periods): selection only.
	ap.add_argument("--track-val-T", default=None, metavar="T1,T2,..",
	                help="Stage-select VAL figure periods (s), e.g. 3.5,5.5: every val unit flies "
	                     "the figure-8 at EACH period (same unit = same ICs / weather / wear) and the "
	                     "candidate's val metrics and select-tail rows pool ALL units x periods. "
	                     "Selection only: GA-search fitness (randomised TRAIN fold), the trainer and "
	                     "the in-run TEST blocks are unchanged (they keep --track-eval-T). Needs "
	                     "--track fig8. Unset (default) = VAL flies --track-eval-T, unchanged.")
	# CTRL-120 (05/12/2026, wnn.ram.strategies.connectivity.population_dedupe): search.
	ap.add_argument("--ga-dedupe-population", choices=GA_DEDUPE_POPULATION_MODES, default="off",
	                help="GA stages: on = the carried population never holds two genomes with "
	                     "the same genome.fingerprint() (shape + connectivity + cells digest). "
	                     "The mu+lambda pool is deduped AFTER evaluation (Lamarckian write-back "
	                     "re-stamps cells) and BEFORE ranking, keeping the first copy (elites "
	                     "lead the pool); a pool left shorter than --pop is refilled with fresh "
	                     "evaluated offspring. off (default) = the legacy loop, where an "
	                     "offspring equal to an elite (or to another offspring after write-back) "
	                     "survives truncation as a second copy.")
	ap.add_argument("--val-units", type=int, default=DEFAULT_VAL_UNITS, metavar="N",
	                help="Stage-select val units per candidate (x --test-episodes each). Unit i "
	                     "= seeds.val + i, asserted disjoint from the test units and the "
	                     "train/test seeds (raw + fold pool seeds). Default 5 = the pre-flag list, "
	                     "bit-identical; N > 5 extends it (its first 5 are today's).")
	ap.add_argument("--recalc-headline", type=str, default=None, metavar="CKPT_DIR",
	                help="REPORT-ONLY re-selection: skip the search entirely, rebuild the "
	                     "stage candidates from the stage checkpoints in CKPT_DIR and re-run "
	                     "the val-based headline selection. Every other flag must match the "
	                     "original run (they define the episodes, the seeds and the scoring); "
	                     "nothing is trained and nothing is written. Added 17/08/2026 to "
	                     "re-headline runs flown while CONNECTIONS/BITS were excluded from "
	                     "the candidate pool, without re-flying a 4 h search. With --save-winner "
	                     "(CTRL-121) the re-picked genome is saved like a live headline.")
	ap.add_argument("--fit-weight-steady", type=float, default=0.0,
	                help="Weight on mean_steady_error_deg (mean attitude err over the last 20%% of steps) "
	                     "in the harmonic-rank fitness. The I-pressure term: isolates the steady-state "
	                     "offset only an integrator can kill. Default 0. >0 activates multi-objective.")
	# ⚠️ RENAMED 18/08/2026 — this flag USED to be the reward λ_alt. It is now a RANK
	# weight, and the reward term moved to --reward-lambda-alt. Passing an old λ value
	# (e.g. 16) here would make altitude swamp the rank; _validate_rank_weights refuses
	# anything > 1.0 and names the rename. See the sweep-ladder post-mortem: a rank is
	# SCALE-FREE, so it does not carry the metres↔radians conversion that tied λ_alt to
	# the capacity it was swept at.
	ap.add_argument("--fit-weight-alt", type=float, default=0.0,
	                help="Weight on mean_altitude_error_m in the harmonic-rank fitness — the "
	                     "altitude channel as its own RANK dimension. Being a rank, it is "
	                     "scale-free: metres never compete numerically with radians. Default 0. "
	                     "NOT the reward term — that is --reward-lambda-alt.")
	ap.add_argument("--fit-weight-pos", type=float, default=0.0,
	                help="Weight on mean_position_error_m in the harmonic-rank fitness — the "
	                     "horizontal channel as its own RANK dimension, same reasoning as "
	                     "--fit-weight-alt. Inert until --xy-offset > 0 arms stage 2 (with the "
	                     "channel unarmed the metric is a constant and every genome ties). "
	                     "Default 0. NOT the reward term — that is --reward-lambda-pos.")
	# Fitness aggregation (19/08/2026). Unset = the legacy split the banked runs
	# used: harmonic in-search + arithmetic stage-select. Set = ONE mode end-to-
	# end (grid ranking, GA elitism/incumbent, TS, stage-select) — the coherent
	# contract of the harmonic-vs-zscore fitness A/B. The math for all three
	# lives in ram_core::fitness (the wheel), not in Python.
	ap.add_argument("--fit-aggregation", choices=["harmonic", "arithmetic", "zscore", "desirability"],
	                default=None,
	                help="Rank-combine aggregation, applied EVERYWHERE when set: harmonic = "
	                     "legacy WHM (specialist-friendly: dominated by the best weighted "
	                     "rank); arithmetic = every rank hurts in proportion to its weight; "
	                     "zscore = winsorized robust z — magnitude-aware, 1st by 13° no "
	                     "longer counts the same as 1st by 0.1°. Unset = harmonic in-search "
	                     "+ arithmetic stage-select (the legacy/banked behavior).")
	ap.add_argument("--gate-stable", type=float, default=None,
		help="Viability gate: minimum stable_rate FRACTION (0.70 = 70%%). Set with "
		     "--gate-err or not at all. Candidates below the gate rank behind every "
		     "flyer, ordered by how close they are to flying (Deb's rules); flyers "
		     "rank by the base combine over the FLYING SUBSET only. Applies to all "
		     "three sites: search, stage-select, grid. Approved 21/08/2026: 0.70.")
	ap.add_argument("--gate-err", type=float, default=None,
		help="Viability gate: maximum mean attitude error in DEGREES. Set with "
		     "--gate-stable or not at all. Approved 21/08/2026: 8.0.")
	# MAD FLOOR (23/09/2026). DEFAULT OFF = legacy, byte-identical: it changes
	# which genome the combine crowns, so it belongs to a lineage boundary with
	# BOTH arms carrying it, never to a live A/B.
	ap.add_argument("--zrank-mad-floor", action=argparse.BooleanOptionalAction, default=False,
	                help="Floor the zscore robust scale at each metric's MEASURED noise "
	                     "(stable 1.1pp, steady 0.18deg — the CRN pool-noise SEM). The clamp "
	                     "bounds the tail; this bounds the denominator, so a near-saturated "
	                     "column with a collapsing MAD can no longer dominate. Default OFF.")
	ap.add_argument("--zrank-pos-floor", default=None,
	                help="CTRL-48 (15/11/2026): floor the zscore robust scale of the POS column ONLY at its "
	                     "measured comparison noise, in metres, or `auto` = the measured POS_SCALE_FLOOR_M. "
	                     "Applies wherever the ZRank combine runs: the grid ranking, the GA/TS pool ranking "
	                     "and stage-select. Below the floor two genomes' pos values count as a tie-in-noise "
	                     "instead of clamping at +-zrank_clamp. Independent of --zrank-mad-floor (which has "
	                     "no pos entry). Unset (default) = byte-identical.")
	ap.add_argument("--fit-pos-metric", choices=["pos", "hold"], default="pos",
	                help="CTRL-48 block 10b (Luiz 15/11/2026): which metric the fitness POS column ranks "
	                     "(weight --fit-weight-pos). pos (default) = the whole-episode mean 3-D position error, "
	                     "byte-identical; hold = the hold-window (t >= 0.8*steps) mean 3-D position error "
	                     "(pos_hold). Applies wherever the ZRank combine runs: grid ranking, GA/TS pool "
	                     "ranking and stage-select. --zrank-pos-floor auto follows the column. A candidate "
	                     "with no hold-window value (every episode diverged before the window) ranks last "
	                     "on the column.")
	ap.add_argument("--zrank-clamp", type=float, default=3.0,
	                help="Winsorization bound for --fit-aggregation zscore: per-metric robust "
	                     "z is clamped to ±this, so no single dimension can capture the score "
	                     "however extreme the outlier (the λ_alt lesson). Default 3.0.")
	_add_refine_args(ap)
	# Parallelism — the ControllerEvaluator's per-genome ThreadPool. Defaults to
	# 1 inside ControllerEvaluator (no concurrency), which leaves 15/16 cores
	# idle when the GA evaluates 200+ genome populations. 4-8 is the sweet spot
	# on the M4 Max (16 cores, leaves headroom for Rayon-inside-step + the IDS
	# worker on RAYON_NUM_THREADS=3). Found 29/05/2026 during c-mix-4 RCA.
	ap.add_argument("--fit-weight-effort", type=float, default=0.0,
	                help="Σu² allocation-efficiency rank weight (mean per-step Σ pwm²; "
	                     "the overactuated Phase-3 term — misallocation costs effort, "
	                     "not attitude error, on planar airframes; 0 = off)")
	ap.add_argument("--train-workers", type=int, default=4,
	                help="ControllerEvaluator.max_train_workers; 4 = sweet spot on M4 Max with IDS worker co-resident")
	# Plan A → Plan B chaining: save the final (post-memory) genome to disk so
	# run_memory_refinement.py can load it and refine its cells under a new
	# fitness weight schema (e.g. stability-dominant). Pickle, not JSON, because
	# the genome graph contains MemoryPayload + RecurrentArchShape nested
	# dataclasses; pickle is one-line, JSON would need custom encoders.
	ap.add_argument("--test-seed", type=int, default=None,
		help="TEST seed (the SeedSet's test partition): after the run, re-eval the final winner "
		     "on this fresh seed (must differ from the train/select seed). The honest paper "
		     "number. Unset = no single-seed test eval (the SeedSet derives a test seed that "
		     "is only kept disjoint from the val units).")
	ap.add_argument("--test-seeds", type=int, nargs="+", default=None,
		help="MULTI-SEED test: re-eval the stage winner on EACH of these fresh seeds and "
		     "report mean±std (robust to the single-seed eval variance). Overrides --test-seed "
		     "when set. The honest, seed-robust paper number.")
	ap.add_argument("--test-episodes", type=int, default=None,
		help="Episodes for the per-stage TEST eval only (default: --eval-episodes). "
		     "The test eval runs once per stage, so it can afford far more episodes than "
		     "the per-generation search eval — de-quantizes the reported stable%%.")
	ap.add_argument("--holdout-pop-sample", type=int, default=8,
		help="Held-out eval scores the winner + this many sampled genomes (default 8). "
		     "The RESULT is always the winner; the rest are a descriptive (leak-guarded, "
		     "not-selected) stat, so scoring the whole population at test-episodes is ~Nx "
		     "waste. 0 = score the full final population (legacy behavior).")
	ap.add_argument("--save-winner", type=str, default=None,
	                help="Path to pickle the final-stage winner + FULL FINAL POPULATION "
	                     "(spec + best_genome + all evolved genomes + cells + provenance). "
	                     "For Plan B chain: pair Plan A's --save-winner X with "
	                     "tests/run_memory_refinement.py --load-winner X — Plan B seeds "
	                     "its GA from Plan A's evolved pool (not random init).")
	# Per-stage checkpoint save (added 30/05/2026 after Plan A v1 lost 5.5h of
	# work in an OOM-triggered reboot mid-Stage-3). When set, writes
	# {DIR}/stage{N}_{name}.pkl after each stage completes. Same pickle schema
	# as --save-winner, so any stage checkpoint is loadable by
	# run_memory_refinement.py for analysis or re-launch.
	ap.add_argument("--save-stage-checkpoints", type=str, default=None,
	                help="Directory: dump per-stage pickle after each phase finishes. "
	                     "Survives reboots — Plan B / future re-launches can load any "
	                     "intermediate stage.")
	# Periodic IN-STAGE checkpoint (crash protection during a stage). Adaptive
	# wall-clock cadence (shared SaveCadence): a slow gen (e.g. NEURONS ~40 min/gen)
	# trips the budget every gen → saves every gen; fast gens throttle to
	# --checkpoint-max-interval. Bounds work lost to a hard crash (no signal) to
	# ~one slow gen. Writes to the stage save_path; needs --save-winner or
	# --save-stage-checkpoints to have a path. Set 0 to save EVERY gen regardless
	# of cost; large value (or absence of a save path) effectively disables it.
	ap.add_argument("--checkpoint-target-loss-seconds", type=float, default=300.0,
	                help="Adaptive in-stage save: max wall-clock seconds to risk losing "
	                     "on a hard crash. Default 300 (5 min). 0 = save every gen.")
	ap.add_argument("--checkpoint-max-interval", type=int, default=10,
	                help="Hard cap on generations between in-stage saves (fast-gen throttle). Default 10.")
	# K-fold cross-validation for the controller GA fitness eval (added
	# 30/05/2026 after Plan A v1 Stage-1 showed 3.65° / 10pp generalization
	# gap from single-pool episode overfit). K=1 reproduces legacy behavior.
	# CRN fitness (03/09/2026, Luiz). DEFAULT ON: every genome is scored on ALL K
	# pools every generation and trains on the SAME fold seeds, so the fitness is a
	# deterministic function of the genome and elites' cached scores are honest.
	# --no-score-crn = the 30/05 per-generation pool ROTATION, under which an elite
	# kept its lucky-pool number for the whole stage (measured: 5-gen CONNECTIONS
	# stages flat at (=) while the population's held-out moved 50pp). Search-only:
	# the held-out report evaluators never see this flag.
	ap.add_argument("--score-crn", action=argparse.BooleanOptionalAction, default=True,
	                help="Common-random-numbers fitness: score every genome on all K pools every "
	                     "generation + shared training seeds (default ON; --no-score-crn = legacy "
	                     "per-generation pool rotation).")
	ap.add_argument("--num-eval-folds", type=int, default=5,
	                help="K episode pools per genome eval. DEFAULT 5 (project rule: kfold always "
	                     "5, never 1). For the lamarckian/adaptation path the K folds ACCUMULATE "
	                     "into one controller (cells compound via warm-start chaining — "
	                     "_train_genome_accumulate); folds are random episode seeds, not a finite "
	                     "partition, so this is 'more rollouts', not a CV leak. K=1 only for debug. "
	                     "See docs/controller_kfold_design.md + CLAUDE.md 'K-fold: Always 5'.")
	# Resume from emergency dump (added 31/05/2026). The dump pickle is written
	# by the SIGTERM handler at the next safe GA gen boundary; it captures the
	# current stage's spec + population + best genome. Use --resume-mode to
	# choose whether to continue the dumped stage or skip to the next.
	ap.add_argument("--resume-from-emergency", type=str, default=None,
	                help="Path to an emergency-dump checkpoint (written by _wire_cancel, see _stage_emergency_path). "
	                     "When set, Stage 0 (grid) is skipped and the run starts at the "
	                     "stage selected by --resume-mode.")
	ap.add_argument("--resume-mode", type=str, default="same",
	                choices=["same", "next"],
	                help="'same' (default): continue the dumped stage from its dumped "
	                     "population. 'next': skip the dumped stage and warm-start the "
	                     "next stage from the dumped population/best_genome. 'next' also "
	                     "accepts a stage's FINAL checkpoint (stageN_<name>.yaml.gz — what "
	                     "scripts/pick_resume_point.py picks when stage N finished and N+1 "
	                     "never dumped); on MEMORY's it is publish-only (held-outs + "
	                     "stage-select + winner save, no GA). Every stage finished before "
	                     "the resume point is reloaded from --save-stage-checkpoints into "
	                     "stage-select and the per-stage report; a missing one refuses.")
	ap.add_argument("--seed-winner", type=str, default=None,
	                help="Path to a saved winner.yaml.gz (a controller checkpoint). "
	                     "CURRICULUM warm-start (E5.2): skip the grid and start the "
	                     "NEURONS stage from this winner's architecture + trained memory "
	                     "+ FULL final population, then run the pipeline under THIS run's "
	                     "--disturbance. Use e.g. an L1-trained winner to fine-tune under "
	                     "L2 (train in the rain, refine in the storm). Mutually exclusive "
	                     "with --resume-from-emergency.")
	ap.add_argument("--seed-winner-stage", type=str, default="neurons",
	                choices=["neurons", "bits", "connections", "memory"],
	                help="Which stage the --seed-winner warm-start begins at (grid always "
	                     "skipped). The chain runs from that stage → MEMORY under --disturbance. "
	                     "'neurons' (default, E5.2): full arch re-search (sn varies). "
	                     "'connections': FREEZE neuron-count + bit-width, vary only connectivity "
	                     "(synaptogenesis) — with --lamarckian this DAGGER-retrains the cells "
	                     "under the storm while the core arch is frozen (the true 'fine-tune the "
	                     "L1 shape' test). 'memory': skip straight to the value-GA MEMORY stage "
	                     "which does NOT DAGGER-train — this measures RAW L1→L2 transfer, not "
	                     "fine-tuning (score_genomes on frozen cells).")

	# Seed plumbing (3-way + multi-run, matches run_ga_memory.py / run_mlp_ga.py).
	ap.add_argument("--seed", type=int, default=42, help="legacy single-seed (used when base-seed unset)")
	ap.add_argument("--base-seed", type=int, default=None,
	                help="Master seed for the 3-way SeedSet protocol; default = UTC timestamp.")
	ap.add_argument("--runs", type=int, default=1)
	ap.add_argument("--train-seed", type=int, default=None)
	ap.add_argument("--val-seed", type=int, default=None)
	return ap


def _add_refine_args(ap) -> None:
	"""CTRL-58 staged-refinement flags (wnn.control.refine_config). All default OFF:
	without --refine-fitness / --refine-select nothing is built (bit-identical)."""
	f = lambda name, default, text: ap.add_argument(name, type=float, default=default, help=text)
	ap.add_argument("--refine-fitness", action="store_true",
	                help="CTRL-58: switch the GA, one-way, to the refinement fitness (ZRank over "
	                     "steady/reward/tail/pos behind a tightened stable/err/steady/pos gate) when "
	                     "the TRAIN-pool trigger holds or --refine-trigger-stage starts. Default OFF.")
	f("--refine-trigger-frac", 0.80, "Trigger: fraction of the TRAIN pool that must meet all four bounds.")
	f("--refine-trigger-stable", 1.00, "Trigger: stable_rate FRACTION >= this.")
	f("--refine-trigger-err", 1.5, "Trigger: mean attitude err (deg) <= this.")
	f("--refine-trigger-steady", 1.0, "Trigger: steady err (deg) <= this.")
	f("--refine-trigger-pos", 0.40, "Trigger: pos (m, the --fit-pos-metric column) <= this.")
	ap.add_argument("--refine-trigger-gens", type=int, default=2,
	                help="Trigger: consecutive generations the condition must hold (K).")
	ap.add_argument("--refine-trigger-stage", default="memory",
	                choices=["neurons", "bits", "connections", "memory", "none"],
	                help="Trigger: also fire at the start of this stage (none = population only).")
	f("--refine-gate-stable", 0.99, "Refinement gate: stable_rate FRACTION >= this.")
	f("--refine-gate-err", 1.5, "Refinement gate: err (deg) <= this.")
	f("--refine-gate-steady", 1.0, "Refinement gate: steady (deg) <= this.")
	f("--refine-gate-pos", 0.40, "Refinement gate: pos (m) <= this.")
	f("--refine-w-steady", 0.50, "Refinement weight: steady.")
	f("--refine-w-reward", 0.25, "Refinement weight: reward (err²).")
	f("--refine-w-tail", 0.15, "Refinement weight: per-episode err p99 tail (needs a scorer row; "
	                           "refused > 0 until it lands — pass 0).")
	f("--refine-w-pos", 0.10, "Refinement weight: pos (with --zrank-pos-floor).")
	f("--refine-w-mid", 0.0, "Refinement weight: mid-window mean err, 15%%..80%% of the steps (0.3-1.6 s; "
	                         "ABI 60 scorer row 19, docs/ctrl58_a2_prereg.md Amendment 19/11). "
	                         "0 (default) = column absent, bit-identical.")
	f("--refine-patience-steady-floor", 0.15,
	  "After the switch magnitude patience also watches steady, floored at this (deg).")
	ap.add_argument("--refine-select", action="store_true",
	                help="CTRL-58: stage-select ranks on the refinement score + the p99 tail "
	                     "(needs --select-tail p99). Independent of --refine-fitness. Default OFF.")


def _validate_rank_weights(args) -> None:
	"""Refuse a reward λ passed to a RANK weight — the 18/08/2026 rename's tripwire.

	`--fit-weight-alt` USED to be the reward λ_alt and was routinely passed as 16.
	It is now a rank weight, where every other member of the C10/S16 family lives in
	[0, 1]. A stale caller passing 16 would not crash: altitude would simply take
	~94% of the rank mass and every genome would be selected on altitude alone —
	silent, and exactly the failure the rename exists to prevent. So bound it and
	name the rename in the error."""
	for flag, value, reward_twin in (
		("--fit-weight-alt", getattr(args, "fit_weight_alt", 0.0), "--reward-lambda-alt"),
		("--fit-weight-pos", getattr(args, "fit_weight_pos", 0.0), "--reward-lambda-pos"),
	):
		if float(value) > 1.0:
			raise SystemExit(
				f"{flag}={value} is out of range for a RANK weight (expected 0..1, "
				f"like every other --fit-weight-*).\n"
				f"RENAMED 18/08/2026: {flag} used to be the REWARD lambda and took "
				f"values such as 16. That term is now {reward_twin}.\n"
				f"  • want the reward term back?   {reward_twin} {value}\n"
				f"  • want the rank dimension?     {flag} 0.10   (a weight, not a lambda)\n"
				f"Why: a lambda multiplies metres against radians inside the reward, so its "
				f"tuned value is bound to the capacity it was swept at. A rank is scale-free.")


def fitness_pools_label(args) -> str:
	"""The pool scheme the search scores under — printed in the run header AND
	stamped into the provenance line, from one place so they cannot disagree."""
	if args.score_crn:
		return f"CRN(all {args.num_eval_folds} pools/gen)"
	return "rotation(1 pool/gen)"


# Default linear rotor-drag coefficient k_d (1/s) for the ~39 g cf21_brushless (ABI 32 model:
# a = −R·D·Rᵀ·v, D = diag(k_d, k_d, ~0) — Faessler, Franchi & Scaramuzza RA-L 2018; Svacha, Mohta &
# Kumar ICUAS 2017). SOURCE: Folk 2026 (UPenn PhD thesis, arXiv:2604.00343, docs/papers/
# folk2026_wind_inference_thesis.md) — the only FREE-FLIGHT identification on a Crazyflie 2.1-Brushless:
# per-rotor kd = 5.09e-6 at 57 g -> k_d = kd·Σηi/m = 0.647 1/s; Σηi ∝ √m at hover, so k_d ∝ 1/√m ->
# 0.647·√(57/39.3) = 0.78 1/s at our 39.3 g. Caveats: the lateral fit includes parasitic drag, no
# uncertainty is given; Förster 2015 (rotor-only, CF2.0) gives ~0.25. Was a 0.3 placeholder until the
# CTRL-8 pop-50 sweep (k_d 0.78/0.5/0.25/0, 03/11/2026, Luiz "use 0.78 if supported").
DEFAULT_ROTOR_DRAG = 0.78

# ITEM I (ABI 35, Luiz 05/11/2026): AIRFRAME-BOUND MOTOR LAG. Under --translation (the real-life
# plant) a run that does not pass --motor-lag-s flies its airframe's MEASURED motor lag, in our
# Molchanov eq. (7) convention T = 2% settling time = 4·tau (AttitudeSim::apply_motor_lag).
#   cf21_brushless: T = 0.20 s. SOURCE: Gräfe, Scherer, Hönig & Trimpe, "How to Model Your
#     Crazyflie Brushless", IEEE ICRA 2026, arXiv:2603.05944 (docs/papers/
#     grafe2026_model_crazyflie_brushless.md) — the only measurement on the CF 2.1 Brushless:
#     in-flight motor command vs rotor RPM (custom IR deck), first-order fit, Table II "T = 50 ms"
#     (a TIME CONSTANT tau) -> 4 × 0.050 = 0.20 s. Caveats: no CI; their DR band ±20% puts tau in
#     [40, 60] ms -> T in [0.16, 0.24] s.
#   cf2x_firmware: T = 0.26 s. SOURCE: Förster 2015 (ETH BSc thesis, CF 2.0 system identification;
#     docs/papers/forster2015_crazyflie2_sysid.md) §3.4 — one brushed motor on a load cell,
#     command->thrust, recommended H2(z) pole 0.9695404 at Ts = 2 ms -> tau = -Ts/ln(pole) =
#     0.0647 s (Eschmann et al. 2024, arXiv:2404.07837, quote "0.065 s") -> 4 × 0.065 = 0.26 s.
#     Caveats: latency not compensated, no uncertainty, command->thrust not rpm.
# Any OTHER airframe under --translation has no measured value here: refused unless --motor-lag-s
# is given. Explicit opt-out (axis F's lag-off arm): --motor-lag-s 0 or --no-motor-lag. Without
# --translation nothing changes (0 unless given — every attitude-only run reproduces).
#   x500_sitl (CTRL-86 S1, ABI 65): ASYMMETRIC — up T = 0.05 s, down T = 0.10 s. SOURCE: PX4-Autopilot
#     v1.16.0 / PX4-gazebo-models e05f4312 models/x500/model.sdf <timeConstantUp> 0.0125 s and
#     <timeConstantDown> 0.025 s (gz MulticopterMotorModel, first order on rotor VELOCITY; our
#     filter acts on pwm ∝ ω, the same filter) -> 4 × tau. An entry is (T, src) or, asymmetric,
#     (T_up, T_down, src); resolve_motor_lag returns T_up and resolve_motor_lag_down T_down.
AIRFRAME_MOTOR_LAG_S = {
	"cf21_brushless": (0.20, "grafe2026"),
	"cf2x_firmware": (0.26, "forster2015"),
	"x500_sitl": (0.05, 0.10, "px4_v1.16.0_gz_x500"),
}

# CTRL-86 S2 (ABI 65): AIRFRAME-BOUND ARMED-IDLE FLOOR under --translation. x500_sitl: 0.15 = PX4
# v1.16.0 ROMFS 4001_gz_x500 SIM_GZ_EC_MIN 150 / SIM_GZ_EC_MAX 1000 rad/s (gz_bridge publishes the ESC
# output as rotor velocity; sim pwm = omega / omega_max). Airframes not listed have no floor (cf21:
# 0, every banked run reproduces).
AIRFRAME_PWM_MIN = {
	"x500_sitl": (0.15, "px4_v1.16.0_SIM_GZ_EC_MIN"),
}


def _airframe_lag_entry(airframe) -> tuple:
	"""(T_up, T_down or 0, src) of an AIRFRAME_MOTOR_LAG_S entry (either form)."""
	e = AIRFRAME_MOTOR_LAG_S[airframe]
	return (e[0], 0.0, e[1]) if len(e) == 2 else e


def resolve_motor_lag(translation: bool, airframe, motor_lag_s, no_motor_lag: bool) -> tuple:
	"""(T seconds, source tag) for the plant's motor lag — the ONE resolver every
	entry point uses (phased_ga, the rival/rescore scripts via episode_config_from_args,
	compute_baselines). `motor_lag_s` None = not given on the command line."""
	if no_motor_lag:
		if motor_lag_s not in (None, 0.0):
			raise SystemExit("--no-motor-lag contradicts --motor-lag-s > 0.")
		return 0.0, "opt-out"
	if motor_lag_s is not None:
		lag = float(motor_lag_s)
		if not math.isfinite(lag) or lag < 0.0:
			raise SystemExit(f"--motor-lag-s must be finite and >= 0 s (got {motor_lag_s}); it is "
			                 "Molchanov's 2% settling time T = 4·tau.")
		return lag, ("explicit" if lag > 0.0 else "opt-out")
	if not translation:
		return 0.0, "off"
	if airframe not in AIRFRAME_MOTOR_LAG_S:
		raise SystemExit(
			f"--translation flies the real-life plant, whose motor lag is airframe-bound, and "
			f"airframe {airframe!r} has no measured lag (known: {sorted(AIRFRAME_MOTOR_LAG_S)}). "
			f"Pass --motor-lag-s T explicitly (or --no-motor-lag to fly lag-free).")
	lag, _, src = _airframe_lag_entry(airframe)
	return lag, f"airframe:{src}"


def resolve_motor_lag_down(translation: bool, airframe, lag_s: float, lag_source: str,
                           motor_lag_down_s) -> float:
	"""CTRL-86 S1: the spin-down settling time (0 = symmetric) for the RESOLVED spin-up time
	`lag_s` / `lag_source` (resolve_motor_lag). Explicit --motor-lag-down-s wins; else the
	airframe's down value when the lag itself came from that airframe; else symmetric (an
	explicit --motor-lag-s never inherits an airframe's down time)."""
	if motor_lag_down_s is not None:
		down = float(motor_lag_down_s)
		if not math.isfinite(down) or down < 0.0:
			raise SystemExit(f"--motor-lag-down-s must be finite and >= 0 s (got {motor_lag_down_s}).")
		if down > 0.0 and not lag_s > 0.0:
			raise SystemExit("--motor-lag-down-s needs a motor lag (--motor-lag-s > 0 or an "
			                 "airframe-bound lag): a spin-down time on a lag-free plant is inert.")
		if down > 0.0 and not translation:
			raise SystemExit("--motor-lag-down-s requires --translation (the real-life plant).")
		return down
	if lag_source.startswith("airframe:") and airframe in AIRFRAME_MOTOR_LAG_S:
		return _airframe_lag_entry(airframe)[1]
	return 0.0


def resolve_pwm_min(translation: bool, airframe, pwm_min) -> tuple:
	"""CTRL-86 S2: (idle floor, source tag). Explicit --pwm-min wins; else the airframe's floor
	under --translation; else 0 (cf21 and every attitude-only run)."""
	if pwm_min is not None:
		p = float(pwm_min)
		if not math.isfinite(p) or not 0.0 <= p < 1.0:
			raise SystemExit(f"--pwm-min must be an idle floor in [0, 1) (got {pwm_min}).")
		if p > 0.0 and not translation:
			raise SystemExit("--pwm-min requires --translation (the real-life plant).")
		return p, ("explicit" if p > 0.0 else "opt-out")
	if translation and airframe in AIRFRAME_PWM_MIN:
		p, src = AIRFRAME_PWM_MIN[airframe]
		return p, f"airframe:{src}"
	return 0.0, "off"


def _resolve_motor_lag_args(args) -> None:
	"""Resolve args.motor_lag_s / motor_lag_down_s / pwm_min IN PLACE (idempotent: the source
	is remembered)."""
	if getattr(args, "motor_lag_source", None) is not None:
		return
	tr, af = bool(getattr(args, "translation", False)), getattr(args, "airframe", None)
	args.motor_lag_s, args.motor_lag_source = resolve_motor_lag(
		tr, af, getattr(args, "motor_lag_s", None), bool(getattr(args, "no_motor_lag", False)))
	args.motor_lag_down_s = resolve_motor_lag_down(
		tr, af, args.motor_lag_s, args.motor_lag_source, getattr(args, "motor_lag_down_s", None))
	args.pwm_min, args.pwm_min_source = resolve_pwm_min(tr, af, getattr(args, "pwm_min", None))


def actuator_token(args) -> str:
	"""Provenance actuator= value: "down=<T>s" and/or "idle=<p>" ("" = the ABI-64 actuator)."""
	down, floor = float(getattr(args, "motor_lag_down_s", 0.0) or 0.0), float(getattr(args, "pwm_min", 0.0) or 0.0)
	parts = ([f"down={down:g}s"] if down > 0.0 else []) + ([f"idle={floor:g}"] if floor > 0.0 else [])
	return ",".join(parts)


def resolve_abi32_plant(args) -> None:
	"""Resolve the ABI-32 real-life plant flags IN PLACE (idempotent): concrete
	args.imu_specific_force (bool), args.rotor_drag (float), args.obs_att_estimator
	(bool). Real-life defaults under --translation; legacy without. Refuses the
	combinations that would be silently inert or fly a tilt-blind controller."""
	tr = bool(getattr(args, "translation", False))
	isf, incl = getattr(args, "imu_specific_force", None), bool(getattr(args, "imu_inclinometer", False))
	if isf and incl:
		raise SystemExit("--imu-specific-force and --imu-inclinometer are mutually exclusive.")
	isf = (tr and not incl) if isf is None else bool(isf)
	k_d = getattr(args, "rotor_drag", None)
	if getattr(args, "no_rotor_drag", False):
		if k_d not in (None, 0.0):
			raise SystemExit("--no-rotor-drag contradicts --rotor-drag > 0.")
		k_d = 0.0
	k_d = (DEFAULT_ROTOR_DRAG if tr else 0.0) if k_d is None else float(k_d)
	if not math.isfinite(k_d) or k_d < 0.0:
		raise SystemExit(f"--rotor-drag must be finite and >= 0 (1/s), got {k_d}")
	if (isf or k_d > 0.0) and not tr:
		raise SystemExit("--imu-specific-force / --rotor-drag require --translation: both act "
		                 "on the translational dynamics and would be silently inert without it.")
	att_feats = any(getattr(args, n, False) for n in
	                ("obs_tilt_p", "obs_tilt_i", "obs_peraxis_p", "obs_peraxis_i"))
	est = getattr(args, "obs_att_estimator", None)
	est = (isf and att_feats) if est is None else bool(est)
	if est and not att_feats:
		raise SystemExit("--obs-att-estimator needs an attitude feature (--obs-tilt-p/i or "
		                 "--obs-peraxis-p/i): no feature would read the estimate.")
	if isf and not est and not getattr(args, "force_blind_attitude", False):
		raise SystemExit("the specific-force IMU carries no tilt, so a controller without "
		                 "--obs-att-estimator cannot see its own attitude. Refusing to fly it; "
		                 "pass --force-blind-attitude to override, or --imu-inclinometer "
		                 "--no-rotor-drag for the ABI-31 plant.")
	args.imu_specific_force, args.rotor_drag, args.obs_att_estimator = isf, k_d, est
	_resolve_motor_lag_args(args)


# CTRL-46 (ABI 46): the controller's write rules, in the IDS vocabulary
# (ids_write_rule / ids_vote_share). "last" = the controller's own direct write
# (ram_core WriteRule::LastWrite for BINARY/TERNARY/PLN, the nudge for QUAD).
CONTROLLER_WRITE_RULES = ("last", "vote")
DAGGER_LABEL_ATTITUDES = ("true", "estimate")


def resolve_ctrl46_args(args) -> None:
	"""CTRL-46 (ABI 46): validate --write-rule / --vote-share / --dagger-label-attitude /
	--obs-att-bias-pred IN PLACE (args._vote_share = the snapped θ or None). Run after
	resolve_abi32_plant (it reads the resolved obs_att_estimator). The vote gates are
	the IDS ones (ids_param_resolution.require_vote_mode / validate_vote_share), so a
	θ or a mode is accepted here exactly when an IDS flow would accept it."""
	from wnn.ram.experiments.ids_param_resolution import require_vote_mode, validate_vote_share
	rule = getattr(args, "write_rule", "last")
	if rule not in CONTROLLER_WRITE_RULES:
		raise SystemExit(f"--write-rule {rule!r}: expected one of {list(CONTROLLER_WRITE_RULES)}")
	theta = getattr(args, "vote_share", None)
	args._vote_share = None
	try:
		if rule == "vote":
			require_vote_mode(getattr(args, "memory_mode", "QUAD_WEIGHTED"), "--write-rule")
		if theta is not None:
			if rule != "vote":
				raise ValueError(f"--vote-share={theta!r} is only valid with --write-rule vote")
			args._vote_share = validate_vote_share(theta, "--vote-share")
	except ValueError as e:
		raise SystemExit(str(e))
	if rule == "vote" and bool(getattr(args, "protect_learned", False)):
		raise SystemExit("--write-rule vote refuses protect_learned (a tally has no learned cell to protect).")
	label = getattr(args, "dagger_label_attitude", "true")
	if label not in DAGGER_LABEL_ATTITUDES:
		raise SystemExit(f"--dagger-label-attitude {label!r}: expected one of {list(DAGGER_LABEL_ATTITUDES)}")
	if label == "estimate":
		if not getattr(args, "obs_att_estimator", False):
			raise SystemExit("--dagger-label-attitude estimate builds the label from the student's Mahony "
			                 "estimate — it needs --obs-att-estimator (the attitude the student observes).")
		if getattr(args, "expert_drives", False):
			raise SystemExit("--dagger-label-attitude estimate refuses --expert-drives: the teacher would "
			                 "fly its estimate-built label, changing the trajectory, not only the label.")
	if getattr(args, "obs_att_bias_pred", False):
		if not getattr(args, "obs_att_estimator", False):
			raise SystemExit("--obs-att-bias-pred predicts the Mahony estimator's bias: it needs "
			                 "--obs-att-estimator.")
		if not getattr(args, "obs_vel_xy", False):
			raise SystemExit("--obs-att-bias-pred is driven by the horizontal velocity the student "
			                 "already reads: it needs --obs-vel-xy (no new signal is allowed in).")


def resolve_yaw_channel_args(args) -> None:
	"""ARM 2/3 (12/11/2026): refuse an out-of-range --yaw-integral-leak, and a yaw flag on a
	run with no yaw-error input to act on (it would silently no-op)."""
	leak = getattr(args, "yaw_integral_leak", None)
	if leak is not None and not 0.0 < float(leak) <= 1.0:
		raise SystemExit(f"--yaw-integral-leak {leak}: must be in (0, 1]")
	yaw_p = getattr(args, "obs_yaw_err", False) or (getattr(args, "obs_peraxis_p", False) and getattr(args, "obs_peraxis_yaw", False))
	yaw_i = getattr(args, "obs_yaw_err_i", False) or (getattr(args, "obs_peraxis_i", False) and getattr(args, "obs_peraxis_yaw", False))
	if leak is not None and not yaw_i:
		raise SystemExit("--yaw-integral-leak needs a yaw integral input: --obs-yaw-err-i (or "
		                 "--obs-peraxis-i with --obs-peraxis-yaw).")
	resolve_block10_args(args)
	if getattr(args, "yaw_centred_ladder", False) and not (yaw_p or yaw_i):
		raise SystemExit("--yaw-centred-ladder needs a yaw-error input: --obs-yaw-err / --obs-yaw-err-i "
		                 "(or --obs-peraxis-p/-i with --obs-peraxis-yaw).")
	resolve_yaw_integral_ladder_args(args)
	resolve_yaw_lead_args(args)


def resolve_yaw_lead_args(args) -> None:
	"""CTRL-80: refuse --obs-yaw-lead on a run it cannot act on as specified (no proportional
	yaw input to lead, a ladder that is not exactly its 8 fixed cuts, or a tau out of range)."""
	tau = yaw_lead_tau_from_args(args)
	if tau is None:
		return
	if not getattr(args, "obs_yaw_err", False):
		raise SystemExit("--obs-yaw-lead needs --obs-yaw-err: the lead is yaw_err - tau * gyro_z.")
	if int(getattr(args, "bits_per_feature", 8)) != 8:
		raise SystemExit(f"--obs-yaw-lead has an 8-cut fixed ladder: it needs --bits-per-feature 8 "
		                 f"(got {args.bits_per_feature}).")
	if not (math.isfinite(tau) and 0.0 < tau <= 1.0):
		raise SystemExit(f"--obs-yaw-lead-tau {tau}: must be finite and in (0, 1] s")


def resolve_yaw_integral_ladder_args(args) -> None:
	"""CTRL-79: refuse --yaw-integral-ladder dense on a run it cannot act on as specified
	(no yaw_err_i input, or a ladder that is not exactly its 8 fixed cuts)."""
	if getattr(args, "yaw_integral_ladder", "quantile") != "dense":
		return
	if not getattr(args, "obs_yaw_err_i", False):
		raise SystemExit("--yaw-integral-ladder dense needs --obs-yaw-err-i: it is the ladder of the "
		                 "yaw_err_i input (it would silently no-op without it).")
	if int(getattr(args, "bits_per_feature", 8)) != 8:
		raise SystemExit(f"--yaw-integral-ladder dense is 8 fixed cuts: it needs --bits-per-feature 8 "
		                 f"(got {args.bits_per_feature}).")


def resolve_block10_args(args) -> None:
	"""Block 10 (ABI 51): refuse an L1 / L3 flag whose prerequisites are missing."""
	if getattr(args, "obs_tilt_ref_err", False):
		need = {"--obs-peraxis-p": getattr(args, "obs_peraxis_p", False),
		        "--obs-att-bias-pred": getattr(args, "obs_att_bias_pred", False),
		        "--obs-pos-err-xy": getattr(args, "obs_pos_err_xy", False),
		        "--obs-vel-xy": getattr(args, "obs_vel_xy", False),
		        "--translation": getattr(args, "translation", False),
		        "--xy-offset > 0": float(getattr(args, "xy_offset", 0.0)) > 0.0}
		missing = [k for k, v in need.items() if not v]
		if missing:
			raise SystemExit(f"--obs-tilt-ref-err needs {', '.join(missing)}: the tilt reference is built from "
			                 "the horizontal observation and the bias prediction the student already reads.")
	if getattr(args, "obs_yaw_trim_err", False) and getattr(args, "obs_yaw_trim_err_p", False):
		raise SystemExit("--obs-yaw-trim-err (L2y) and --obs-yaw-trim-err-p (L2y') are alternatives — pick one.")
	if getattr(args, "obs_yaw_trim_err", False) or getattr(args, "obs_yaw_trim_err_p", False):
		yaw_p = getattr(args, "obs_yaw_err", False) or (getattr(args, "obs_peraxis_p", False)
		                                               and getattr(args, "obs_peraxis_yaw", False))
		need = {"--output-mode ctbr": getattr(args, "output_mode", "pwm") == "ctbr",
		        "--obs-cascade-dhat-residual": getattr(args, "obs_cascade_dhat_residual", False),
		        "a yaw-error input (--obs-yaw-err, or --obs-peraxis-p with --obs-peraxis-yaw)": yaw_p}
		missing = [k for k, v in need.items() if not v]
		if missing:
			raise SystemExit(f"--obs-yaw-trim-err[-p] needs {', '.join(missing)}: the trim is the cascade residual's "
			                 "cresid_z, referenced by the yaw error the student already reads.")
		if getattr(args, "yaw_centred_ladder", None) == "dense":
			raise SystemExit("--obs-yaw-trim-err[-p] replaces block-10 L2 (--yaw-centred-ladder dense): the trim-"
			                 "referenced yaw error takes its own dense ladder — drop `dense`.")
	if getattr(args, "yaw_trim_ff", False):
		need = {"--output-mode ctbr": getattr(args, "output_mode", "pwm") == "ctbr",
		        "--obs-cascade-dhat-residual": getattr(args, "obs_cascade_dhat_residual", False)}
		missing = [k for k, v in need.items() if not v]
		if missing:
			raise SystemExit(f"--yaw-trim-ff needs {', '.join(missing)}: the FF is cT*cresid_z on the CTBR yaw setpoint.")
		if getattr(args, "obs_yaw_trim_err", False) or getattr(args, "obs_yaw_trim_err_p", False):
			raise SystemExit("--yaw-trim-ff and --obs-yaw-trim-err[-p] are alternatives (the same trim on the output vs the input) — pick one.")
	if getattr(args, "delta_max_yaw", None) is not None:
		v = float(args.delta_max_yaw)
		if not (v > 0.0 and math.isfinite(v)):
			raise SystemExit(f"--delta-max-yaw {v}: must be finite and > 0")
		ctbr = getattr(args, "output_mode", "pwm") == "ctbr"
		if not (getattr(args, "ctbr_delta_law", False) if ctbr else getattr(args, "delta_control", False)):
			raise SystemExit("--delta-max-yaw needs the delta law (--ctbr-delta-law under --output-mode ctbr).")
		if getattr(args, "output_mode", "pwm") != "ctbr" and not getattr(args, "decouple_outputs", False):
			raise SystemExit("--delta-max-yaw needs a yaw bank: --output-mode ctbr or --decouple-outputs.")
	if getattr(args, "delta_leak_yaw", None) is not None:
		v = float(args.delta_leak_yaw)
		if not (math.isfinite(v) and 0.0 < v <= 1.0):
			raise SystemExit(f"--delta-leak-yaw {v}: must be finite and in (0, 1]")
		ctbr = getattr(args, "output_mode", "pwm") == "ctbr"
		if not (getattr(args, "ctbr_delta_law", False) if ctbr else getattr(args, "delta_control", False)):
			raise SystemExit("--delta-leak-yaw needs the delta law (--ctbr-delta-law under --output-mode ctbr).")
		if not ctbr and not getattr(args, "decouple_outputs", False):
			raise SystemExit("--delta-leak-yaw needs a yaw bank: --output-mode ctbr or --decouple-outputs.")
	if getattr(args, "obs_yaw_from_att_est", False):
		need = {"the attitude estimator (--obs-att-estimator; default on under --translation)":
		        getattr(args, "obs_att_estimator", False),
		        "an anchored yaw input (--obs-yaw-err / --obs-yaw-err-i)":
		        getattr(args, "obs_yaw_err", False) or getattr(args, "obs_yaw_err_i", False)}
		missing = [k for k, v in need.items() if not v]
		if missing:
			raise SystemExit(f"--obs-yaw-from-att-est needs {', '.join(missing)}: the heading is the student's "
			                 "own Mahony yaw, read by its anchored yaw inputs.")
	if getattr(args, "alt_integral", "off") != "off" and not getattr(args, "translation", False):
		raise SystemExit("--alt-integral needs --translation (there is no altitude loop without it).")


def block10_tokens(args) -> dict:
	"""Provenance alt= / yawref= values ("" when off, so the line is unchanged)."""
	mode = getattr(args, "alt_integral", "off")
	return dict(alt="" if mode == "off" else mode,
	            yawref="+".join(t for t in (
	                ("trim" if getattr(args, "obs_yaw_trim_err", False)
	                 else "trim_p" if getattr(args, "obs_yaw_trim_err_p", False) else ""),
	                "mahony" if getattr(args, "obs_yaw_from_att_est", False) else "",
	                "ff" if getattr(args, "yaw_trim_ff", False) else "") if t),
	            dmax_yaw=("" if getattr(args, "delta_max_yaw", None) is None else f"{float(args.delta_max_yaw):g}"),
	            dleak_yaw=("" if getattr(args, "delta_leak_yaw", None) is None else f"{float(args.delta_leak_yaw):g}"),
	            ylead=("" if yaw_lead_tau_from_args(args) is None else f"{yaw_lead_tau_from_args(args):g}"),
	            pos_metric="hold" if fit_pos_metric_from_args(args) == "hold" else "")


def ctrl46_tokens(args) -> dict:
	"""Provenance write= / label= / abp= values (defaults = ABI 45: last / true / off)."""
	rule = getattr(args, "write_rule", "last")
	theta = getattr(args, "_vote_share", None)
	return dict(
		write=rule if rule != "vote" else f"vote:{0.5 if theta is None else theta:g}",
		label=getattr(args, "dagger_label_attitude", "true"),
		# Block 10 L1: the tilt-reference error rides on the bias predictor's token.
		abp=("on+tilt_ref_err" if getattr(args, "obs_tilt_ref_err", False)
		     else "on" if getattr(args, "obs_att_bias_pred", False) else "off"),
	)


def _plant_header(args, ec) -> str:
	"""One greppable line per run stating the plant mode (ABI 32)."""
	return (f"[PLANT] imu={'specific-force' if ec.imu_specific_force else 'inclinometer'} "
	        f"rotor_drag={ec.rotor_drag:g} "
	        f"att_features={'estimator' if args.obs_att_estimator else 'accel'} "
	        f"att_err_ref={ec.att_err_ref} translation={ec.translation} "
	        f"motor_lag={ec.motor_lag_s:g}s({getattr(args, 'motor_lag_source', 'off')})"
	        + (f" motor_lag_down={ec.motor_lag_down_s:g}s" if ec.motor_lag_down_s > 0.0 else "")
	        + (f" pwm_min={ec.pwm_min:g}({getattr(args, 'pwm_min_source', 'off')})" if ec.pwm_min > 0.0 else ""))


def episode_config_from_args(args) -> EpisodeConfig:
	"""The run's EpisodeConfig from its parsed flags — the ONE place the plant,
	disturbance preset, airframe and stage-1/2 draws are assembled (moved out of
	main() 14/09/2026 so an offline probe scores a saved genome on EXACTLY the
	episodes the run flew; a hand-copied EpisodeConfig is how a probe silently
	flies the wrong aircraft). Pure: no printing except the motor-fault notice
	main() always printed."""
	from wnn.control.training import DisturbanceConfig
	from wnn.control.airframe import Airframe as _Airframe
	resolve_abi32_plant(args)  # ABI 32 (idempotent): real-life defaults under translation
	resolve_ctrl46_args(args)  # CTRL-46 (idempotent): write rule, label attitude, abp
	resolve_yaw_channel_args(args)  # ARM 2/3 (12/11/2026)
	from wnn.control.tracking import resolve_track_args, track_from_args
	resolve_track_args(args)  # CTRL-101 (ABI 78)
	from wnn.control.input_outer_range import resolve_input_outer_range
	resolve_input_outer_range(args)  # CTRL-128
	from wnn.control.dense_inner_cuts import resolve_dense_inner_cuts
	resolve_dense_inner_cuts(args)  # CTRL-149
	_track = track_from_args(args)
	dist = DisturbanceConfig.preset(args.disturbance, seed=911)
	if getattr(args, "motor_fault", None):
		if dist is None:
			raise SystemExit("--motor-fault requires --disturbance != OFF (the fault "
			                 "rides on the DisturbanceConfig)")
		from wnn.control.evaluator import apply_motor_fault
		apply_motor_fault(dist, args.motor_fault)
		print(f"[FAULT] motor fault {args.motor_fault} armed for ALL rollouts "
		      f"(training AND scoring): fixed motor_asym={dist.motor_asym}")
	ec = EpisodeConfig(
		dt=0.001, steps_per_episode=args.steps,
		max_initial_tilt_rad=math.radians(args.tilt),
		max_initial_yaw_rad=math.radians(args.tilt),
		max_initial_body_rate=args.body_rate, max_initial_yaw_rate=args.yaw_rate,
		disturbance=dist,
		# Airframe: None keeps the pre-airframe synthetic plant so untouched
		# recipes stay bit-identical; a preset name swaps BOTH the sim and the
		# model-based teachers (they read the same numbers) in one place.
		airframe=(None if not getattr(args, 'airframe', None)
		          else _Airframe.preset(args.airframe)),
		# SCOPE C STAGE 1 (13/08/2026): the vertical channel. --translation off
		# ⇒ every field below is inert and the run is bit-identical to a
		# pre-stage-1 one. Episode axes default to a modest spread so the
		# controller is actually ASKED to correct altitude — a controller that
		# always starts at its target has never had to.
		translation=bool(getattr(args, "translation", False)),
		max_initial_alt_offset_m=float(getattr(args, "alt_offset", 0.3)),
		max_initial_vz=float(getattr(args, "init_vz", 0.2)),
		collective_cmd_jitter=float(getattr(args, "collective_jitter", 0.1)),
		mass_jitter=float(getattr(args, "mass_jitter", 0.15)),
		anchor_mass=str(getattr(args, "anchor_mass", "true")),  # CTRL-83 D2
		target_altitude=float(getattr(args, "target_altitude", 0.0)),
		# CTRL-17 G4: unset (None) ⇒ 0 for the SCORER; the gate λ is resolved
		# separately in _rg_config (wnn/control/gate_lambdas.py).
		lambda_alt=reward_lambda(args, "reward_lambda_alt"),
		# SCOPE C STAGE 2 (14/08/2026): the horizontal channel. --xy-offset 0.0
		# ⇒ unarmed, bit-identical to stage 1.
		max_initial_xy_offset_m=float(getattr(args, "xy_offset", 0.0)),
		lambda_pos=reward_lambda(args, "reward_lambda_pos"),
		calib_airframe=bool(getattr(args, "calib_airframe", False)),
		# AXIS F: actuator lag, 0.0 = OFF (bit-identical).
		motor_lag_s=float(getattr(args, "motor_lag_s", 0.0)),
		# ABI 32: the real-life plant + the G5 reference (resolve_abi32_plant).
		imu_specific_force=bool(args.imu_specific_force),
		rotor_drag=float(args.rotor_drag),
		# CTRL-86 S1/S2 (ABI 65): the actuator extras (resolve_abi32_plant), 0 = the ABI-64 plant.
		motor_lag_down_s=float(getattr(args, "motor_lag_down_s", 0.0) or 0.0),
		pwm_min=float(getattr(args, "pwm_min", 0.0) or 0.0),
		att_err_ref=str(getattr(args, "att_err_ref", "level")),
		# Block 10 L3 (ABI 51): the altitude integrator, "off" = bit-identical.
		alt_integral=str(getattr(args, "alt_integral", "off")),
		# CTRL-87 (ABI 68): the TRAINING spread (None = off, byte-identical).
		train_motor_asym_mag=(None if getattr(args, "train_motor_asym_mag", None) is None
		                      else float(args.train_motor_asym_mag)),
		train_motor_lag_range=(None if getattr(args, "train_motor_lag_range", None) is None
		                       else tuple(float(x) for x in args.train_motor_lag_range)),
		# CTRL-89 (ABI 70): the training plant jitter (None = off, byte-identical).
		train_inertia_jitter=(None if getattr(args, "train_inertia_jitter", None) is None
		                      else float(args.train_inertia_jitter)),
		train_latency_ms=(None if getattr(args, "train_latency_range", None) is None
		                  else tuple(float(x) for x in args.train_latency_range)),
		# ABI 70: the golden-cell training ranges (None = off, byte-identical).
		train_mass_jitter=(None if getattr(args, "train_mass_jitter", None) is None
		                   else float(args.train_mass_jitter)),
		train_noise_scale=(None if getattr(args, "train_noise_scale", None) is None
		                   else float(args.train_noise_scale)),
		train_motor_asym_range=(None if getattr(args, "train_motor_asym_range", None) is None
		                        else tuple(float(x) for x in args.train_motor_asym_range)),
		# ABI 89: the T/W-tail training mix (None = off, byte-identical).
		train_tw_tail=getattr(args, "train_tw_tail_mix", None),
		# CTRL-152 (ABI 97): the teacher's position-loop omega_n (None = off, byte-identical).
		teacher_pos_omega=(None if getattr(args, "teacher_pos_omega", None) is None
		                   else float(args.teacher_pos_omega)),
		train_err_ref=str(getattr(args, "train_err_ref", "fixed")),
		# CTRL-92 (ABI 72): the privileged teacher (False = off, byte-identical).
		teacher_privileged=bool(getattr(args, "teacher_privileged", False)),
		teacher_drop_infeasible=bool(getattr(args, "teacher_drop_infeasible", False)),
		# CTRL-100 (ABI 75): the position sensor (None = the truth, byte-identical).
		pos_sensor=pos_sensor_from_args(args),
		# CTRL-101 (ABI 78): the tracking task (None = hold, byte-identical) and its D5 clamp.
		track=_track,
		pos_max_tilt_rad=(_track.max_tilt_rad() if _track is not None else 0.5236),
	)
	try:
		ec.validate_track()
	except ValueError as e:
		raise SystemExit(f"--track: {e}")
	try:
		ec.pos_sensor_kwargs()
	except ValueError as e:
		raise SystemExit(f"--pos-sensor-* / --alt-sensor-*: {e}")
	try:
		ec.teacher_pos_omega_kwargs()
		ec.err_ref_omega()
	except ValueError as e:
		raise SystemExit(f"--teacher-pos-omega / --train-err-ref: {e}")
	try:
		ec.validate_teacher_privileged()
	except ValueError as e:
		raise SystemExit(f"--teacher-privileged / --teacher-drop-infeasible: {e}")
	if ec.teacher_privileged:
		_need = {"--teacher mpcof": getattr(args, "teacher", "pid") == "mpcof"
		         and not getattr(args, "teacher_schedule", "") and not getattr(args, "teacher_blend", ""),
		         "--output-mode ctbr": getattr(args, "output_mode", "pwm") == "ctbr"}
		_missing = [k for k, v in _need.items() if not v]
		if _missing:
			raise SystemExit(f"--teacher-privileged needs {', '.join(_missing)}: the privileged law is the mpcof "
			                 "cascade teacher, labelling the CTBR banks the student flies.")
		# ABI 73: the Rust trainer refuses it too (validate_privileged_regime); fail at argv, before calibration.
		if getattr(args, "expert_drives", False):
			raise SystemExit("--teacher-privileged refuses --expert-drives: the teacher would FLY the true plant "
			                 "(privileged labels only; the student must drive).")
	try:
		ec.validate_train_spread()
	except ValueError as e:
		raise SystemExit(f"--train-motor-asym-mag / --train-motor-lag-range / --train-inertia-jitter / "
		                 f"--train-latency-range / --train-mass-jitter / --train-noise-scale / "
		                 f"--train-motor-asym-range: {e}")
	try:
		ec.validate_tw_tail()
	except ValueError as e:
		raise SystemExit(f"--train-tw-tail-mix: {e}")
	return ec


def _tw_tail_arg(text: str) -> tuple:
	"""argparse type of --train-tw-tail-mix: 'PLO:LO:PHI:HI' -> (p_lo, lo, p_hi, hi) floats."""
	parts = text.split(":")
	try:
		vals = tuple(float(x) for x in parts)
	except ValueError:
		vals = ()
	if len(vals) != 4:
		raise argparse.ArgumentTypeError(f"expected PLO:LO:PHI:HI (4 numbers), got {text!r}")
	return vals


def track_token(args, ec) -> str:
	"""CTRL-101 provenance: the TRAIN tracking task + the student's tracking rows; '' off."""
	if getattr(ec, "track", None) is None:
		return ""
	rows = "+".join(n for n, on in (("ev", getattr(args, "obs_vel_err_xy", False)), ("ar", getattr(args, "obs_acc_ref_xy", False))) if on)
	return ec.track.provenance() + (f"+rows:{rows}" if rows else "+rows:none") + _tail_extra_token(args)


def _tail_extra_token(args) -> str:
	"""CTRL-131/132 provenance: '+posi:LEAK' / '+twins:SPEC' / (CTRL-144) '+acczt:LO_B:LO_C:HI_C:HI_B' /
	(CTRL-144 B) '+fzerr:K2:-2.9:+4.9' (B(c), --obs-thrust-err-cuts: '+fzerr:fixed:<cuts>') — appended only when
	on, so every ABI-85 / CTRL-132 / arm-A / arm-B token is byte-identical."""
	tok = ""
	if getattr(args, "obs_pos_err_xy_i", None) is not None:
		tok += f"+posi:{float(args.obs_pos_err_xy_i):g}"
	if getattr(args, "obs_outer_twins", None):
		from wnn.control.outer_twins import OuterTwins
		tok += f"+twins:{OuterTwins.parse(args.obs_outer_twins).token()}"
	if getattr(args, "obs_accz_twin", None):
		from wnn.control.accz_twin import AccZTwin
		tok += f"+acczt:{AccZTwin.parse(args.obs_accz_twin).token()}"
	if getattr(args, "obs_mid_twins", None):   # CTRL-157/158
		from wnn.control.mid_twins import MidTwins
		tok += f"+midt:{MidTwins.parse(args.obs_mid_twins).token()}"
	if getattr(args, "obs_thrust_err", False):
		from wnn.control.thrust_err import token
		tok += f"+fzerr:{token(getattr(args, 'obs_thrust_err_cuts', None))}"
	return tok


def _add_pos_sensor_args(ap) -> None:
	"""CTRL-100 (ABI 75): the POSITION SENSOR flags (wnn.control.pos_sensor_config). Every
	controller that reads (x, y, z, vx, vy, vz) — the WNN student in training, TEST / VAL /
	GA-search scoring and the classical rivals (PID / MPCOF / LQI, row B) — reads them through
	this model; the DAgger teachers keep the truth. Every flag unset = the truth (ABI 74). Values:
	docs/position_sensor_params_sources.md. Needs --translation and a --disturbance."""
	g = ap.add_argument_group("position sensor (CTRL-100)")
	g.add_argument("--pos-sensor-noise", type=float, nargs=2, default=None, metavar=("SIGMA_POS", "SIGMA_VEL"),
	               help="white Gaussian noise per axis on x, y (m) and vx, vy (m/s)")
	g.add_argument("--alt-sensor-noise", type=float, nargs=2, default=None, metavar=("SIGMA_ALT", "SIGMA_VZ"),
	               help="white Gaussian noise on z (m) and vz (m/s)")
	g.add_argument("--pos-sensor-delay", type=float, default=0.0, metavar="MS",
	               help="every channel reads the truth MS ms ago (quantized to dt, < 128 steps)")
	g.add_argument("--pos-sensor-rate", type=float, default=0.0, metavar="HZ",
	               help="zero-order hold of x, y, vx, vy at HZ (0 = every physics step)")
	g.add_argument("--alt-sensor-rate", type=float, default=0.0, metavar="HZ",
	               help="zero-order hold of z, vz at HZ (0 = every physics step)")
	g.add_argument("--pos-sensor-mode", choices=("white", "integrated"), default="white",
	               help="integrated = dead reckoning: x, y drift by the integral of the vx, vy error")
	g.add_argument("--pos-sensor-vel-scale", type=float, default=0.0, metavar="K",
	               help="per-episode vx, vy scale error U(1-K, 1+K) per axis")
	g.add_argument("--alt-sensor-offset", type=float, default=0.0, metavar="A",
	               help="per-episode altitude offset U(-A, A) m")
	g.add_argument("--pos-sensor-drop", type=float, default=0.0, metavar="P",
	               help="per refresh: the measurement is lost with probability P and the last one held")


def pos_sensor_from_args(args):
	"""CTRL-100: the PosSensorConfig the flags spell, or None when every flag is unset."""
	from wnn.control.pos_sensor_config import PosSensorConfig
	pn = getattr(args, "pos_sensor_noise", None) or (0.0, 0.0)
	an = getattr(args, "alt_sensor_noise", None) or (0.0, 0.0)
	ps = PosSensorConfig(
		sigma_pos=float(pn[0]), sigma_vel=float(pn[1]), sigma_alt=float(an[0]), sigma_vz=float(an[1]),
		delay_ms=float(getattr(args, "pos_sensor_delay", 0.0) or 0.0),
		rate_xy_hz=float(getattr(args, "pos_sensor_rate", 0.0) or 0.0),
		rate_z_hz=float(getattr(args, "alt_sensor_rate", 0.0) or 0.0),
		pos_mode=str(getattr(args, "pos_sensor_mode", "white") or "white"),
		vel_scale_err=float(getattr(args, "pos_sensor_vel_scale", 0.0) or 0.0),
		alt_offset=float(getattr(args, "alt_sensor_offset", 0.0) or 0.0),
		drop_prob=float(getattr(args, "pos_sensor_drop", 0.0) or 0.0),
	)
	return None if ps.is_off() else ps


def _apply_bptt_device(args) -> None:
	"""Pin WNN_CONTROLLER_GPU_BPTT from --bptt-device (or the wheel default) and say which."""
	from wnn.control._accel import require_accel
	default = "gpu" if getattr(require_accel(), "BPTT_DEVICE_DEFAULT", "cpu") == "gpu" else "cpu"
	device = args.bptt_device or default
	os.environ["WNN_CONTROLLER_GPU_BPTT"] = "1" if device == "gpu" else "0"
	print(f"[bptt] sn>0 trainer device={device}"
	      f"{'' if args.bptt_device else ' (wheel default)'} (WNN_CONTROLLER_GPU_BPTT="
	      f"{os.environ['WNN_CONTROLLER_GPU_BPTT']})")


def main():
	args = build_arg_parser().parse_args()
	# The exact command line, kept so a saved genome can be re-scored under the
	# flags its run actually used (26/10/2026): before this, an offline re-score had
	# to GUESS the recipe from the .out header and silently dropped --obs-pwm & co.
	args.cli_argv = list(sys.argv[1:])
	_validate_rank_weights(args)

	# ABI 35: the sn>0 trainer's device (read by the Rust trainer per training call).
	_apply_bptt_device(args)

	# Option A: enable the learned-integral state target in the Rust trainer
	# (read per bptt_train_window call). Set before any training begins.
	if getattr(args, "state_integral", False):
		os.environ["WNN_STATE_INTEGRAL_TARGET"] = "1"
		print("[state-integral] ON — recurrent state trained as a learned integrator "
		      "(WNN_STATE_INTEGRAL_TARGET=1). Use small --grid-state-neurons.")

	# Install SIGTERM/SIGINT handlers BEFORE any Rust work begins so that
	# SIGTERM during stage 0 grid or any subsequent stage is caught and
	# triggers a clean emergency dump.
	_install_signal_handlers()

	# Load emergency-dump pickle if --resume-from-emergency is set. The loaded
	# state is forwarded to _run_one via the resume_state arg.
	resume_state = None
	if args.resume_from_emergency and args.seed_winner:
		raise ValueError("--seed-winner and --resume-from-emergency are mutually exclusive")
	if args.resume_from_emergency:
		resume_path = Path(args.resume_from_emergency)
		if not resume_path.exists():
			raise FileNotFoundError(f"--resume-from-emergency {resume_path} does not exist")
		resume_state = _ctl_load(resume_path)
		# CTRL-56: entries trained for the checkpoint only go back to arch-only, so the
		# resumed run continues from the population the live run actually had.
		from wnn.control.ckpt_cells import strip_materialized_cells
		_stripped = strip_materialized_cells(resume_state)
		if _stripped:
			print(f"[resume] {len(_stripped)} checkpoint-materialized entr"
			      f"{'y' if len(_stripped) == 1 else 'ies'} restored to arch-only (as flown; CTRL-56)")
		resume_state["resume_mode"] = args.resume_mode
		resume_state["source_path"] = str(resume_path)
		# --resume-mode next from a stage FINAL claims that stage finished. Refuse a
		# final a shutdown wrote (15/10/2026, _tw515 s3: "MEMORY done" at gen 2/120,
		# all-zero metrics) — resuming past it would skip the stage's real work.
		_meta = resume_state.get("meta") or {}
		if args.resume_mode == "next" and _meta.get("emergency_dump") is not True:
			from wnn.control.stage_completion import stage_final_status
			_m = resume_state.get("metrics")
			_m = _m if isinstance(_m, dict) else (vars(_m) if _m is not None else None)
			_ok, _why = stage_final_status({**_meta, "metrics": _m})
			if not _ok:
				raise SystemExit(f"--resume-mode next refused: {resume_path} is not a finished "
				                 f"stage ({_why}). Resume its emergency dump with --resume-mode same.")
		print(f"[main] Loaded emergency dump from {resume_path}")
		print(f"[main]   stage_num={resume_state.get('stage_num')} "
		      f"stage_name={resume_state.get('stage_name')!r} "
		      f"generation={resume_state.get('generation')} "
		      f"pop={len(resume_state.get('population') or [])}")
	elif args.seed_winner:
		# CURRICULUM warm-start (E5.2). A winner.yaml.gz payload has the SAME
		# schema the resume path consumes (spec / best_genome / population), so
		# we reuse that machinery: force stage_num=0 + mode='next' → the grid is
		# skipped and Stage 1 (NEURONS) starts warm-started from the winner's
		# spec + best_genome + FULL population, evolving under THIS run's
		# --disturbance (set on `ec` below).
		seed_path = Path(args.seed_winner)
		if not seed_path.exists():
			raise FileNotFoundError(f"--seed-winner {seed_path} does not exist")
		resume_state = _ctl_load_optional(seed_path)
		if resume_state is None:
			raise ValueError(f"--seed-winner {seed_path} could not be loaded as a controller checkpoint")
		if getattr(resume_state.get("best_genome"), "cells", None) is None:
			raise ValueError(f"--seed-winner {seed_path} carries no trained cells (arch-only) — cannot curriculum-warm-start")
		# stage_num + mode='next' pick the FIRST stage to run (resume_start_stage =
		# min(stage_num+1, 4)): neurons→1, bits→2, connections→3, memory→4. Earlier
		# stages are skipped, carrying the L1 population straight through.
		_sw_stage_map = {"neurons": 0, "bits": 1, "connections": 2, "memory": 3}
		_sw_stage = getattr(args, "seed_winner_stage", "neurons")
		resume_state["stage_num"] = _sw_stage_map.get(_sw_stage, 0)
		resume_state["resume_mode"] = "next"
		# Not a resume: the skipped stages never ran in THIS run, so there is
		# nothing finished to reload into stage-select (_resume_completed_stages).
		resume_state["resume_source"] = "seed_winner"
		_sw_desc = {
			"neurons": "NEURONS warm-started (full arch re-search)",
			"bits": "BITS onward (neuron-count frozen)",
			"connections": "CONNECTIONS onward (neurons+bits FROZEN; Lamarckian rewire+retrain)",
			"memory": "MEMORY-only (value-GA, NO DAGGER — raw transfer)",
		}.get(_sw_stage, _sw_stage)
		print(f"[main] CURRICULUM seed-winner from {seed_path} "
		      f"(pop={len(resume_state.get('population') or [])}, "
		      f"spec={type(resume_state.get('spec')).__name__}) → grid skipped, "
		      f"{_sw_desc} under --disturbance {args.disturbance}")

	t_start = time.time()
	ec = episode_config_from_args(args)
	# STAGE 1 GUARD: the vertical FEATURES read the sim's z/vz, so enabling them
	# without --translation would feed the controller a permanently-zero channel
	# — three wasted features and a silently different address space. Refuse
	# loudly rather than fly a run whose result means nothing.
	if not ec.translation:
		_vert_on = [n for n in ("obs_collective_cmd", "obs_alt_err", "obs_vz")
		            if getattr(args, n, False)]
		if _vert_on:
			raise SystemExit(
				f"{'/'.join('--' + n.replace('_', '-') for n in _vert_on)} require "
				"--translation: without it the sim has no altitude, so those features "
				"would be constant zeros.")
		if reward_lambda(args, "reward_lambda_alt") != 0.0:
			raise SystemExit("--reward-lambda-alt requires --translation: there is no "
			                 "altitude to reward without it.")
	if ec.translation and ec.airframe is None:
		raise SystemExit("--translation requires --airframe: mass is a PLANT parameter "
		                 "and the synthetic default has none.")
	if ec.motor_lag_s < 0.0:
		raise SystemExit(f"--motor-lag-s must be >= 0 s (got {ec.motor_lag_s}); it is Molchanov's "
		                 "2% settling time T, nominal 0.15.")
	if ec.motor_lag_s > 0.0:
		# One line a smoke / marker can grep, like [FAULT]: the axis is armed for
		# EVERY plant step (training, eval, baselines, recorder, calibration).
		print(f"[AXIS-F] motor lag T={ec.motor_lag_s:.4f} s (tau={ec.motor_lag_s / 4.0 * 1e3:.2f} ms) "
		      f"[{args.motor_lag_source}] armed for ALL rollouts (training AND scoring AND baselines)",
		      flush=True)
	# STAGE 2 GUARD, same reasoning one level up: the horizontal FEATURES read
	# x/y, which never leave the origin unless episodes start displaced. Refuse
	# a run whose horizontal channel would be constant zeros.
	_horiz_on = [n for n in ("obs_pos_err_xy", "obs_vel_xy") if getattr(args, n, False)]
	if _horiz_on and not (ec.translation and ec.max_initial_xy_offset_m > 0.0):
		raise SystemExit(
			f"{'/'.join('--' + n.replace('_', '-') for n in _horiz_on)} require "
			"--translation AND --xy-offset > 0: without them x/y never leave the "
			"origin, so those features would be constant zeros.")
	if reward_lambda(args, "reward_lambda_pos") != 0.0 \
			and not (ec.translation and ec.max_initial_xy_offset_m > 0.0):
		# G11 (CTRL-17): the message named --fit-weight-pos while the test is on the
		# REWARD λ (the two were split 18/08); name the flag that tripped it.
		raise SystemExit("--reward-lambda-pos requires --translation and --xy-offset > 0: "
		                 "there is no horizontal error to reward without them.")
	# Ideas #3/#4 of docs/ctrl_dres_failures.md: refuse bad bounds before any work.
	validate_train_ics(args, ec)
	validate_select_tail(args)
	validate_stage_select_dedupe(args)
	validate_track_val_T(args)   # CTRL-121: selection only, needs --track fig8
	validate_select_hold(args)   # CTRL-151: selection only, needs --translation
	validate_select_screen(args)   # CTRL-162: selection only
	validate_ga_dedupe_population(args)
	validate_refine_args(args)   # CTRL-58 (after select-tail: --refine-select needs p99)
	validate_val_units(args)
	# CTRL-17 G4: one greppable line with the λ the DAgger gate + checkpoint rank on.
	print(_gate_lambda_header(args, ec), flush=True)
	# ABI 32: one greppable line stating the plant mode; validates the G5 reference
	# (att_ref_kwargs refuses 'tilt' without the horizontal channel).
	ec.imu_kwargs(), ec.att_ref_kwargs()
	print(_plant_header(args, ec), flush=True)
	# ARM D sanity gate: the Rust constructor refuses sn>0 + full window, but
	# failing at arg-parse beats failing 30 min into the grid.
	if getattr(args, "output_full_window", False):
		_sn = getattr(args, "grid_state_neurons", 0)
		if isinstance(_sn, str):
			sn_axis = [int(x) for x in _sn.split()]
		elif isinstance(_sn, (list, tuple)):
			sn_axis = [int(x) for x in _sn]
		else:
			sn_axis = [int(_sn)]
		if any(v > 0 for v in sn_axis) or int(getattr(args, "max_state_neurons", 0)) > 0:
			raise SystemExit("--output-full-window requires sn=0 everywhere "
			                 "(--grid-state-neurons 0 --max-state-neurons 0): arm D is single-layer.")
	# Connection-creation policy (14/08 specialist programme): parse "min2"/"min3"
	# into (policy, m) ONCE and stash on args — same pattern as _dhat_b below.
	_cp = getattr(args, "conn_policy", "spread")
	args._conn_policy, args._conn_policy_min = conn_policy_from_name(_cp)
	# framed1 is meaningless without arm D: with sn=0 and the legacy layout the
	# output layer sees ONE frame whatever k is, so every neuron would land in
	# the same frame and the arm would silently be min1. Fail at arg-parse.
	if _cp == "framed1" and not getattr(args, "output_full_window", False):
		raise SystemExit("--conn-policy framed1 requires --output-full-window: without it the "
		                 "output layer sees only frame t-0, so per-frame specialisation is a no-op "
		                 "(it would silently run as min1).")
	_refuse_rf_combos(args)
	_refuse_calib_combos(args, ec)
	if args._conn_policy == "min_per_cluster":
		print(f"[conn-policy] {_cp}: fresh OUTPUT maps drawn MIN_PER_CLUSTER"
		      f"(m={args._conn_policy_min}) — touched features get >= m thresholds, "
		      f"unaffordable features dropped, remainder donated")
	if _cp == "framed1":
		_k = int(getattr(args, "input_window_k", 4))
		_w = [2 ** s for s in range(_k)]
		_tot = sum(_w)
		print(f"[conn-policy] framed1: each output neuron covers ONE frame completely "
		      f"(min1 within it); frame drawn with recency weights {_w[::-1]} "
		      f"(newest first) => ~{[round(100*w/_tot) for w in _w[::-1]]}% of neurons per frame")
	if int(getattr(args, "target_levels", 0)) > 0:
		print(f"[target-levels] T={args.target_levels}/motor: output neurons share T coarse "
		      f"thermometer thresholds (proportional map, redundant groups average in the "
		      f"sum decode). Training-side only; requires the >=16/08 wheel.")
	if getattr(args, "conn_mutation_scope", "free") != "free":
		print(f"[conn-scope] {args.conn_mutation_scope}: CONNECTIONS-stage rewires stay in the "
		      f"original bit's {'window (never cross time)' if args.conn_mutation_scope == 'window' else 'thermometer run (feature map FROZEN, only thresholds move)'}; "
		      f"output maps only, state maps keep the free draw. Requires the >=16/08 wheel.")
	# L1 (--obs-dhat): derive the plant's control effectiveness ONCE, here, and stash
	# it on args so every _make_spec call in this run carries the same constant. It
	# comes from the Rust calibrate_control_gains (the SAME routine the LQR/MPC/MPCOF
	# teachers use) — deriving it in Python would be exactly the duplicated-numerics
	# failure the Rust-first rule exists to prevent.
	_resolve_ctbr(args, ec)
	args._dhat_b = None
	if getattr(args, "obs_dhat", False):
		if ec.airframe is None:
			raise SystemExit("--obs-dhat requires --airframe: the observer's plant constant b "
			                 "is derived from the airframe, and the synthetic default would "
			                 "make d̂ estimate a vehicle you are not flying.")
		from wnn.control._accel import calibrate_control_gains as _calib
		af = ec.airframe
		args._dhat_b = tuple(_calib(
			dt=float(ec.dt), arm_length=float(af.arm_length), k_thrust=float(af.k_thrust),
			k_drag=float(af.k_drag), inertia=[float(x) for x in af.inertia],
			gravity=float(af.gravity)))
		print(f"[L1] --obs-dhat ON: d̂ observer b={args._dhat_b} (from --airframe "
		      f"{args.airframe}), l_gain={args.dhat_l_gain} → +3 input features")
	# `dist` lives in episode_config_from_args() since 14/09/2026 — read it back off
	# the ec (the NameError here killed arm B run 4/4 at launch, 17:57 EDT 14/09).
	if ec.disturbance is not None:
		print(f"[W2] disturbance={args.disturbance} armed for ALL rollouts "
		      f"(tau_bias={ec.disturbance.tau_bias[0]:.4f} N·m, gust_sigma={ec.disturbance.gust_sigma:.4f}, "
		      f"asym_mag=±{ec.disturbance.motor_asym_mag:.0%}, gyro_sigma={ec.disturbance.gyro_sigma})")
	if ec.train_spread_on():
		# CTRL-87: one greppable line — what TRAINS and SEARCHES wide, what REPORTS at the preset.
		_lag = ec.train_motor_lag_range
		print(f"[TRAIN-SPREAD] training + GA-search pools: wear ±{ec.train_asym_mag():.0%}, lag "
		      + (f"T~U({_lag[0]:g}, {_lag[1]:g}) s per episode" if _lag else f"{ec.motor_lag_s:g} s fixed")
		      + f" (teachers + actuator twin at {ec.motor_lag_s:g} s)"
		      + (f", plant jitter {train_jitter_token(ec)} (models nominal)" if train_jitter_token(ec) else "")
		      + (f", ranges {train_plant_token(ec)}" if train_plant_token(ec) else "")
		      + f" | TEST / VAL / held-out: wear "
		        f"±{ec.disturbance.motor_asym_mag:.0%}, lag {ec.motor_lag_s:g} s, mass ±{ec.mass_jitter:g}", flush=True)

	# Overactuated residual mode (Phase 2): TRUE-vehicle geometry + alloc baseline.
	_geo_base = args.base_seed if args.base_seed is not None else args.seed
	geo_cfg, alloc_cfg = _geometry_from_args(args, _geo_base or 0)
	if geo_cfg is not None:
		if getattr(args, "lamarckian", False):
			raise SystemExit("--geometry (residual mode) is score-only — --lamarckian "
			                 "trains cells via DAGGER, unsupported (step-3 design).")
		if getattr(args, "teacher_schedule", "") or getattr(args, "teacher_blend", ""):
			raise SystemExit("--geometry (residual mode) ignores DAGGER teachers — "
			                 "drop --teacher-schedule/--teacher-blend.")
		n_rot = len(geo_cfg.rows)
		if getattr(args, "decouple_outputs", False) and n_rot != 4:
			raise SystemExit(f"--decouple-outputs requires 4 motors; --geometry {args.geometry} has {n_rot}.")
		if getattr(args, "action_repeat", 1) != 1:
			raise SystemExit("--geometry residual scoring requires --action-repeat 1 "
			                 "(the CPU scorer composes per decision step).")
		ec.geometry = geo_cfg
		ec.alloc_residual = alloc_cfg
		args._geometry_num_motors = n_rot
		print(f"[GEO] residual mode: {args.geometry} (N={n_rot})  "
		      f"tilt-err=±{args.geometry_tilt_err}°  pos-err=±{args.geometry_pos_err}m  "
		      f"rotor-asym=±{args.rotor_asym:.0%}  residual scale={args.alloc_scale} "
		      f"clamp={args.alloc_clamp}  tau_max={args.alloc_tau_max} N·m  "
		      f"(teacher '{getattr(args, 'teacher', 'pid')}' IGNORED — no DAGGER; "
		      f"empty memory = neutral residual)")

	_on_axis = grid_output_neuron_axis(args)
	_grid_dims = (f"{len(args.grid_state_neurons)}×{len(args.grid_bits)}"
	              + (f"×{len(_on_axis)}" if len(_on_axis) > 1 else ""))
	print(f"Phased-GA controller search: "
	      f"grid ({_grid_dims}={grid_point_count(args)}) "
	      f"+ {args.neurons_gens}n + {args.bits_gens}b + {args.conns_gens}c + {args.memory_gens}m  "
	      f"(target {args.neurons_gens+args.bits_gens+args.conns_gens+args.memory_gens} GA gens)")
	print(f"Pop={args.pop} elitism={args.elitism:.0%} crossover={args.crossover_rate:.0%} "
	      f"eval_episodes={args.eval_episodes} steps={args.steps} tilt={args.tilt}° "
	      f"levels={args.levels} "
	      f"fitness_pools={fitness_pools_label(args)} "
	      f"patience={'pool0' if args.patience_track_pool0 else 'frozen-best'} "
	      f"madfloor={'on' if args.zrank_mad_floor else 'off'}"
	      + (f" posfloor={zrank_pos_floor_from_args(args):g}m" if zrank_pos_floor_from_args(args) > 0 else "")
	      + (" pos_metric=hold" if fit_pos_metric_from_args(args) == "hold" else ""))
	# R9 (multi-axis spec): one greppable line the ladder copies into the marker —
	# wheel, ABI, .so hash, git HEAD, pool scheme. Fail-safe by construction.
	print(collect_provenance(fitness_pools_label(args),
	                         motor_lag=f"{float(args.motor_lag_s):g}s:{args.motor_lag_source}",
	                         obs_pwm=obs_pwm_convention(bool(args.obs_pwm), float(args.motor_lag_s)),
	                         train_asym=train_asym_token(ec),
	                         arch=arch_token(getattr(args, "_ctbr", None), args.teacher,
	                                         args.action_repeat, ec.dt),
	                         rf=rf_token(args), calib=calibration_from_args(args).token(),
	                         drop=drop_token(args), select=select_tail_token(args) + dedupe_token(args) + track_val_token(args) + hold_token(args)
	                         + screen_token(args),
	                         train_ic=train_ic_token(args), **ctrl46_tokens(args),
	                         **block10_tokens(args), refine=refine_token(args),
	                         actuator=actuator_token(args),
	                         anchor="nominal" if getattr(args, "anchor_mass", "true") == "nominal" else "",
	                         train_lag=train_lag_token(ec),
	                         train_jitter=train_jitter_token(ec),
	                         train_plant=train_plant_token(ec),
	                         teacher_priv=teacher_priv_token(ec),
	                         track=track_token(args, ec),
	                         ga_dedupe=ga_dedupe_token(args)).line())
	if ec.train_tw_tail is not None:
		_plo, _lo, _phi, _hi = ec.train_tw_tail
		print(f"[TW-TAIL] training hosts only: per episode P={_plo:g} -> plant redrawn from the prior with T/W < {_lo:g}, "
		      f"P={_phi:g} -> T/W > {_hi:g}, else the ordinary draw | TEST / VAL / GA-search pools: unchanged", flush=True)
	if ec.teacher_pos_omega is not None:
		print(f"[TEACHER-OMEGA] training hosts only: the teacher's position loop flies omega_n = {ec.teacher_pos_omega:g} rad/s "
		      f"(student tilt law {ec.tilt_ref_shape()}) | G5 err reference, TEST / VAL / GA-search scorers: "
		      f"omega_n = {ec.err_ref_omega() or 1.0:g} (--train-err-ref {ec.train_err_ref}); the READ: 1", flush=True)
	if ec.teacher_privileged:
		print(f"[TEACHER-PRIV] DAgger teacher = PRIVILEGED mpcof ({teacher_priv_token(ec)}): true per-episode plant "
		      "(wear, mass, lag, inertia) + priority allocation roll/pitch > collective > yaw, training hosts only; "
		      "student / TEST / VAL / rivals unchanged", flush=True)
	from wnn.control.provenance import env_header_line
	from wnn.control.evaluator import eval_mode_from_env
	print(env_header_line(eval_mode_from_env()), flush=True)
	import shlex
	print(f"[argv] {shlex.join(args.cli_argv)}", flush=True)

	# REPORT-ONLY re-selection: no search, no writes — rebuild the candidates from
	# the saved stage checkpoints and re-run the val-based headline selection.
	if getattr(args, "recalc_headline", None):
		_recalc_headline(args, ec)
		return

	val_runs = []
	for run_i in range(args.runs):
		# When the user supplies --seed only (no --base-seed), reuse --seed AS the
		# base so single-run smoke tests keep their explicit determinism. When
		# --base-seed IS set, the seed registry generates train/test/val triples.
		base = args.base_seed if args.base_seed is not None else args.seed
		s = resolve_seed_set(base=base, run_index=run_i,
		                     train=args.train_seed, test=args.test_seed, val=args.val_seed)
		log_seed_set(s)
		print(val_units_line(args, s), flush=True)   # refuses a val unit that is not disjoint
		record_seed_set(s, script="run_phased_ga", extra={
			"grid_sn": args.grid_state_neurons, "grid_bits": args.grid_bits,
			"grid_on": _on_axis, "input_window_k": args.input_window_k,
			"levels": args.levels, "pop": args.pop,
			"neurons_gens": args.neurons_gens, "bits_gens": args.bits_gens,
			"conns_gens": args.conns_gens, "memory_gens": args.memory_gens,
		})
		from wnn.control.cancel_state import RunInterrupted
		try:
			stage_results, best_final, final_population, pid_rows, headline = _run_one(
				args, ec, s, resume_state=resume_state)
		except RunInterrupted as e:
			# The ONE exit for a shutdown (15/10/2026): no summary, no winner save,
			# nothing that reads as finished. 143 = the arm lib's watchdog-stop rule
			# (no marker; resume from the emergency dump the GA wrote at its stop).
			_join_pending_saves()
			print(f"\n[interrupted] {e}\n[interrupted] exiting 143 — resume with "
			      f"--resume-from-emergency <emergency_stage*.yaml.gz> --resume-mode same",
			      flush=True)
			return 143
		val_runs.append((stage_results, best_final, final_population, pid_rows, headline))

	# Single-run path: print the per-run summary directly.
	stage_results, best_final, final_population, pid_rows, headline = val_runs[-1]
	_print_final_summary(args, stage_results, best_final, pid_rows, time.time() - t_start)

	# Held-out (REPORT ONLY) now fires PER-STAGE inside _run_one (N→B→C→M trajectory);
	# the MEMORY-stage per-stage held-out IS the final number, so nothing to add here.

	if args.save_winner is not None and best_final is not None:
		_save_published_winner(args, stage_results, final_population, headline)

	# Multi-run aggregation: mean±std of the FINAL (memory-stage) metrics.
	if args.runs > 1:
		print(f"\n{'='*72}\n  MULTI-RUN ({args.runs} runs) — Stage 4 mean±std\n{'='*72}")
		errs = [r[0][-1][2].mean_attitude_error_deg for r in val_runs if r[0][-1][2] is not None]
		stables = [r[0][-1][2].acc for r in val_runs if r[0][-1][2] is not None]
		rewards = [r[0][-1][2].fitness for r in val_runs if r[0][-1][2] is not None]
		if errs:
			a = np.array(errs); s = np.array(stables); r = np.array(rewards)
			print(f"  err     : {a.mean():.2f} ± {a.std():.2f}°")
			print(f"  stable  : {s.mean()*100:.1f} ± {s.std()*100:.1f}%")
			print(f"  reward  : {r.mean():.2f} ± {r.std():.2f}")

	_join_pending_saves()  # ensure any async between-stage writes finished before exit
	# A witnessed SIGTERM/SIGINT means this run was terminated mid-flight (the
	# cooperative-cancel path unwound the stages), NOT completed. Exit 143 so the
	# study driver treats it as a watchdog stop (no marker, retry) rather than a
	# finished cell — a bare `return 0` here silently records a truncated run as
	# done and lets a NEURONS-stage triple leak into the MEMORY-stage table.
	from wnn.control import cancel_state
	if cancel_state.sigterm_received():
		return 143
	return 0


if __name__ == "__main__":
	sys.exit(main())
