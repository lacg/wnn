"""CTRL-147: one teacher-free run's setup — the paired base run's world, the frozen base shape, the self-flown ladder.

PAIRING (the CTRL-108 / CTRL-110 rule, rivals/ppo_trainer.py): run sN flies the paired base run's OWN argv (the
TRPL2H5OTB10 sN run — the current tracking base, design §1): plant, lab-mocap position sensor, the figure-8 TRAIN mix
with its holds, weather, CTBR delta-law decode and the inner rate loop, the house input features incl. tilt_ref_err
(ruling D1), the seeds, VAL units and episode counts. The argv is parsed with the arm's overrides appended:
  --memory-mode QUAD_WEIGHTED|BINARY --output-decode antagonist --calib-regime self
so the run IS a phased_ga argv (the later TEST scoring reads its address function from it).

What is NOT taken from the base run (the teacher-free rules, design §0 T1-T5):
  * no cells: the memory starts EMPTY (the teacher-trained winner's cells and connections are never read);
  * the ARCHITECTURE is the run's own grid point (sn 0, --grid-output-neurons, --grid-bits), frozen (ruling D3),
    connections drawn by the grid's RF sampler (RecurrentArchGenome.random + the run's arch config) from the run's
    train seed — the SAME connections for R-Q and R-B of a seed, so the Q/B contrast is cell granularity only;
  * the ladder is calibration regime `self` (ruling D2): the untrained student's own flights, then frozen. Its
    measured constant features feed --drop-constant-features exactly as the grid's fit does.

CTRL-170 arms (R3: r3q / r3b, route 1: rpiq / rpib) fly the HOLD regime (docs/ctrl170_teacher_free_design.md §3,
docs/ctrl170_prereg.md): the same paired argv and frozen base shape (so the tracking rows, ladder spec and connections
are the base's), but every TRAIN episode is a hold (--track-hold-frac 1.0) and the VAL / TEST pools fly holds too
(--track-eval-T dropped: "unset = hold episodes", tracking.py). The LADDER is still self-flown on the base TRAIN MIX:
on holds alone the tracking rows have zero spread, which tracking.refuse_constant_track_rows refuses (and
--drop-constant-features would silently drop them, changing the frozen shape) — so the feature set and the ladder are
the base shape's, and only the training / scoring episodes are holds. Same pairing as CTRL-147, so R2L-Q can be
re-scored on the HOLD VAL cell as a reference row.
"""

from __future__ import annotations

from dataclasses import dataclass

from wnn.control.memory_ga_config import ARMS as G_ARMS
from wnn.control.reward_write_config import ARMS as R_ARMS

from wnn.control.rollout_improvement_config import ARMS as RPI_ARMS
from wnn.control.reward_write_config import PERTURB_ARMS

ARMS = {**R_ARMS, **G_ARMS, **RPI_ARMS}   # rq / rb (arm R), gq / gb (arm G, WNN-15 a2), r3* / rpi* (CTRL-170): arm -> mode

CTRL170_ARMS = tuple(PERTURB_ARMS) + tuple(RPI_ARMS)   # flown in the HOLD regime
HOLD_ARMS = CTRL170_ARMS
HOLD_OVERRIDES = ["--track-hold-frac", "1.0"]   # every TRAIN episode a hold
TILT_INPUTS = ("law", "level")   # CTRL-188: what roll_err / pitch_err (and their integrals) are measured against
ALT_INPUTS = ("law", "plain")    # CTRL-191: alt_err with the classical altitude law's integral added, or the plain error
ALT_LAW_FLAG = "--alt-integral"  # law: k_i = w^3/4 (pi); without it: target - measured z
LAW_FLAG = "--obs-tilt-ref-err"  # law: the classical 1 rad/s position law's tilt; without it: level flight
HOLD_DROPPED = ("--track-eval-T",)              # VAL / TEST pools: "unset = hold episodes" (tracking.py)


def story_of(arm: str) -> str:
	"""The Plane story an arm's artifacts are filed under (ctrl147 / ctrl170)."""
	return "ctrl170" if arm in CTRL170_ARMS else "ctrl147"

BASE_ARM = "l2bnmp_mocap_trpl2h5otb10"   # TRPL2H5OTB10, the tracking base (design §1)


@dataclass
class TeacherFreeRun:
	tag: str            # the paired base run
	arm: str
	seed: int
	argv: list          # the parsed argv (base + overrides)
	a: object           # parsed phased_ga args
	ec0: object         # EpisodeConfig
	seeds: object       # SeedSet
	spec: object        # ControllerSpec (the frozen base shape)
	genome: object      # RecurrentArchGenome (connections; cells None)
	thresholds: list    # the self-flown ladder
	constant: tuple     # features measured constant at calibration


def overrides(arm: str) -> list:
	return ["--memory-mode", ARMS[arm], "--output-decode", "antagonist", "--calib-regime", "self"]


# The DAgger walk's write rule (CTRL-46 vote) is a TEACHER-trainer flag: arm R writes by its own rule
# (reward_writes.rs), so the base run's --write-rule / --vote-share are dropped for both arms.
DAGGER_WRITE_FLAGS = ("--write-rule", "--vote-share")


def strip_flags(argv: list, flags: tuple) -> list:
	"""argv without each `flag VALUE` pair in `flags`."""
	out, skip = [], False
	for tok in argv:
		if skip:
			skip = False
		elif tok in flags:
			skip = True
		else:
			out.append(tok)
	return out


def base_argv(tag: str) -> list:
	from wnn.control_bench.registry.run_log import seed_argv
	return seed_argv(tag)


def level_argv(argv: list, tilt_inputs: str) -> list:
	"""argv with the attitude-error inputs measured as `tilt_inputs` says (CTRL-188); law = argv unchanged."""
	if tilt_inputs not in TILT_INPUTS:
		raise ValueError(f"tilt_inputs {tilt_inputs!r} must be one of {TILT_INPUTS}")
	if tilt_inputs == "law":
		return list(argv)
	if LAW_FLAG not in argv:
		raise SystemExit(f"CTRL-188: the paired run does not carry {LAW_FLAG}: nothing to replace")
	return [tok for tok in argv if tok != LAW_FLAG]


def plain_alt_argv(argv: list, alt_inputs: str) -> list:
	"""argv with the altitude-error input built as `alt_inputs` says (CTRL-191); law = argv unchanged."""
	if alt_inputs not in ALT_INPUTS:
		raise ValueError(f"alt_inputs {alt_inputs!r} must be one of {ALT_INPUTS}")
	if alt_inputs == "law":
		return list(argv)
	if ALT_LAW_FLAG not in argv:
		raise SystemExit(f"CTRL-191: the paired run does not carry {ALT_LAW_FLAG}: nothing to remove")
	return strip_flags(argv, (ALT_LAW_FLAG,))


def inputs_of(artifact: str) -> dict:
	"""setup's input settings a trained memory was trained with (its saved config; the default when saved before the setting existed)."""
	import numpy as np
	from wnn.io import research_yaml as ry
	with np.load(artifact, allow_pickle=False) as z:
		config = ry.loads(str(z["meta"])).get("config") or {}
	return {name: config.get(name, default) for name, default in (("tilt_inputs", "law"), ("alt_inputs", "law"), ("finer_cuts", "none"), ("hover_command", "varied"), ("sideways_sum", "none"))}


def parse_run(arm: str, seed: int, hold: bool | None = None, tilt_inputs: str = "law", alt_inputs: str = "law"):
	"""(tag, argv, args, EpisodeConfig, SeedSet) of the teacher-free run paired with the base sN run; `hold` (default:
	the arm is a HOLD arm) applies the HOLD regime overrides, `tilt_inputs` level_argv, `alt_inputs` plain_alt_argv."""
	from wnn.control_bench.registry import controller_ids as ids
	tag = ids.wnn_tag(f"{BASE_ARM}_s{seed}")
	argv = plain_alt_argv(level_argv(strip_flags(base_argv(tag), DAGGER_WRITE_FLAGS), tilt_inputs), alt_inputs) + overrides(arm)
	if (arm in HOLD_ARMS) if hold is None else hold:
		argv = hold_argv(argv)
	return (tag, argv) + parse_argv(argv)


def hold_argv(argv: list) -> list:
	"""The HOLD regime of a phased_ga argv: every TRAIN episode a hold, the VAL / TEST pools holds (module doc)."""
	return strip_flags(argv, HOLD_DROPPED + (HOLD_OVERRIDES[0],)) + HOLD_OVERRIDES   # replaced, never a duplicate flag


def parse_argv(argv: list) -> tuple:
	"""(args, EpisodeConfig, SeedSet) of a phased_ga argv, resolved as phased_ga resolves it."""
	from wnn.control import phased_ga as P
	from wnn.seeds import resolve_seed_set
	a = P.build_arg_parser().parse_args(argv)
	a.cli_argv = list(argv)
	ec0 = P.episode_config_from_args(a)
	P._resolve_ctbr(a, ec0)
	P._refuse_calib_combos(a, ec0)
	seeds = resolve_seed_set(base=a.base_seed, run_index=0, train=a.train_seed, test=a.test_seed, val=a.val_seed)
	return a, ec0, seeds


def grid_point(a) -> tuple:
	"""(sn, bits, output neurons) of the run's single grid point — the frozen base shape (ruling D3)."""
	from wnn.control.phased_ga import grid_output_neuron_axis
	sns, bits, ons = list(a.grid_state_neurons), list(a.grid_bits), grid_output_neuron_axis(a)
	if len(sns) != 1 or len(bits) != 1 or len(ons) != 1 or int(sns[0]) != 0:
		raise SystemExit(f"CTRL-147: the base run must be ONE grid point with sn 0 (got sn {sns}, bits {bits}, "
		                 f"output neurons {ons}) — arms R and G train the output layer only (design §3, §4)")
	return 0, int(bits[0]), int(ons[0])


def self_ladder(a, ec0, seeds, probe_spec):
	"""Calibration regime `self` (D2) on the probe spec: (thresholds, constant feature indices). The attitude-error inputs
	keep their fixed cuts near zero whatever they are measured against (CTRL-188 changes the reference, not the ladder rule)."""
	import dataclasses
	from wnn.control.evaluator import calib_episode_config, fit_calibration
	from wnn.control.threshold_calibration import calibration_from_args
	cal = dataclasses.replace(calibration_from_args(a), tilt_dense=getattr(a, "tilt_err_ladder", "dense") == "dense")
	if cal.regime != "self":
		raise SystemExit(f"CTRL-147: calibration regime {cal.regime!r}, expected 'self' (ruling D2)")
	fit = fit_calibration(probe_spec, calibration=cal, seed=seeds.train, geometry=getattr(ec0, "geometry", None),
	                      alloc=getattr(ec0, "alloc_residual", None), episode_config=calib_episode_config(a, ec0))
	return fit.thresholds, tuple(fit.constant_features)


def fresh_genome(spec, sn: int, bits: int, on: int, seed: int):
	"""The run's connections: the grid's RF sampler under the run's arch config, seeded by `seed`."""
	import numpy as np
	from wnn.control.arch_strategy import default_controller_arch_config
	from wnn.control.evaluator import arch_shape_from_spec
	from wnn.control.recurrent_genome import RecurrentArchGenome
	shape = arch_shape_from_spec(spec)
	g = RecurrentArchGenome.random(shape, state_neurons=sn, output_neurons=on, state_suffix=bits - shape.prefix_factor * sn,
	                               output_suffix=bits - shape.prefix_factor * sn, rng=np.random.default_rng(int(seed)),
	                               config=default_controller_arch_config(spec))
	g.cells = None
	return g


def setup(arm: str, seed: int, log=print, hold: bool | None = None, tilt_inputs: str = "law",
          alt_inputs: str = "law", finer_cuts: str = "none", hover_command: str = "varied", sideways_sum: str = "none") -> TeacherFreeRun:
	"""The run of `arm` sN; `hold` (default: the arm is a HOLD arm) flies its episodes in the HOLD regime — True on a
	CTRL-147 arm re-scores its artifact on the CTRL-170 HOLD cell (ref_score.py; the ladder and connections do not move). `tilt_inputs`: level_argv; `alt_inputs`: plain_alt_argv;
	`finer_cuts` (CTRL-198, CTRL-208, CTRL-212): finer_cuts.refine on the finished run; `hover_command` (CTRL-218): nominal_hover.with_hover_command,
	before the finer cuts, so that an arm with both differs from the nominal run by its cuts alone; `sideways_sum` (CTRL-221): sideways_sum.with_sideways_sum, last."""
	from wnn.control.controller_grid_search import grid_point_spec
	from wnn.control_bench.teacher_free.finer_cuts import FINER_CUTS, refine
	from wnn.control_bench.teacher_free.nominal_hover import HOVER_COMMANDS, with_hover_command
	from wnn.control_bench.teacher_free.sideways_sum import SIDEWAYS_SUMS, with_sideways_sum
	if sideways_sum not in SIDEWAYS_SUMS:
		raise ValueError(f"sideways_sum {sideways_sum!r} must be one of {SIDEWAYS_SUMS}")
	if finer_cuts not in FINER_CUTS:
		raise ValueError(f"finer_cuts {finer_cuts!r} must be one of {FINER_CUTS}")
	if hover_command not in HOVER_COMMANDS:
		raise ValueError(f"hover_command {hover_command!r} must be one of {HOVER_COMMANDS}")
	from wnn.control.feature_layout import feature_names
	tag, argv, a, ec0, seeds = parse_run(arm, seed, hold=False, tilt_inputs=tilt_inputs, alt_inputs=alt_inputs)   # the ladder flies the base TRAIN mix (module doc)
	sn, bits, on = grid_point(a)
	probe = grid_point_spec(a, ec0, sn, bits, bits, on)
	thr, constant = self_ladder(a, ec0, seeds, probe)
	drop = ()
	if getattr(a, "drop_constant_features", False):
		names = feature_names(probe)
		drop = tuple(names[f] for f in constant)
		log(f"[ctrl147] constant at the self-flown calibration (zero spread): {list(drop) or 'none'}")
	if (arm in HOLD_ARMS) if hold is None else hold:
		tag, argv, a, ec0, seeds = parse_run(arm, seed, hold=True, tilt_inputs=tilt_inputs, alt_inputs=alt_inputs)
		log(f"[ctrl170] HOLD regime: {' '.join(HOLD_OVERRIDES)}, dropped {list(HOLD_DROPPED)} (ladder from the base TRAIN mix)")
	if getattr(a, "drop_constant_features", False):
		a._drop_auto = drop
	spec = grid_point_spec(a, ec0, sn, bits, bits, on)
	genome = fresh_genome(spec, sn, bits, on, seeds.train)
	run = TeacherFreeRun(tag, arm, seed, argv, a, ec0, seeds, spec, genome, list(thr), constant)
	return with_sideways_sum(refine(with_hover_command(run, hover_command), finer_cuts), sideways_sum)


def build(run: TeacherFreeRun, output_cells=None):
	"""The run's controller (the scorers' construction: controller_genome_from_arch + build_controller)."""
	from wnn.control.evaluator import build_controller, controller_genome_from_arch
	return build_controller(controller_genome_from_arch(run.genome, run.spec, run.thresholds, output_cells=output_cells))


def train_evaluator(run: TeacherFreeRun):
	"""The paired run's SEARCH evaluator construction (its packed training config: plant, weather, references)."""
	from wnn.control.evaluator import ControllerEvaluator
	from wnn.control.phased_ga import _rg_config
	a, ec0, seeds = run.a, run.ec0, run.seeds
	return ControllerEvaluator(run.spec, num_eval_episodes=a.eval_episodes, seed=seeds.train, episode_config=ec0,
	                           thresholds=run.thresholds, rg_config=_rg_config(a, ec0, seeds.train), max_train_workers=1,
	                           num_eval_folds=a.num_eval_folds, score_crn=True, max_eval_workers_gpu=False, train_spread=True)


__all__ = ["TeacherFreeRun", "BASE_ARM", "setup", "build", "train_evaluator", "parse_run", "overrides", "HOLD_ARMS",
           "CTRL170_ARMS", "story_of", "hold_argv", "parse_argv", "base_argv", "strip_flags"]
