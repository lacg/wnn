"""CTRL-218 (docs/ctrl170_prereg.md section 48): a teacher-free run that assumes the same nominal hover command in every flight.

The paired run draws an error of up to +-10 % on that command per flight and tells the controller the result as its input `coll_cmd`, which no
real drone could. `nominal` takes both away, on the finished set-up:
  the input    --obs-collective-cmd goes: the row leaves the layout with its ten cuts, every other cut stays (the self-flown ladder is not
               fitted again);
  the error    --collective-jitter STEADY, not 0: at 0 the trainer skips that random number (episode_regime.rs jitter_sym), and the path and the
               weather drawn after it would be other ones. hover x (1 + 1e-30 u) is the nominal hover command to the last bit in f32.

The wires that read the row are drawn again by the set-up's own rule for an input no neuron may read (receptive_fields.rs, as for the constant
tgt rows): evenly from the bits of the neuron's own axis that it does not hold yet, in the same slot. No other wire moves.
"""
import dataclasses

import numpy as np

HOVER_COMMANDS = ("varied", "nominal")   # varied = the paired run's own
ROW, ROW_FLAG, ERROR_FLAG = "coll_cmd", "--obs-collective-cmd", "--collective-jitter"
STEADY = 1e-30          # an f32 the trainer still draws for; mismatch/level.py's 1e-300 is 0 there
RNG_TAG = 218


def nominal_argv(argv: list) -> list:
	"""The paired run's argv without the input and without the error."""
	if ROW_FLAG not in argv or ERROR_FLAG in argv:
		raise SystemExit(f"CTRL-218: the paired run must carry {ROW_FLAG} and the default {ERROR_FLAG}")
	return [tok for tok in argv if tok != ROW_FLAG] + [ERROR_FLAG, f"{STEADY:g}"]


def rewired(run) -> list:
	"""The output wires of `run` (its own layout's bit numbers) with the row closed to every neuron."""
	from wnn.control.arch_strategy import default_controller_arch_config
	from wnn.control.recurrent_genome import _project_receptive_fields
	closed = dataclasses.replace(run.spec, drop_features=(*run.spec.drop_features, ROW))
	wires = [list(w) for w in run.genome.output_sampled]
	_project_receptive_fields(wires, run.genome.shape.output_input_space, default_controller_arch_config(closed),
	                          np.random.default_rng([int(run.seeds.train), RNG_TAG]))
	return wires


def with_hover_command(run, hover_command: str):
	"""The TeacherFreeRun `run` under `hover_command`; varied = the run itself."""
	if hover_command == "varied":
		return run
	from wnn.control.controller_grid_search import grid_point_spec
	from wnn.control.evaluator import arch_shape_from_spec
	from wnn.control.feature_layout import feature_names
	from wnn.control_bench.teacher_free import run_setup as S
	argv = nominal_argv(run.argv)
	a, ec0, seeds = S.parse_argv(argv)
	a._drop_auto = tuple(getattr(run.a, "_drop_auto", ()))
	sn, bits, on = S.grid_point(a)
	spec = grid_point_spec(a, ec0, sn, bits, bits, on)
	old, new, bpf = feature_names(run.spec), feature_names(spec), int(spec.bits_per_feature)
	if [name for name in old if name != ROW] != new:
		raise SystemExit(f"CTRL-218: unexpected layout change {sorted(set(new) ^ set(old))}")
	at = old.index(ROW)
	wires = [[w - bpf * (w // bpf > at) for w in neuron] for neuron in rewired(run)]
	return dataclasses.replace(run, argv=argv, a=a, ec0=ec0, seeds=seeds, spec=spec,
	                           genome=dataclasses.replace(run.genome.clone(), shape=arch_shape_from_spec(spec), output_sampled=wires),
	                           thresholds=[*run.thresholds[:at * bpf], *run.thresholds[(at + 1) * bpf:]],
	                           constant=tuple(new.index(old[f]) for f in run.constant))


__all__ = ["HOVER_COMMANDS", "with_hover_command", "nominal_argv", "rewired"]
