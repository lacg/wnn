"""CTRL-221 (docs/ctrl221_sideways_sum_prereg.md): a teacher-free run that also reads the running sum of its measured sideways position error, the I of a PID.

Two rows, e_x_i (world x) and e_y_i (world y), m s: S <- S + e dt on every physical step, e = reference - measured position. Zero at the start of a flight,
within a bound, and it waits while the hint's position law stands at its tilt limit. The rows are CTRL-131's with the plain sum in place of the leaky average
(controller/tail_extra.rs; the two rules are the classical rows' own, controller/sideways_integral.rs), so wnn.control is not touched: its
spec carries the number to every host that builds the controller, and a number below 0 is the sum's bound (WnnController obs_pos_err_xy_i = -bound).
phased_ga's own flag takes a leak only, so the spec is set after the parse, and a trained memory names the option in its saved config.

Cuts: five per side, even steps in log, fixed numbers, the same for every seed, chosen from the sum's range on private drones (sum_range.py). That range grows with
the length of the training flight, and a cut no training flight crosses is a bit no cell has learned, so there are two sets:
  near   for training flights of 5 s: 0.05 to 0.5 m s, bound 1 (95 % of the values are below 0.52, the largest of 1 800 was 0.995)
  wide   for training flights of 15 s: 0.05 to 1.4 m s, bound 2 (95 % below 1.42)
The self-flown ladder of the other rows is not fitted again.
Wires: each neuron's 24 stay 24; the new bits come in by finer_cuts' reservoir sampling, inside the neuron's own axis and among its cross wires apart.
"""
import copy
import dataclasses

SCALES = {"near": (0.05, 0.5, 1.0), "wide": (0.05, 1.4, 2.0)}   # m s: the innermost and the outermost cut of each side, the bound
SIDEWAYS_SUMS = ("none", *SCALES)
ROWS = ("e_x_i", "e_y_i")
RNG_TAG = 221


def with_sideways_sum(run, mode: str):
	"""The TeacherFreeRun `run` with the two rows; none = the run itself. After every other change of the set-up."""
	if mode == "none":
		return run
	from wnn.control.feature_layout import feature_names
	from wnn.control_bench.teacher_free.finer_cuts import genome_of, laid_out, log_cuts
	need_the_wheel()
	if getattr(run.spec, "obs_pos_err_xy_i", None) is not None:
		raise SystemExit("CTRL-221: the paired run already reads a position-error integral")
	inner, outer, bound = SCALES[mode]
	a = copy.copy(run.a)
	a.obs_pos_err_xy_i = -bound
	spec = dataclasses.replace(run.spec, obs_pos_err_xy_i=-bound)
	old, new, bpf = feature_names(run.spec), feature_names(spec), int(spec.bits_per_feature)
	return dataclasses.replace(run, a=a, spec=spec, genome=genome_of(run, spec, old, new, RNG_TAG),
	                           thresholds=laid_out(run.thresholds, old, new, bpf, {row: log_cuts(inner, outer, bpf) for row in ROWS}),
	                           constant=tuple(new.index(old[f]) for f in run.constant))


def need_the_wheel() -> None:
	import wnn.control._accel as A
	if not getattr(A, "SIDEWAYS_SUM", False):
		raise SystemExit("CTRL-221: this ram_controller wheel has no sideways sum (SIDEWAYS_SUM)")


__all__ = ["SIDEWAYS_SUMS", "ROWS", "SCALES", "with_sideways_sum"]
