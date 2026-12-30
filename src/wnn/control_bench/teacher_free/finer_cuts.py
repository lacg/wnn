"""CTRL-198 (docs/ctrl170_prereg.md section 39): a teacher-free run with ten more cuts on the roll, pitch and heading error inputs.

A row holds bits_per_feature (10) cuts, so more cuts of one input are a second row with the SAME value and its own cuts, the way the paired
run already carries its outer twins. The rows come from existing phased_ga options, wnn.control is not touched:
  roll_err_m, pitch_err_m   --obs-mid-twins att=0.00785:0.2011
  yaw_err_pa                --obs-peraxis-yaw: controller.rs pushes there the value of yaw_err, bit for bit
That flag also brings yaw_i_pa, a second copy of the heading integral. No neuron may read it (a dropped row): on section 36's recordings more
cuts there added nothing and pushed out more old wires.
Cuts: 5 per side, evenly spaced in log between the two cuts that border the gap (MidTwins.cuts), neither border repeated. Fixed numbers, the
same for every seed. Every old cut stays, copied from the paired run's own setup.

Wiring: neurons and address bits per neuron stay, so a neuron can read a new bit only in place of an old one. Each neuron starts from the
paired run's wires and lets the new bits in by reservoir sampling, inside its family and among its cross wires apart: the result is a
uniform draw from the larger pool that keeps as many old wires as such a draw can.

CTRL-208 (section 43), mode `position`: the same for the two sideways position-error inputs, e_x and e_y, whose cuts leave about 0.33 m around
zero in one interval:
  e_x_m, e_y_m              --obs-mid-twins pos=0.005:0.25

CTRL-212 (section 46), mode `height`: finer cuts on the height-error input, IN its own row. No second row and no moved wire: that row's ten
cuts came from the spread of an untrained drone that falls (out to +-8 to 11 m), so trained flights cross only one or two of them. They are
replaced by HEIGHT_CUTS, the same numbers for every seed. Mode `position_height`: that and `position`, each exactly as alone.

CTRL-223, mode `tilt_heading_position`: the `tilt_heading` run as it is, then `position` on it: the same cuts as each alone, and against
CTRL-216's run only the wires that go to the two new position rows move.

CTRL-224, mode `tilt_heading_position_rate`: CTRL-223's run as it is, then ten more cuts on each of the roll and pitch turn-rate inputs, whose
own cuts leave 0.026 to 0.80 rad/s on each side in one interval:
  gyro_x_m, gyro_y_m        --obs-mid-twins gyro=0.026:0.8
"""
import dataclasses

import numpy as np

FINER_CUTS = ("none", "tilt_heading", "position", "height", "position_height", "tilt_heading_position", "tilt_heading_position_rate")
ON_TOP = {"tilt_heading_position": ("tilt_heading", "position"), "tilt_heading_position_rate": ("tilt_heading_position", "rate")}   # mode -> the run it starts from, the cuts added to it
WITH_HEIGHT = {"height": "none", "position_height": "position"}   # the modes that replace the height row's cuts -> the rest of the mode
TILT_GAP = (0.00785, 0.2011)        # rad: roll_err / pitch_err, 0.45 to 11.5 deg
HEADING_GAP = (0.0044, 0.126)       # rad: yaw_err, 0.25 to 7.2 deg
POSITION_GAP = (0.005, 0.25)        # m: e_x / e_y, from the sensor's noise and delay to just past the old gap's edge (0.16 m on average)
RATE_GAP = (0.026, 0.8)             # rad/s: gyro_x / gyro_y, between the third and the fourth cut of each side
UNREAD, UNREAD_SOURCE = "yaw_i_pa", "yaw_err_i"
YAW_OFF, YAW_ON = "--no-obs-peraxis-yaw", "--obs-peraxis-yaw"
MID_FLAG = "--obs-mid-twins"
RNG_TAG = 198
HEIGHT_ROW = "alt_err"
HEIGHT_CUTS = (0.01, 0.6)           # m: the innermost and the outermost cut of each side, five per side, log steps


def finer_argv(argv: list, mode: str) -> list:
	"""The paired run's argv with the extra rows on."""
	tilt, sideways, rate = (f"{group}={lo:g}:{hi:g}" for group, (lo, hi) in (("att", TILT_GAP), ("pos", POSITION_GAP), ("gyro", RATE_GAP)))
	under = {"position": (tilt, sideways), "rate": (f"{tilt},{sideways}", rate)}   # what may lie under it, and what it adds (CTRL-223, CTRL-224)
	if MID_FLAG in argv:
		at = argv.index(MID_FLAG) + 1
		if mode not in under or argv[at] != under[mode][0]:
			raise SystemExit(f"finer cuts: the paired run already carries {MID_FLAG}")
		return [*argv[:at], f"{argv[at]},{under[mode][1]}", *argv[at + 1:]]
	if mode == "position":
		return [*argv, MID_FLAG, sideways]
	if mode == "rate":
		raise SystemExit("finer cuts: the turn-rate cuts go on CTRL-223's run only")
	if YAW_OFF not in argv or "--obs-yaw-err-i" not in argv:
		raise SystemExit(f"CTRL-198: the paired run must carry {YAW_OFF} and --obs-yaw-err-i")
	return [YAW_ON if tok == YAW_OFF else tok for tok in argv] + [MID_FLAG, tilt]


def new_rows(bpf: int, mode: str) -> dict:
	"""The rows the neurons may read -> their cuts."""
	from wnn.control.mid_twins import MidTwins
	gaps = {"tilt_heading": {"roll_err_m": TILT_GAP, "pitch_err_m": TILT_GAP, "yaw_err_pa": HEADING_GAP},
	        "position": {"e_x_m": POSITION_GAP, "e_y_m": POSITION_GAP}, "rate": {"gyro_x_m": RATE_GAP, "gyro_y_m": RATE_GAP}}[mode]
	return {name: MidTwins.cuts(lo, hi, bpf) for name, (lo, hi) in gaps.items()}


def ladder(thresholds: list, old: list, new: list, bpf: int, mode: str) -> list:
	"""The paired run's cuts row by row in the new layout, plus the new rows' cuts (the unread copy: its source's)."""
	extra = new_rows(bpf, mode)
	if mode == "tilt_heading":
		extra[UNREAD] = thresholds[old.index(UNREAD_SOURCE) * bpf:][:bpf]
	return laid_out(thresholds, old, new, bpf, extra)


def laid_out(thresholds: list, old: list, new: list, bpf: int, extra: dict) -> list:
	"""The cuts row by row in the new layout: an old row keeps its own, the new ones take `extra`'s."""
	if set(new) - set(old) != set(extra) or set(old) - set(new):
		raise SystemExit(f"finer cuts: unexpected layout change {sorted(set(new) ^ set(old))}")
	rows = {name: thresholds[i * bpf:(i + 1) * bpf] for i, name in enumerate(old)}
	return [float(t) for name in new for t in (extra[name] if name in extra else rows[name])]


def admit(wires: list, pool: int, bits: list, rng) -> list:
	"""Reservoir sampling: `wires` is a uniform draw from `pool` bits; the result is one from the pool plus `bits`."""
	out = list(wires)
	for i, bit in enumerate(bits):
		j = int(rng.integers(pool + i + 1))
		if j < len(out):
			out[j] = bit
	return out


def rewire(wires: list, masks: list, fresh: set, family: int, bpf: int, rng) -> list:
	"""One neuron's wires (new layout's bit numbers) with the fresh rows' bits let in; slots keep their place."""
	out = list(wires)
	for own in (True, False):
		rows = [f for f, m in enumerate(masks) if m and bool(m & family) == own]
		slots = [k for k, w in enumerate(wires) if bool(masks[w // bpf] & family) == own]
		pool = bpf * sum(f not in fresh for f in rows)
		bits = [f * bpf + b for f in rows if f in fresh for b in range(bpf)]
		for k, w in zip(slots, admit([wires[k] for k in slots], pool, bits, rng), strict=True):
			out[k] = w
	return out


def genome_of(run, spec, old: list, new: list, tag: int = RNG_TAG):
	"""The paired run's genome on the new layout, the fresh bits let in (`tag`: the draw's own number)."""
	from wnn.control.arch_strategy import default_controller_arch_config
	from wnn.control.evaluator import arch_shape_from_spec
	bpf, config = int(spec.bits_per_feature), default_controller_arch_config(spec)
	rng = np.random.default_rng([int(run.seeds.train), tag])
	fresh = {f for f, name in enumerate(new) if name not in old}
	g = run.genome.clone()
	per_bank = len(g.output_sampled) // len(config.rf_bank_masks)
	moved = [[new.index(old[w // bpf]) * bpf + w % bpf for w in wires] for wires in g.output_sampled]
	wired = [rewire(wires, config.rf_feature_masks, fresh, config.rf_bank_masks[n // per_bank], bpf, rng) for n, wires in enumerate(moved)]
	return dataclasses.replace(g, shape=arch_shape_from_spec(spec), output_sampled=wired)


def height_cuts(bpf: int) -> list:
	"""The height row's cuts."""
	return log_cuts(*HEIGHT_CUTS, bpf)


def log_cuts(inner: float, outer: float, bpf: int) -> list:
	"""bpf // 2 cuts per side from `inner` to `outer`, both included, in log steps."""
	if bpf % 2:
		raise SystemExit(f"finer cuts: {bpf} cuts per input do not split into two sides")
	side = np.geomspace(inner, outer, bpf // 2)
	return [float(x) for x in np.concatenate([-side[::-1], side])]


def refine_height(run):
	"""The TeacherFreeRun `run` with the height row's ten cuts replaced; no other cut, no wire and no setting moves."""
	from wnn.control.feature_layout import feature_names
	bpf = int(run.spec.bits_per_feature)
	at = feature_names(run.spec).index(HEIGHT_ROW) * bpf
	return dataclasses.replace(run, thresholds=[*run.thresholds[:at], *height_cuts(bpf), *run.thresholds[at + bpf:]])


def refine(run, mode: str):
	"""The TeacherFreeRun `run` (law / plain inputs as it was set up) with the finer cuts of `mode`; none = the run itself."""
	if mode in WITH_HEIGHT:
		return refine(refine_height(run), WITH_HEIGHT[mode])
	if mode in ON_TOP:
		under, added = ON_TOP[mode]
		return refine(refine(run, under), added)
	if mode == "none":
		return run
	from wnn.control.controller_grid_search import grid_point_spec
	from wnn.control.feature_layout import feature_names
	from wnn.control_bench.teacher_free import run_setup as S
	argv = finer_argv(run.argv, mode)
	a, ec0, seeds = S.parse_argv(argv)
	a._drop_auto = tuple(getattr(run.a, "_drop_auto", ())) + ((UNREAD,) if mode == "tilt_heading" else ())
	sn, bits, on = S.grid_point(a)
	spec = grid_point_spec(a, ec0, sn, bits, bits, on)
	old, new = feature_names(run.spec), feature_names(spec)
	return dataclasses.replace(run, argv=argv, a=a, ec0=ec0, seeds=seeds, spec=spec, genome=genome_of(run, spec, old, new),
	                           thresholds=ladder(run.thresholds, old, new, int(spec.bits_per_feature), mode),
	                           constant=tuple(new.index(old[f]) for f in run.constant))


__all__ = ["FINER_CUTS", "refine", "refine_height", "height_cuts", "log_cuts", "finer_argv", "new_rows", "ladder", "laid_out", "admit", "rewire", "genome_of"]
