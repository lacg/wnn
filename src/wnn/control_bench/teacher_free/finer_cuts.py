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

CTRL-208 (section 43), mode `height`: finer cuts on the height-error input, IN its own row. No second row and no moved wire: that row's ten cuts
came from the spread of an untrained drone that falls (out to +-10 m), so on trained flights one or two of them are ever crossed. Its ten cuts
are replaced by HEIGHT_CUTS, the same numbers for every seed; everything else of the run stays, wires included.
"""
import dataclasses

import numpy as np

FINER_CUTS = ("none", "tilt_heading", "height")
TILT_GAP = (0.00785, 0.2011)        # rad: roll_err / pitch_err, 0.45 to 11.5 deg
HEADING_GAP = (0.0044, 0.126)       # rad: yaw_err, 0.25 to 7.2 deg
UNREAD, UNREAD_SOURCE = "yaw_i_pa", "yaw_err_i"
YAW_OFF, YAW_ON = "--no-obs-peraxis-yaw", "--obs-peraxis-yaw"
MID_FLAG = "--obs-mid-twins"
RNG_TAG = 198
HEIGHT_ROW = "alt_err"
HEIGHT_CUTS = (0.01, 0.6)           # m: the innermost and the outermost cut of each side, five per side, log steps


def finer_argv(argv: list) -> list:
	"""The paired run's argv with the extra rows on."""
	if YAW_OFF not in argv or MID_FLAG in argv or "--obs-yaw-err-i" not in argv:
		raise SystemExit(f"CTRL-198: the paired run must carry {YAW_OFF} and --obs-yaw-err-i, and no {MID_FLAG}")
	return [YAW_ON if tok == YAW_OFF else tok for tok in argv] + [MID_FLAG, f"att={TILT_GAP[0]:g}:{TILT_GAP[1]:g}"]


def new_rows(bpf: int) -> dict:
	"""The rows the neurons may read -> their cuts."""
	from wnn.control.mid_twins import MidTwins
	gaps = {"roll_err_m": TILT_GAP, "pitch_err_m": TILT_GAP, "yaw_err_pa": HEADING_GAP}
	return {name: MidTwins.cuts(lo, hi, bpf) for name, (lo, hi) in gaps.items()}


def ladder(thresholds: list, old: list, new: list, bpf: int) -> list:
	"""The paired run's cuts row by row in the new layout, plus the new rows' cuts (the unread copy: its source's)."""
	extra = new_rows(bpf)
	extra[UNREAD] = thresholds[old.index(UNREAD_SOURCE) * bpf:][:bpf]
	if set(new) - set(old) != set(extra) or set(old) - set(new):
		raise SystemExit(f"CTRL-198: unexpected layout change {sorted(set(new) ^ set(old))}")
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


def genome_of(run, spec, old: list, new: list):
	"""The paired run's genome on the new layout, the fresh bits let in."""
	from wnn.control.arch_strategy import default_controller_arch_config
	from wnn.control.evaluator import arch_shape_from_spec
	bpf, config = int(spec.bits_per_feature), default_controller_arch_config(spec)
	rng = np.random.default_rng([int(run.seeds.train), RNG_TAG])
	fresh = {f for f, name in enumerate(new) if name not in old}
	g = run.genome.clone()
	per_bank = len(g.output_sampled) // len(config.rf_bank_masks)
	moved = [[new.index(old[w // bpf]) * bpf + w % bpf for w in wires] for wires in g.output_sampled]
	wired = [rewire(wires, config.rf_feature_masks, fresh, config.rf_bank_masks[n // per_bank], bpf, rng) for n, wires in enumerate(moved)]
	return dataclasses.replace(g, shape=arch_shape_from_spec(spec), output_sampled=wired)


def height_cuts(bpf: int) -> list:
	"""The height row's cuts: bpf // 2 per side from HEIGHT_CUTS[0] to HEIGHT_CUTS[1], both included, in log steps."""
	if bpf % 2:
		raise SystemExit(f"CTRL-208: {bpf} cuts per input do not split into two sides")
	side = np.geomspace(*HEIGHT_CUTS, bpf // 2)
	return [float(x) for x in np.concatenate([-side[::-1], side])]


def refine_height(run):
	"""The TeacherFreeRun `run` with the height row's ten cuts replaced; no other cut, no wire and no setting moves."""
	from wnn.control.feature_layout import feature_names
	bpf = int(run.spec.bits_per_feature)
	at = feature_names(run.spec).index(HEIGHT_ROW) * bpf
	return dataclasses.replace(run, thresholds=[*run.thresholds[:at], *height_cuts(bpf), *run.thresholds[at + bpf:]])


def refine(run, mode: str):
	"""The TeacherFreeRun `run` (law / plain inputs as it was set up) with the finer cuts of `mode`."""
	return {"none": lambda r: r, "tilt_heading": refine_tilt_heading, "height": refine_height}[mode](run)


def refine_tilt_heading(run):
	"""`run` with the ten extra cuts on each of the roll, pitch and heading error inputs."""
	from wnn.control.controller_grid_search import grid_point_spec
	from wnn.control.feature_layout import feature_names
	from wnn.control_bench.teacher_free import run_setup as S
	argv = finer_argv(run.argv)
	a, ec0, seeds = S.parse_argv(argv)
	a._drop_auto = tuple(getattr(run.a, "_drop_auto", ())) + (UNREAD,)
	sn, bits, on = S.grid_point(a)
	spec = grid_point_spec(a, ec0, sn, bits, bits, on)
	old, new = feature_names(run.spec), feature_names(spec)
	return dataclasses.replace(run, argv=argv, a=a, ec0=ec0, seeds=seeds, spec=spec, genome=genome_of(run, spec, old, new),
	                           thresholds=ladder(run.thresholds, old, new, int(spec.bits_per_feature)),
	                           constant=tuple(new.index(old[f]) for f in run.constant))


__all__ = ["FINER_CUTS", "refine", "refine_height", "refine_tilt_heading", "height_cuts", "finer_argv", "new_rows", "ladder", "admit", "rewire", "genome_of"]
