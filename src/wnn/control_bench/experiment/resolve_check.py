"""Does an arm RESOLVE like its parent except for its own flags? (WNN-7: the generic form of the per-story validate()
HX hash: the old drivers hashed the resolved args / ctbr / EpisodeConfig minus a hand-written skip list per story.)

resolved(argv) parses the argv with phased_ga's own parser and resolvers (resolve_track_args, episode_config_from_args,
_resolve_ctbr, resolve_block10_args) and returns {group: {name: repr(value)}} for args, ctbr and ec, plus the
calibration token. check_arm() then requires:
  args  changed ⊆ the argparse dests of the arm's flags ∪ the save-path dests
  ctbr  changed ⊆ the arm's declared allow_ctbr (default: unchanged)
  ec    changed ⊆ the arm's declared allow_ec
"""
import ast
import contextlib
import dataclasses as dc
import io
import shlex

SAVE_DESTS = ("save_stage_checkpoints", "save_winner")


def resolved_args(toks: list) -> tuple:
	"""(args, EpisodeConfig) after phased_ga's own parser and resolvers."""
	from wnn.control import phased_ga as p
	from wnn.control.tracking import resolve_track_args
	a = p.build_arg_parser().parse_args(toks)
	with contextlib.redirect_stdout(io.StringIO()):   # the resolvers announce themselves ([CTBR] ...)
		resolve_track_args(a)
		ec = p.episode_config_from_args(a)
		p._resolve_ctbr(a, ec)
		p.resolve_block10_args(a)
	return a, ec


def resolved(toks: list) -> dict:
	from wnn.control import phased_ga as p
	a, ec = resolved_args(toks)
	return dict(args={k: repr(v) for k, v in vars(a).items() if not k.startswith("_")},
	            ctbr={k: repr(v) for k, v in a._ctbr.items()},
	            ec={f.name: repr(getattr(ec, f.name)) for f in dc.fields(ec)},
	            cal=p.calibration_from_args(a).token())


def flag_dests(flags) -> set:
	from wnn.control import phased_ga as p
	by_flag = {o: act.dest for act in p.build_arg_parser()._actions for o in act.option_strings}
	missing = [f for f in flags if f not in by_flag]
	if missing:
		raise SystemExit(f"flags {missing} are not phased_ga options")
	return {by_flag[f] for f in flags}


def changed(r0: dict, r1: dict, group: str) -> set:
	a, b = r0[group], r1[group]
	return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


def check_arm(parent_toks: list, arm_toks: list, arm) -> str:
	"""'' when the arm resolves like its parent beyond its own flags, else the violation."""
	flags = {f for f, _ in arm.replace} | set(arm.remove) | {f for f, _ in arm.add}
	r0, r1 = resolved(parent_toks), resolved(arm_toks)
	extra_args = changed(r0, r1, "args") - flag_dests(flags) - set(SAVE_DESTS)
	extra_ec = changed(r0, r1, "ec") - set(arm.allow_ec)
	extra_ctbr = changed(r0, r1, "ctbr") - set(arm.allow_ctbr)
	bad = [f"{g}: {sorted(x)}" for g, x in (("args", extra_args), ("ec", extra_ec), ("ctbr", extra_ctbr)) if x]
	return "; ".join(bad)


def kernel_dims(toks: list) -> tuple:
	"""(feature rows, input window) of the run's controller, from the grid's own spec builder."""
	from wnn.control.controller_grid_search import grid_point_spec
	a, ec = resolved_args(toks)
	with contextlib.redirect_stdout(io.StringIO()):
		spec = grid_point_spec(a, ec, a.grid_state_neurons[0], a.grid_bits[0], a.grid_bits[0],
		                       (a.grid_output_neurons or [None])[0])
	return spec.num_features(), spec.input_window_k


def kernel_problem(features: int, window: int, accel) -> str:
	"""'' when the Metal rollout kernel can hold the controller (CTRL-160: TWTMMP's 43 x 4 died at its first score)."""
	max_f, max_ring = accel.METAL_MAX_FEATURES, accel.METAL_MAX_RING_FLOATS
	if features <= max_f and features * window <= max_ring:
		return ""
	return (f"the Metal kernel cannot score {features} features x window {window} = {features * window} floats "
	        f"(max {max_f} features, ring {max_ring})")


def describe(toks: list) -> str:
	"""A one-line resolved summary for the dry-run (steps, horizon, folds, units, val, sensor, track, alt)."""
	r = resolved(toks)
	A, E = r["args"], r["ec"]
	return (f"seed {A['base_seed']} | steps {E['steps_per_episode']} dt {E['dt']} | folds {A['num_eval_folds']} | "
	        f"test {len(ast.literal_eval(A['test_seeds']))} units | val {A['val_units']} {A['select_tail']} T={A.get('track_val_T')} hold={A.get('select_hold', 'off')} | "
	        f"track {A.get('track', 'off')} | TIR {A.get('track_input_range')} | ALT {A.get('alt_integral')} | CAL {r['cal']}")


def quote(toks: list) -> str:
	return " ".join(shlex.quote(t) for t in toks)
