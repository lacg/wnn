"""The row-B / rival-probe fixture builders: one `key v v v ...` line per argument of score_classical_baseline, built
by the same calls classical_baseline.teacher_metrics makes (nothing re-derived, nothing re-sampled in Rust).
WNN-7: moved here from scripts/ctrl_indi_val_fixture.py (the script keeps its CLI and imports these)."""
import inspect


def fields(a, ec, unit: int) -> dict:
	"""Every keyword of the rival row, as classical_baseline.teacher_metrics builds it."""
	from wnn.control import classical_baseline as CB
	draw = CB.HoldoutDraw(seed=unit, episodes=a.test_episodes, steps=ec.steps_per_episode,
	                      eval_folds=a.num_eval_folds)
	q0, w0, f = CB._episode_fields(ec, draw)
	f = {**f, **ec.airframe_kwargs(), **ec.motor_lag_kwargs(), **CB.TeacherFeed(use_estimator=True).fields(),
	     **CB._stage1_fields(ec, draw), **CB._abi32_fields(ec), **ec.stress_kwargs(),  # CTRL-83 D1/D3
	     **ec.alt_integral_kwargs(),  # CTRL-103 (ABI 80): the L3 mode, as teacher_metrics passes it (off -> {})
	     "ctbr_outer_hold": int(a.action_repeat)}
	return {"init_qs": list(q0), "init_omegas": list(w0), "steps": draw.steps, "stable_deg": draw.stable_deg, **f}


# Knobs of an opt-in output sink: they only configure that sink (None = off), never the row, and the cargo probe
# applies its own constant. Their wheel default is a Rust const, which inspect shows as `...` (not a plain default).
# CTRL-119 (ABI 85): the trace pair (track_trace_out / track_trace_eps) defaults to None, so with_defaults already
# leaves it out; a fixture asks the probe for a trace with its own `track_trace_eps` line (rowb.trace_lines).
SINK_KNOBS = {"fail_m": "fail_out"}   # CTRL-110 (ABI 84): the track-fail threshold of the opt-in fail_out sink


def with_defaults(fields: dict, scorer) -> dict:
	"""Fill the arguments the row leaves at the scorer's own default, read from the
	wheel's signature (never copied by hand)."""
	out = dict(fields)
	for name, p in inspect.signature(scorer).parameters.items():
		if name in out or name == "teacher_id" or name in SINK_KNOBS:
			continue
		if p.default is None:
			continue  # an opt-in output sink (axis_out, ABI 56) — not an argument of the row
		if p.default is inspect.Parameter.empty or p.default is Ellipsis:
			raise SystemExit(f"argument {name} is neither supplied by the row nor a plain default")
		out[name] = p.default
	return out


# String-valued row arguments, written as their index (the fixture is numeric; rival_probe_tests::Unit decodes the
# same order). CTRL-117 (ABI 85): the G5 tracking attitude-error reference, 0 led | 1 now (absent key = led).
ENUM_KEYS = {"track_att_ref": ("led", "now")}


def line(key: str, v) -> str:
	if key in ENUM_KEYS:
		return f"{key} {float(ENUM_KEYS[key].index(v))!r}"
	vals = v if isinstance(v, (list, tuple)) else [v]
	if key == "dist_seed":
		return f"{key} {int(vals[0])}"
	return key + " " + " ".join(repr(float(x)) for x in vals)
