"""CTRL-101 Phase A (controller ABI 78): the tracking task's run-level helpers.

  * track_from_args / add_track_args / resolve_track_args — the CLI (phased_ga) and its
    refusals (design §8.1): --track needs --translation --obs-pos-err-xy --obs-vel-xy (and
    --xy-offset > 0); the student's tracking rows need --track; TT-1 (--track-teacher preview)
    is not built (G0c: not triggered, Amendment 1).
  * refuse_constant_track_rows — the §2.1 item-8 guard: a run whose enabled tracking rows
    calibrated CONSTANT would have --drop-constant-features drop the feed-forward silently;
    refused at the fit, whatever the drop flag.
  * parse_track_test / summarize_sink — the TEST read: per period, §6.1's aggregation of the
    scorers' SINK-float per-episode sink (success-conditioned means + the pooled RMSE).
"""

from __future__ import annotations

import argparse
import math

from wnn.control.track_config import ATT_REFS, TrackConfig

# ref_table.rs TRACK_SINK (ram_controller.TRACK_SINK; wnn.control._accel asserts the two agree):
# [Σe3², Σexy², Σexy, max e3, crashed, crash step, n_W, Σe3] — Σe3 appended at controller ABI 94 (MEDxyz).
SINK = 8


def add_track_args(ap) -> None:
	"""The CTRL-101 flags (all default OFF ⇒ today's behaviour)."""
	g = ap.add_argument_group("figure-8 tracking (CTRL-101, controller ABI 78)")
	_accept_negative_number_lists(ap)
	g.add_argument("--track", choices=("off", "fig8"), default="off",
	               help="train on the figure-8 TRACKING mix (design §1.3): every training episode draws its "
	                    "reference after the collective jitter; GA-search pools fly randomised folds. Needs "
	                    "--translation --obs-pos-err-xy --obs-vel-xy --xy-offset > 0.")
	g.add_argument("--track-T-range", type=float, nargs=2, default=(3.5, 20.0), metavar=("LO", "HI"),
	               help="TRAIN period range (s), log-uniform (D3). Default 3.5 20.")
	g.add_argument("--track-T-dist", default="loguniform", metavar="loguniform|freq|fastmix:P:LO:HI",
	               help="CTRL-107 lever 2 (controller ABI 83): the TRAIN period distribution on --track-T-range. "
	                    "loguniform = today (default); freq = 1/T uniform; fastmix:P:LO:HI = with probability P "
	                    "log-uniform on [LO, HI], else today's (LO/HI inside the range). Needs --track fig8.")
	g.add_argument("--track-hold-frac", type=float, default=0.25, help="TRAIN fraction of hold episodes (D3).")
	g.add_argument("--track-ramp-frac", type=float, default=0.25,
	               help="TRAIN fraction of ramp-from-hover starts (the rest start ON the reference AT SPEED).")
	g.add_argument("--track-ramp-s", type=float, default=1.0, help="the C² smoothstep ramp from hover (s).")
	g.add_argument("--track-rotate", action=argparse.BooleanOptionalAction, default=True,
	               help="TRAIN: random rotation ψ_r of the figure (x and y are the same physics). Default on.")
	g.add_argument("--track-lead-s", type=float, default=0.15,
	               help="Amendment 1: τ of the feed-forward lead (teacher / rivals a_ref + k_d·v_ref at t+τ; "
	                    "the student's ar rows read a_ref(t+τ)). Default 0.15.")
	g.add_argument("--track-max-tilt-deg", type=float, default=40.0,
	               help="D5: the position loop's tilt clamp under tracking (teacher, rivals, student law, G5).")
	g.add_argument("--track-att-ref", choices=ATT_REFS, default="led",
	               help="CTRL-117 (controller ABI 85): the G5 TRACKING attitude-error reference (fitness err / steady / "
	                    "stable, select-tail, the trainer's gate / checkpoint): the tracking law's tilt on led = "
	                    "a_ref(t + lead) (today, default) or now = a_ref(t) — a perfect tracker with the ~0.15 s tilt-chain "
	                    "delay scores ~12 deg under led at T=3.5, ~0 under now. The student's ar rows and the teacher's "
	                    "labels keep the lead. Needs --track fig8 and --att-err-ref tilt.")
	g.add_argument("--track-crash-m", type=float, default=1.0, help="D7: lost-track threshold (3-D error, m).")
	g.add_argument("--track-eval-T", type=float, default=None,
	               help="the figure a REPORT / VAL pool flies (s); unset = hold episodes (zero table).")
	g.add_argument("--track-teacher", choices=("ff", "preview"), default="ff",
	               help="ff = TT-0 + Amendment 1 (built); preview = TT-1 (NOT built — refused).")
	g.add_argument("--obs-vel-err-xy", action="store_true",
	               help="student input ev_x, ev_y = v_ref − v (2 rows at the layout's tail). Needs --track.")
	g.add_argument("--obs-acc-ref-xy", action="store_true",
	               help="student input ar_x, ar_y = a_ref(t + lead) (2 rows at the tail). Needs --track.")
	g.add_argument("--track-test", default=None, metavar="fig8:T1,T2,..",
	               help="the TEST read's figure periods (s), e.g. fig8:15,5.5,3.5 (logs/controller/ctrl101/track.py).")
	g.add_argument("--track-laps", type=float, default=4.0, help="TEST: laps after the ramp (window (t_r, t_r + laps·T]).")
	g.add_argument("--obs-pos-err-xy-i", type=float, default=None, metavar="LEAK",
	               help="CTRL-131 (controller ABI 86): student inputs e_x_i, e_y_i = the leaky, normalised integral of its "
	                    "own position error, I <- LEAK*I + (1-LEAK)*e per physical step (an EMA of e, metres; "
	                    "time constant dt/(1-LEAK)), 2 rows after the tracking rows. Needs --track and the tracking rows.")
	g.add_argument("--obs-outer-twins", default=None, metavar="GROUP=C:B,..",
	               help="CTRL-132 (controller ABI 86): an outer-range TWIN of each row of the named groups (gyro = gyro_x/y, "
	                    "att = roll/pitch_err, atti = roll/pitch_i, acc = acc_x/y, vz) — the same raw value with a fixed "
	                    "ladder past the source's outer cut C out to B (wnn/control/outer_twins.py); the source rows keep "
	                    "every cut. Rows after the integral pair. Needs --track and the tracking rows.")
	g.add_argument("--obs-accz-twin", default=None, metavar="LO_B:LO_C:HI_C:HI_B",
	               help="CTRL-144 arm A (no ABI change): a g-centred outer TWIN of acc_z (row acc_z_o, the last twin) — "
	                    "the same raw BODY-z specific force (m/s^2) with a FIXED asymmetric ladder, bits_per_feature/2 "
	                    "cuts per side log-uniform in |acc_z - g| from LO_C / HI_C out to LO_B / HI_B "
	                    "(wnn/control/accz_twin.py; e.g. 6.91:9.56:10.81:14.71). acc_z keeps its fitted cuts; the "
	                    "first twin cut must lie past them (checked per fit). Needs --track and the tracking rows.")
	g.add_argument("--obs-mid-twins", default=None, metavar="GROUP=C:B,..",
	               help="CTRL-157/158 (controller ABI 101): a MID-range TWIN of each row of the named groups (gyro = "
	                    "gyro_x/y, att = roll/pitch_err in rad, pos = e_x/e_y in m) — the same raw value with a FIXED "
	                    "ladder strictly inside (C, B), bits_per_feature/2 cuts per side log-uniform (wnn/control/"
	                    "mid_twins.py): it splits the one coarse source bin over C..B. The source rows keep every cut. "
	                    "Rows after the outer twins. Needs --track and the tracking rows.")
	g.add_argument("--obs-thrust-err", action="store_true", default=False,
	               help="CTRL-144 arm B (controller ABI 88): one row fz_err = acc_z - sqrt(a_cmd,x^2 + a_cmd,y^2 + g^2) "
	                    "(m/s^2), a_cmd = the student's tracking tilt law command (ar + wn^2 e + 2 zeta wn ev): the "
	                    "measured BODY-z specific force minus the commanded specific thrust, no privileged information. "
	                    "LAST row of the extra block; centred ladder, 2 inner pairs kept, outer cuts to -2.9 / +4.9 "
	                    "(wnn/control/thrust_err.py). Needs --track, --att-err-ref tilt, --obs-tilt-ref-err and "
	                    "--obs-vel-err-xy.")
	g.add_argument("--obs-thrust-err-cuts", default=None, metavar="C1:C2:..",
	               help="CTRL-144 arm B(c): the fz_err ladder FIXED to these cuts (m/s^2) instead of the data-placed "
	                    "one: exactly bits_per_feature cuts, strictly ascending, first -2.9 and last +4.9 (the "
	                    "physical reach), none inside (-0.2, +0.2) (the accelerometer noise band). Needs "
	                    "--obs-thrust-err. Unset = the data-placed ladder (wnn/control/thrust_err.py).")
	g.add_argument("--track-input-range", default=None, metavar="ar=C:B,ev=C:B",
	               help="CTRL-107 lever 1: the tracking rows named (ar = ar_x/ar_y, ev = ev_x/ev_y) take a FIXED "
	                    "log-uniform ladder, cuts +-C*r^k (k < bits_per_feature/2, r = (B/C)^(2/bits_per_feature)), "
	                    "instead of the quantile fit; every other row is untouched. Unset = today's ladder. "
	                    "Needs the named rows (--obs-acc-ref-xy / --obs-vel-err-xy).")


def _accept_negative_number_lists(ap) -> None:
	"""--obs-thrust-err-cuts -2.9:-1.6:..: argparse reads a token that starts with '-' as an OPTION unless it is a
	single negative number, so a colon list starting with a negative cut would be refused ('expected one argument').
	This parser also reads colon lists of numbers as values. No flag is spelled like one, so no argv that parsed
	before parses differently (a token it newly accepts was an error before)."""
	import re
	ap._negative_number_matcher = re.compile(r"^-\d+$|^-\d*\.\d+$|^-?\d*\.?\d+(:-?\d*\.?\d+)+$")


def track_from_args(args) -> "TrackConfig | None":
	if getattr(args, "track", "off") == "off":
		return None
	return TrackConfig(
		kind=str(args.track), t_lo=float(args.track_T_range[0]), t_hi=float(args.track_T_range[1]),
		hold_frac=float(args.track_hold_frac), ramp_frac=float(args.track_ramp_frac), ramp_s=float(args.track_ramp_s),
		rotate=bool(args.track_rotate), lead_s=float(args.track_lead_s), max_tilt_deg=float(args.track_max_tilt_deg),
		crash_m=float(args.track_crash_m), eval_period_s=getattr(args, "track_eval_T", None),
		t_dist=str(getattr(args, "track_T_dist", "loguniform")), att_ref=str(getattr(args, "track_att_ref", "led")))


def resolve_track_args(args) -> None:
	"""The §8.1 refusals, at argv time (SystemExit with the flag names)."""
	rows = bool(getattr(args, "obs_vel_err_xy", False) or getattr(args, "obs_acc_ref_xy", False))
	on = getattr(args, "track", "off") != "off"
	if rows and not on:
		raise SystemExit("--obs-vel-err-xy / --obs-acc-ref-xy need --track fig8: the rows read the reference.")
	if getattr(args, "track_teacher", "ff") == "preview":
		raise SystemExit("--track-teacher preview is TT-1, which is NOT built (G0c not triggered; Amendment 1).")
	if getattr(args, "track_test", None):
		parse_track_test(args.track_test)
	_resolve_track_input_range(args)
	_resolve_tail_extra(args)
	_resolve_thrust_err(args, on)
	if not on and getattr(args, "track_T_dist", "loguniform") != "loguniform":
		raise SystemExit("--track-T-dist needs --track fig8: it shapes the TRAINING figures' periods.")
	_resolve_track_att_ref(args, on)
	if not on:
		return
	need = {"--translation": getattr(args, "translation", False),
	        "--obs-pos-err-xy": getattr(args, "obs_pos_err_xy", False),
	        "--obs-vel-xy": getattr(args, "obs_vel_xy", False),
	        "--xy-offset > 0": float(getattr(args, "xy_offset", 0.0)) > 0.0}
	missing = [k for k, v in need.items() if not v]
	if missing:
		raise SystemExit(f"--track needs {', '.join(missing)}: tracking is a horizontal-position task.")
	if getattr(args, "obs_tilt_ref_err", False) and getattr(args, "obs_acc_ref_xy", False) and not getattr(args, "obs_vel_err_xy", False):
		raise SystemExit("--obs-acc-ref-xy with --obs-tilt-ref-err needs --obs-vel-err-xy: the tracking tilt law damps on v_ref − v.")
	try:
		track_from_args(args).validate()
	except ValueError as e:
		raise SystemExit(f"--track-*: {e}")


def _resolve_track_att_ref(args, on: bool) -> None:
	"""CTRL-117: --track-att-ref now moves the TRACKING G5 tilt reference — it needs a reference
	(--track fig8) and the tilt attitude-error reference (--att-err-ref tilt)."""
	mode = getattr(args, "track_att_ref", "led")
	if mode == "led":
		return
	if not on:
		raise SystemExit(f"--track-att-ref {mode} needs --track fig8: it moves the TRACKING attitude-error reference.")
	if getattr(args, "att_err_ref", "level") != "tilt":
		raise SystemExit(f"--track-att-ref {mode} needs --att-err-ref tilt: the LEVEL reference has no tracking tilt.")


def _resolve_track_input_range(args) -> None:
	"""CTRL-107: --track-input-range parses, and every group it names has its rows enabled."""
	spec = getattr(args, "track_input_range", None)
	if spec is None:
		return
	from wnn.control.track_input_range import TrackInputRange, TRACK_RANGE_ROW_FLAGS
	try:
		rng = TrackInputRange.parse(spec)
	except ValueError as e:
		raise SystemExit(f"--track-input-range: {e}")
	on = {"ar": getattr(args, "obs_acc_ref_xy", False), "ev": getattr(args, "obs_vel_err_xy", False)}
	off = [TRACK_RANGE_ROW_FLAGS[g] for g, _, _ in rng.groups if not on[g]]
	if off:
		raise SystemExit(f"--track-input-range {spec}: needs {', '.join(off)} (it re-ladders rows the run does not have).")


# CTRL-132: the obs flag each outer-twin group's SOURCE rows need (gyro / acc are base rows).
_TWIN_SOURCE_FLAGS: dict[str, tuple[str, str]] = {
	"att": ("obs_peraxis_p", "--obs-peraxis-p"), "atti": ("obs_peraxis_i", "--obs-peraxis-i"), "vz": ("obs_vz", "--obs-vz"),
}


def _resolve_tail_extra(args) -> None:
	"""CTRL-131/132 refusals at argv time: the extra rows ride the tracking tail (the Metal kernels
	count them into trk_n), the integral reads e_x / e_y, and every twin needs its source row."""
	posi = getattr(args, "obs_pos_err_xy_i", None)
	twins = getattr(args, "obs_outer_twins", None)
	accz = getattr(args, "obs_accz_twin", None)
	mids = getattr(args, "obs_mid_twins", None)
	if posi is None and not twins and not accz and not mids:
		return
	if not (getattr(args, "obs_vel_err_xy", False) or getattr(args, "obs_acc_ref_xy", False)):
		raise SystemExit("--obs-pos-err-xy-i / --obs-outer-twins / --obs-accz-twin / --obs-mid-twins need the tracking "
		                 "rows (--obs-vel-err-xy or --obs-acc-ref-xy).")
	if mids:
		_resolve_mid_twins(args, mids)
	if accz:
		_resolve_accz_twin(args, accz)
	if posi is not None and not (0.0 < float(posi) < 1.0 and getattr(args, "obs_pos_err_xy", False)):
		raise SystemExit(f"--obs-pos-err-xy-i {posi}: needs 0 < LEAK < 1 and --obs-pos-err-xy (it integrates e_x / e_y).")
	if twins:
		_resolve_outer_twins(args, twins)


def _resolve_thrust_err(args, on: bool) -> None:
	"""CTRL-144 B: fz_err is measured against the student's own TRACKING tilt law (--obs-tilt-ref-err,
	whose shape is the --att-err-ref tilt position loop) on its velocity-error rows; it rides the
	tracking tail like every extra row. Refused at argv (the wheel refuses too)."""
	_resolve_thrust_err_cuts(args)
	if not getattr(args, "obs_thrust_err", False):
		return
	need = {"--track fig8": on, "--att-err-ref tilt": getattr(args, "att_err_ref", "level") == "tilt",
	        "--obs-tilt-ref-err": bool(getattr(args, "obs_tilt_ref_err", False)),
	        "--obs-vel-err-xy": bool(getattr(args, "obs_vel_err_xy", False))}
	missing = [k for k, v in need.items() if not v]
	if missing:
		raise SystemExit(f"--obs-thrust-err needs {', '.join(missing)}: fz_err is acc_z minus the tracking tilt law's "
		                 f"specific-thrust command.")


def _resolve_thrust_err_cuts(args) -> None:
	"""CTRL-144 B(c): --obs-thrust-err-cuts rides --obs-thrust-err and obeys thrust_err.parse_fixed_cuts (count =
	bits_per_feature, ascending, -2.9 .. +4.9, nothing inside the noise band)."""
	cuts = getattr(args, "obs_thrust_err_cuts", None)
	if cuts is None:
		return
	if not getattr(args, "obs_thrust_err", False):
		raise SystemExit("--obs-thrust-err-cuts needs --obs-thrust-err: it fixes the fz_err row's ladder.")
	from wnn.control.thrust_err import parse_fixed_cuts
	try:
		parse_fixed_cuts(cuts, int(args.bits_per_feature))
	except ValueError as e:
		raise SystemExit(f"--obs-thrust-err-cuts {cuts}: {e}") from None


def _resolve_accz_twin(args, spec: str) -> None:
	"""CTRL-144: the ladder parses (LO_B < LO_C < g < HI_C < HI_B) and the twin count stays within the Rust
	MAX_TWINS. The first-cut-past-source check needs the fitted acc_z ladder, so it runs per fit
	(evaluator._check_accz_twin_past_source)."""
	from wnn.control.accz_twin import AccZTwin
	from wnn.control.outer_twins import OuterTwins
	try:
		AccZTwin.parse(spec)
	except ValueError as e:
		raise SystemExit(f"--obs-accz-twin: {e}")
	twins = getattr(args, "obs_outer_twins", None)
	n = (len(OuterTwins.parse(twins).sources()) if twins else 0) + 1
	if n > _MAX_TWINS:
		raise SystemExit(f"--obs-accz-twin: {n} twins exceed the wheel's MAX_TWINS = {_MAX_TWINS} (controller/tail_extra.rs).")


# controller/tail_extra.rs MAX_TWINS (the Metal parameter array's length): refused at argv, not mid-run.
# 12 -> 16 at controller ABI 101 (CTRL-157).
_MAX_TWINS = 16

# CTRL-157/158: the obs flag each mid-twin group's source rows need.
_MID_SOURCE_FLAGS: dict[str, tuple[str, str]] = {
	"att": ("obs_peraxis_p", "--obs-peraxis-p"), "pos": ("obs_pos_err_xy", "--obs-pos-err-xy"),
}


def _resolve_mid_twins(args, spec: str) -> None:
	"""CTRL-157/158: the spec parses, every group's source rows exist, and outer + acc_z + mid twins fit the
	wheel's MAX_TWINS."""
	from wnn.control.mid_twins import MidTwins
	from wnn.control.outer_twins import OuterTwins
	try:
		mt = MidTwins.parse(spec)
	except ValueError as e:
		raise SystemExit(f"--obs-mid-twins: {e}")
	off = sorted({flag for g, _, _ in mt.groups if g in _MID_SOURCE_FLAGS
	              for attr, flag in (_MID_SOURCE_FLAGS[g],) if not getattr(args, attr, False)})
	if off:
		raise SystemExit(f"--obs-mid-twins {spec}: needs {', '.join(off)} (a twin copies a row the run does not have).")
	twins = getattr(args, "obs_outer_twins", None)
	n = ((len(OuterTwins.parse(twins).sources()) if twins else 0) + bool(getattr(args, "obs_accz_twin", None))
	     + len(mt.sources()))
	if n > _MAX_TWINS:
		raise SystemExit(f"--obs-mid-twins: {n} twins exceed the wheel's MAX_TWINS = {_MAX_TWINS} (controller/tail_extra.rs).")


def _resolve_outer_twins(args, spec: str) -> None:
	from wnn.control.outer_twins import OuterTwins
	try:
		ot = OuterTwins.parse(spec)
	except ValueError as e:
		raise SystemExit(f"--obs-outer-twins: {e}")
	off = [flag for g, _, _ in ot.groups if g in _TWIN_SOURCE_FLAGS
	       for attr, flag in (_TWIN_SOURCE_FLAGS[g],) if not getattr(args, attr, False)]
	if off:
		raise SystemExit(f"--obs-outer-twins {spec}: needs {', '.join(off)} (a twin copies a row the run does not have).")


def refuse_constant_track_rows(spec, constant_features) -> None:
	"""§2.1 item 8: refuse a calibration on which an ENABLED tracking row has zero spread —
	the run would train blind to the reference (and --drop-constant-features would drop it
	silently). The fix is to calibrate on the training mix (--track with hold_frac < 1)."""
	from wnn.control.feature_layout import TRACK_REFERENCE_FEATURES, feature_names
	names = feature_names(spec)
	bad = [names[f] for f in constant_features if f < len(names) and names[f] in TRACK_REFERENCE_FEATURES]
	if bad:
		raise ValueError(f"tracking rows {bad} calibrated CONSTANT: the calibration never flew the reference "
		                 "(fly the TRAINING mix — --track with hold_frac < 1); refusing the run (CTRL-101 §2.1 item 8)")


def parse_track_test(spec: str) -> list[float]:
	"""'fig8:15,5.5,3.5' -> [15.0, 5.5, 3.5]."""
	kind, _, rest = str(spec).partition(":")
	if kind != "fig8" or not rest:
		raise SystemExit(f"--track-test {spec!r}: give fig8:T1,T2,.. (s)")
	try:
		ts = [float(x) for x in rest.split(",") if x.strip()]
	except ValueError:
		raise SystemExit(f"--track-test {spec!r}: periods must be numbers")
	if not ts or any(not (t > 0.0 and math.isfinite(t)) for t in ts):
		raise SystemExit(f"--track-test {spec!r}: periods must be > 0")
	return ts


def summarize_sink(sink: list) -> dict:
	"""§6.1 aggregation of one controller's per-episode sink (SINK floats per episode):
	success % (floored — one fail never prints 100), and over SUCCESSFUL episodes the mean
	per-episode RMSE 3-D / xy, mean xy distance (MED), mean 3-D distance (med3 = MEDxyz, ABI 94),
	mean / worst max error, and the pooled RMSE xy (the literature table's number).
	CTRL-110: track_fail = the episodes whose sink crash flag is set (the D7 rule: > crash_m from the
	reference at any step, or the sim diverged) — the uniform TEST verdict (controller/track_fail.rs);
	`fails` additionally counts a non-crashed episode that never reached the metric window."""
	eps = [sink[i:i + SINK] for i in range(0, len(sink), SINK)]
	ok = [e for e in eps if e[4] == 0.0 and e[6] > 0]
	n = len(eps)
	succ = 100.0 * len(ok) / max(n, 1)
	if len(ok) < n:
		succ = min(succ, 99.9)
	mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
	pooled = math.sqrt(sum(e[1] for e in ok) / sum(e[6] for e in ok)) if ok else float("nan")
	track_fail = sum(1 for e in eps if e[4] != 0.0)
	return dict(episodes=n, successes=len(ok), success_pct=succ, fails=n - len(ok), track_fail=track_fail,
	            track_fail_pct=100.0 * track_fail / max(n, 1),
	            rmse3=mean([math.sqrt(e[0] / e[6]) for e in ok]), rmse_xy=mean([math.sqrt(e[1] / e[6]) for e in ok]),
	            med_xy=mean([e[2] / e[6] for e in ok]), med3=mean([e[7] / e[6] for e in ok]), max3=mean([e[3] for e in ok]),
	            max3_worst=max((e[3] for e in ok), default=float("nan")), rmse_xy_pooled=pooled)


def tilt_clamp_override(spec, clamp_deg: "float | None"):
	"""CTRL-101 Amendment 2: a TEST-TIME override of the student's tilt-reference clamp (the
	--obs-tilt-ref-err law, spec.obs_tilt_ref_err = (g, ωn, ζ, max_tilt rad)), so a hold genome
	re-scored on the figure (the T0 control) flies the SAME 40° clamp as every other tracking row.
	Returns (spec, provenance): None ⇒ the genome's own clamp, spec unchanged, provenance ''.
	Scoring only — the trained cells are not touched; a spec without the law is returned as is."""
	import dataclasses
	if clamp_deg is None:
		return spec, ""
	if not 0.0 < float(clamp_deg) < 90.0:
		raise ValueError(f"tilt clamp override must be in (0, 90) deg, got {clamp_deg}")
	t = getattr(spec, "obs_tilt_ref_err", None)
	if t is None:
		return spec, f"clamp_override:{float(clamp_deg):g}deg:n/a(no tilt law)"
	g, w, z, m = (float(x) for x in t)
	new = dataclasses.replace(spec, obs_tilt_ref_err=(g, w, z, math.radians(float(clamp_deg))))
	return new, f"clamp_override:{math.degrees(m):g}->{float(clamp_deg):g}deg"
