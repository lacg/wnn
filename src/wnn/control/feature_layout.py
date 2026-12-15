"""feature_layout — the controller's input features: NAME, ORDER and AXIS FAMILY, one table.

WHAT IT IS
----------
The single Python source of truth for "which input feature sits at index f, what
is it called, and which control axis does it inform" (CTRL-45, 08/11/2026). Before
this, Python only duplicated the feature COUNT (ControllerSpec.num_features) and two
analysis scripts each kept their own partial name list.

The ORDER authority stays in Rust (WnnController::compute_features, mirrored by the
Metal twin: hot path). This module mirrors it block by block, each block gated by
the SAME spec flag, and tests/controller_feature_layout.py holds the two equal on
COUNT (every obs-flag combination) and POSITION (sentinel values read back through
get_last_feature_vector).

AXIS FAMILIES
-------------
A family is a bitmask (a feature may serve more than one axis). Output bank b of
the cascade (CTBR [T, p, q, r]; decouple [T, tau_r, tau_p, tau_y]) serves
BANK_FAMILIES[b]. The axis receptive-field projection (receptive_fields.rs) keeps
each output neuron mostly inside its bank's family; cross-axis signals travel
through its count budget (--rf-cross), so this table is one family per feature
and no extra coupling edges.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag
from typing import TYPE_CHECKING

from .accz_twin import ACCZ_SOURCE, ACCZ_TWIN
from .mid_twins import MID_TWIN_GROUPS, MidTwins, mid_name
from .outer_twins import OUTER_TWIN_GROUPS, OuterTwins, twin_name

if TYPE_CHECKING:
	from .evaluator import ControllerSpec


class AxisFamily(IntFlag):
	"""Control axis a feature informs (bitmask; mirrors the u8 masks Rust reads)."""
	NONE = 0
	ROLL = 1
	PITCH = 2
	YAW = 4
	THRUST = 8


ALL_AXES = AxisFamily.ROLL | AxisFamily.PITCH | AxisFamily.YAW | AxisFamily.THRUST

# Output bank -> family. CTBR banks are [collective, p, q, r]; the decouple banks
# [T, tau_roll, tau_pitch, tau_yaw] are the same axes in the same order.
BANK_FAMILIES: tuple[AxisFamily, ...] = (
	AxisFamily.THRUST, AxisFamily.ROLL, AxisFamily.PITCH, AxisFamily.YAW)


@dataclass(frozen=True)
class FeatureDesc:
	"""One input feature (tightly-coupled helper of the layout). `zero_ref`: the
	feature's natural reference is 0 (an error, a rate, a deviation), so the CTRL-48
	centred ladder (--calib-ladder centred) applies to it."""
	name: str
	family: AxisFamily
	zero_ref: bool = False


_R, _P, _Y, _T = AxisFamily.ROLL, AxisFamily.PITCH, AxisFamily.YAW, AxisFamily.THRUST

# THE family map (Luiz 08/11: the family comes from the OUTPUT BANK; this table says
# which bank each feature is "own-axis" for).
#
# CAVEAT, world-frame position block (e_x, v_x -> PITCH; e_y, v_y -> ROLL):
# position error and velocity are WORLD-frame, and world-x maps onto the body
# pitch axis only while yaw stays small. That holds in the CTRL-45 recipe because
# its initial yaw is bounded by --tilt 5 (phased_ga: max_initial_yaw =
# radians(tilt); cos 5 deg = 0.996) and the yaw loop holds heading. Under a
# large-yaw regime (initial yaw tens of degrees, or a yaw-tracking task) world x/y
# mix into BOTH roll and pitch and these four should become ROLL|PITCH.
# The same caveat covers acc_x -> PITCH / acc_y -> ROLL only through the rotor-drag
# term (specific force, ABI 32); their tilt component is body-frame and exact.
FAMILY: dict[str, AxisFamily] = {
	"gyro_x": _R, "gyro_y": _P, "gyro_z": _Y,           # body rates p, q, r
	"acc_x": _P, "acc_y": _R, "acc_z": _T,              # specific force (+ rotor drag)
	"tgt_r": _R, "tgt_p": _P, "tgt_y": _Y,              # per-axis reference
	"tilt": _R | _P, "tilt_i": _R | _P,                 # coupled roll/pitch magnitude
	"roll_err": _R, "pitch_err": _P, "yaw_err_pa": _Y,
	"roll_i": _R, "pitch_i": _P, "yaw_i_pa": _Y,
	"pwm": ALL_AXES,                                    # motor space mixes every axis
	"yaw_err": _Y, "yaw_err_i": _Y,
	"yaw_lead": _Y,                                     # CTRL-80: yaw_err - tau * gyro_z
	"dhat_r": _R, "dhat_p": _P, "dhat_y": _Y,           # L1 student d-hat
	"coll_cmd": _T, "alt_err": _T, "vz": _T,            # vertical channel
	"e_x": _P, "e_y": _R, "v_x": _P, "v_y": _R,         # world frame — see CAVEAT
	"rate_i_x": _R, "rate_i_y": _P, "rate_i_z": _Y,     # CTRL-38 a1 inner-loop I
	"cdhat_x": _R, "cdhat_y": _P, "cdhat_z": _Y,        # CTRL-38 a2 cascade d-hat
	"cresid_x": _R, "cresid_y": _P, "cresid_z": _Y,     # CTRL-48 a3 unabsorbed d-hat
	"rerr_x": _R, "rerr_y": _P, "rerr_z": _Y,           # CTRL-69 a4 rate-loop tracking error (LPF)
	"csp_t": _T, "csp_p": _R, "csp_q": _P, "csp_r": _Y, # CTRL-155 A2 a5 previous CTBR setpoint per bank
	# CTRL-46: the predicted Mahony bias of the student's roll / pitch reading — BODY
	# frame (rotated by the estimate's own quaternion), so no world-frame caveat.
	"abp_r": _R, "abp_p": _P,
	# CTRL-101 (ABI 78): the tracking rows — WORLD frame like e_x / v_x (same CAVEAT). The
	# feed-forward a_ref also informs THRUST: the collective needs |a| for the 1/cos θ thrust.
	"ev_x": _P, "ev_y": _R,                             # v_ref − v
	"ar_x": _P | _T, "ar_y": _R | _T,                   # a_ref(t + 0.15 s)
	# CTRL-131 (ABI 86): the leaky position-error integral — world frame like e_x (same CAVEAT).
	"e_x_i": _P, "e_y_i": _R,
	# CTRL-144 arm B (ABI 88): acc_z minus the tracking law's specific-thrust command — a
	# frame-invariant thrust-magnitude error, the T bank's own row.
	"fz_err": _T,
}
# CTRL-132 (ABI 86): an outer twin informs its source's axis (outer_twins.py); CTRL-144 adds the
# g-centred acc_z twin (accz_twin.py), family T like its source.
TWIN_SOURCES: tuple[str, ...] = tuple(f for g in OUTER_TWIN_GROUPS.values() for f in g) + (ACCZ_SOURCE,)
FAMILY.update({twin_name(f): FAMILY[f] for f in TWIN_SOURCES})
# CTRL-157/158 (--obs-mid-twins): a mid twin informs its source's axis, like an outer twin.
MID_TWIN_SOURCES: tuple[str, ...] = tuple(f for g in MID_TWIN_GROUPS.values() for f in g)
FAMILY.update({mid_name(f): FAMILY[f] for f in MID_TWIN_SOURCES})


# Features whose natural reference is 0 (errors, body rates, deviations, observers,
# integrators). NOT acc_z (≈ g), coll_cmd (≈ hover pwm) or tilt (≥ 0): their
# operating point is elsewhere, so they keep the quantile ladder.
_ZERO_REFERENCED_CORE: frozenset[str] = frozenset({
	"gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "tgt_r", "tgt_p", "tgt_y",
	"roll_err", "pitch_err", "yaw_err_pa", "roll_i", "pitch_i", "yaw_i_pa",
	"pwm", "yaw_err", "yaw_err_i", "yaw_lead", "dhat_r", "dhat_p", "dhat_y", "alt_err", "vz",
	"e_x", "e_y", "v_x", "v_y", "rate_i_x", "rate_i_y", "rate_i_z",
	"cdhat_x", "cdhat_y", "cdhat_z", "cresid_x", "cresid_y", "cresid_z",
	"rerr_x", "rerr_y", "rerr_z",
	"csp_t", "csp_p", "csp_q", "csp_r",                 # CTRL-155 A2: CTBR deviations around 0
	"abp_r", "abp_p",
	"ev_x", "ev_y", "ar_x", "ar_y",
	"e_x_i", "e_y_i",
	"fz_err",                                           # CTRL-144 B: 0 = the law's thrust delivered
})
# A twin is zero-referenced exactly when its SOURCE is (CTRL-144): every CTRL-132 group source is, so their
# twins stay in the set; acc_z_o is g-centred like acc_z, so it is NOT (the pre-CTRL-144 rule added every
# twin name unconditionally, which would have mislabelled it).
ZERO_REFERENCED: frozenset[str] = _ZERO_REFERENCED_CORE | frozenset(
	twin_name(f) for f in TWIN_SOURCES if f in _ZERO_REFERENCED_CORE) | frozenset(
	mid_name(f) for f in MID_TWIN_SOURCES if f in _ZERO_REFERENCED_CORE)

# CTRL-101 (ABI 78): the tracking-reference rows. On a hold-only flight they are CONSTANT
# (ev = −v is not, but ar ≡ 0), so a calibration that never flew the reference would let
# --drop-constant-features drop them silently — threshold_calibration refuses that run.
TRACK_REFERENCE_FEATURES: frozenset[str] = frozenset({"ev_x", "ev_y", "ar_x", "ar_y"})

# ABI 62 (CTRL-69): an axis subset of a per-axis cascade block, as a bitmask (bit 0 roll,
# 1 pitch, 2 yaw) — CtbrSpec.obs_rate_i_axes / obs_rate_err_axes (rate_err_lpf.rs).
AXIS_BITS: dict[str, int] = {"roll": 1, "pitch": 2, "yaw": 4}
AXES_ALL = 7


def axes_mask(spec: str) -> int:
	"""'roll,pitch' -> 3. Refuses an empty subset and unknown names."""
	names = [n.strip().lower() for n in spec.split(",") if n.strip()]
	bad = [n for n in names if n not in AXIS_BITS]
	if bad or not names:
		raise ValueError(f"axis subset {spec!r}: give a comma list of {sorted(AXIS_BITS)} (got {bad or 'nothing'})")
	mask = 0
	for n in names:
		mask |= AXIS_BITS[n]
	return mask


def axes_in(mask: int) -> list[int]:
	"""The axis indices (0 roll, 1 pitch, 2 yaw) of a subset bitmask, in axis order."""
	return [a for a in range(3) if (int(mask) >> a) & 1]

# ARM 2 (Luiz 12/11/2026, --yaw-centred-ladder): the yaw-ERROR inputs — the
# yaw-anchor pair and the per-axis yaw error/integral. Only these take the
# yaw-centred ladder (0 a bin edge); every other feature keeps its ladder.
YAW_ERROR_FEATURES: frozenset[str] = frozenset({"yaw_err", "yaw_err_i", "yaw_err_pa", "yaw_i_pa"})

# Block 10 (Luiz 14/11/2026, docs/ctrl48_block10_levers_spec.md): the DENSE ladder's
# families. The yaw INTEGRAL inputs take the yaw cuts scaled by the integral's
# steady-state gain; the tilt-error pair is the L1 input (--obs-tilt-ref-err).
YAW_INTEGRAL_FEATURES: frozenset[str] = frozenset({"yaw_err_i", "yaw_i_pa"})
TILT_ERROR_FEATURES: frozenset[str] = frozenset({"roll_err", "pitch_err"})
# L2y (--obs-yaw-trim-err): the PROPORTIONAL yaw-error inputs, which take the L2y dense
# ladder (their integrals keep their own fit: they integrate the trim-shifted error).
YAW_PROPORTIONAL_FEATURES: frozenset[str] = frozenset({"yaw_err", "yaw_err_pa"})
# CTRL-71 (Luiz 23/11/2026, docs/ctrl71_72_levers_prereg.md, --gyro-z-ladder dense): the
# yaw-RATE input. Only gyro_z takes the fixed rate ladder; gyro_x / gyro_y keep theirs
# (they saturate only in the first 0.6 s, CTRL-70 §5).
YAW_RATE_FEATURES: frozenset[str] = frozenset({"gyro_z"})
# CTRL-75 (L2, --gyro-xy-ladder dense, docs/ctrl73_gap_analysis_gt.md §6): the roll/pitch
# RATE inputs, which still saturate in the transient (91/75/49 % of 0-0.6 s ticks beyond the
# outer quantile cut on the G+T VAL traces). Only these take the fixed roll/pitch rate ladder.
ROLL_PITCH_RATE_FEATURES: frozenset[str] = frozenset({"gyro_x", "gyro_y"})
# CTRL-79 (--yaw-integral-ladder dense): the anchored yaw INTEGRAL input. Only yaw_err_i takes
# the fixed integral ladder (the per-axis yaw_i_pa keeps its own fit).
YAW_INTEGRAL_DENSE_FEATURES: frozenset[str] = frozenset({"yaw_err_i"})
# CTRL-80 (ABI 64, --obs-yaw-lead): the yaw LEAD input yaw_err - tau * gyro_z. It takes its
# OWN fixed centred ladder (evaluator.DENSE_YAW_LEAD_CUTS_DEG) and is deliberately NOT in
# YAW_ERROR_FEATURES / YAW_PROPORTIONAL_FEATURES: no other feature's ladder rule applies to
# it and it changes no other feature's ladder.
YAW_LEAD_FEATURES: frozenset[str] = frozenset({"yaw_lead"})


def _block_name(name: str) -> str:
	"""Per-motor names ("pwm_3") belong to their block ("pwm")."""
	return name if name in FAMILY else name.rsplit("_", 1)[0]


def _family_of(name: str) -> AxisFamily:
	"""Per-motor names ("pwm_3") share their block's family ("pwm")."""
	return FAMILY[_block_name(name)]


def _descs(names: list[str]) -> tuple[FeatureDesc, ...]:
	return tuple(FeatureDesc(n, _family_of(n), _block_name(n) in ZERO_REFERENCED) for n in names)


def _base_block(spec: "ControllerSpec") -> list[str]:
	return ["gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z", "tgt_r", "tgt_p", "tgt_y"]


def _attitude_block(spec: "ControllerSpec") -> list[str]:
	"""tilt, tilt_i, per-axis errors, per-axis integrals (compute_features order)."""
	pa = 3 if spec.obs_peraxis_yaw else 2
	return (["tilt"] * spec.obs_tilt_p + ["tilt_i"] * spec.obs_tilt_i
	        + ["roll_err", "pitch_err", "yaw_err_pa"][:pa] * spec.obs_peraxis_p
	        + ["roll_i", "pitch_i", "yaw_i_pa"][:pa] * spec.obs_peraxis_i)


def _actuator_block(spec: "ControllerSpec") -> list[str]:
	"""obs_pwm, the yaw-anchor pair, the CTRL-80 yaw lead (directly after the pair:
	controller.rs compute_features) and the L1 d-hat."""
	return ([f"pwm_{m}" for m in range(spec.num_motors)] * spec.obs_pwm
	        + ["yaw_err"] * spec.obs_yaw_err + ["yaw_err_i"] * spec.obs_yaw_err_i
	        + ["yaw_lead"] * (getattr(spec, "obs_yaw_lead", None) is not None)
	        + ["dhat_r", "dhat_p", "dhat_y"] * (spec.dhat_b is not None))


def _translation_block(spec: "ControllerSpec") -> list[str]:
	"""Scope C vertical (stage 1) then horizontal (stage 2) channels."""
	return (["coll_cmd"] * spec.obs_collective_cmd + ["alt_err"] * spec.obs_alt_err
	        + ["vz"] * spec.obs_vz + ["e_x", "e_y"] * spec.obs_pos_err_xy
	        + ["v_x", "v_y"] * spec.obs_vel_xy)


def _cascade_block(spec: "ControllerSpec") -> list[str]:
	"""CTRL-38/48/69 cascade blocks, appended LAST (cascade_obs.rs::emit): the CTRL-155 A2
	previous setpoint per bank (first), rate-I and the rate error on their axis subsets (ABI 62),
	d-hat, then the unabsorbed residual."""
	c = spec.ctbr or {}
	sp = ["csp_t", "csp_p", "csp_q", "csp_r"] * bool(c.get("obs_sp_prev", False))
	ri = [f"rate_i_{'xyz'[a]}" for a in axes_in(c.get("obs_rate_i_axes", AXES_ALL))]
	re = [f"rerr_{'xyz'[a]}" for a in axes_in(c.get("obs_rate_err_axes", AXES_ALL))]
	return (sp + ri * bool(c.get("obs_rate_i", False))
	        + re * (c.get("obs_rate_err_tau") is not None)
	        + ["cdhat_x", "cdhat_y", "cdhat_z"] * (c.get("obs_dhat_plant") is not None)
	        + ["cresid_x", "cresid_y", "cresid_z"] * (c.get("obs_dhat_residual_plant") is not None))


def cascade_columns(spec: "ControllerSpec") -> range:
	"""ABI 62: the feature indices of the cascade block (contiguous; the CTRL-46 bias
	predictor, when on, sits AFTER it, so the block is not the layout's tail then)."""
	n = len(_cascade_block(spec))
	start = sum(len(block(spec)) for block in _BLOCKS[:_BLOCKS.index(_cascade_block)])
	return range(start, start + n)


def _att_bias_block(spec: "ControllerSpec") -> list[str]:
	"""CTRL-46 Mahony-bias predictor, appended LAST (after the cascade blocks;
	controller.rs append_att_bias_features)."""
	return ["abp_r", "abp_p"] * bool(getattr(spec, "obs_att_bias_pred", False))


def _track_block(spec: "ControllerSpec") -> list[str]:
	"""CTRL-101 (ABI 78) tracking rows, the VERY tail (after the bias predictor;
	controller.rs compute_features / track_obs.rs TrackObs::append): ev then ar."""
	return (["ev_x", "ev_y"] * bool(getattr(spec, "obs_vel_err_xy", False))
	        + ["ar_x", "ar_y"] * bool(getattr(spec, "obs_acc_ref_xy", False)))


def _tail_extra_block(spec: "ControllerSpec") -> list[str]:
	"""CTRL-131/132 (ABI 86) extra rows AFTER the tracking rows (controller/tail_extra.rs): the
	leaky position-error integral, then the outer twins in the spec's order, then (CTRL-144) the
	g-centred acc_z twin — the LAST twin, so every CTRL-132 layout is unchanged — then (CTRL-144
	arm B, ABI 88) fz_err, the block's last row. CTRL-157/158: the mid twins (X_m) after every outer twin, so
	every earlier layout is unchanged."""
	return (["e_x_i", "e_y_i"] * (getattr(spec, "obs_pos_err_xy_i", None) is not None)
	        + [twin_name(f) for f in outer_twin_sources(spec)]
	        + [mid_name(f) for f in mid_twin_sources(spec)]
	        + ["fz_err"] * thrust_err_kw(spec))


def mid_twin_sources(spec) -> list[str]:
	"""CTRL-157/158: the --obs-mid-twins SOURCE rows, in emit order; [] = off."""
	mids = getattr(spec, "obs_mid_twins", None)
	return list(MidTwins.parse(mids).sources()) if mids else []


def thrust_err_kw(spec) -> bool:
	"""CTRL-144 arm B (ABI 88): WnnController(obs_thrust_err=) — the fz_err row is on."""
	return bool(getattr(spec, "obs_thrust_err", False))


def outer_twin_sources(spec) -> list[str]:
	"""The OUTER twins' source rows, in emit order: the --obs-outer-twins groups, then acc_z when
	--obs-accz-twin is on (CTRL-144). [] = none."""
	twins = getattr(spec, "obs_outer_twins", None)
	return ((list(OuterTwins.parse(twins).sources()) if twins else [])
	        + [ACCZ_SOURCE] * bool(getattr(spec, "obs_accz_twin", None)))


def twin_sources(spec) -> list[str]:
	"""Every twin's SOURCE row (the Rust tail block's copy list), in emit order: the outer twins, then
	(CTRL-157/158) the mid twins. [] = no twin."""
	return outer_twin_sources(spec) + mid_twin_sources(spec)


_CORE_BLOCKS = (_base_block, _attitude_block, _actuator_block, _translation_block, _cascade_block,
                _att_bias_block, _track_block)
_BLOCKS = _CORE_BLOCKS + (_tail_extra_block,)


def pos_err_xy_i_kw(spec) -> "float | None":
	"""CTRL-131: WnnController(obs_pos_err_xy_i=) — the integral's leak, None = off."""
	v = getattr(spec, "obs_pos_err_xy_i", None)
	return None if v is None else float(v)


def outer_twins_kw(spec) -> list[int]:
	"""CTRL-132: WnnController(obs_outer_twins=) — each twin's SOURCE index in the layout before
	the extra block (Rust copies feats[source]); [] = off. Refuses a source the layout lacks.
	CTRL-144: the acc_z twin rides the same generic copy, appended last (no ABI change)."""
	sources = twin_sources(spec)
	if not sources:
		return []
	core = [n for block in _CORE_BLOCKS for n in block(spec)]
	missing = [f for f in sources if f not in core]
	if missing:
		raise ValueError(f"outer twins: the layout has no {missing} rows (their obs flags are off)")
	return [core.index(f) for f in sources]


def feature_layout(spec: "ControllerSpec") -> tuple[FeatureDesc, ...]:
	"""compute_features' canonical order for this spec's obs flags."""
	return _descs([n for block in _BLOCKS for n in block(spec)])


def feature_names(spec: "ControllerSpec") -> list[str]:
	return [d.name for d in feature_layout(spec)]


__all__ = ["AxisFamily", "ALL_AXES", "BANK_FAMILIES", "FeatureDesc", "FAMILY", "ZERO_REFERENCED", "TRACK_REFERENCE_FEATURES",
           "YAW_ERROR_FEATURES", "YAW_RATE_FEATURES", "YAW_LEAD_FEATURES", "ROLL_PITCH_RATE_FEATURES", "AXIS_BITS", "AXES_ALL", "axes_mask", "axes_in", "cascade_columns",
           "feature_layout", "feature_names", "mid_twin_sources", "pos_err_xy_i_kw", "outer_twins_kw", "thrust_err_kw", "twin_sources", "TWIN_SOURCES",
           "ACCZ_TWIN"]
