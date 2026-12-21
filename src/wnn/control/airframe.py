"""Airframe + matched PID gains as SOURCED, reusable parameter sets.

WHY THIS EXISTS. The airframe used to be hardcoded in at least three places —
`AttitudeSim::new`'s defaults (controller.rs), `Teacher::from_id` (dagger_train.rs)
and `AttitudePIDConfig`'s hand-tuned gains (pid.py) — with no single definition and
no citation. Three copies of a number is three chances for them to disagree silently,
and a teacher tuned for a plant the sim is not flying is a bug that produces plausible
results rather than a crash. One struct, passed as a parameter, makes that
unrepresentable.

EVERY FIELD CITES ITS SOURCE. `source` is a required field, not a comment: an airframe
that cannot say where it came from does not construct. Values are SI throughout —
kg, m, N, rad, s (Luiz, 05/08/2026). Full provenance and the rejected alternatives are
in docs/disturbance_param_sources.md.

`PidGains` is deliberately in this file rather than its own: it is meaningless apart
from the airframe it was tuned against, and it carries `airframe` so a mismatch is
caught at construction instead of producing a quietly mistuned controller.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Optional


# ---------------------------------------------------------------------------
# GEOMETRY: published motor position -> the moment arm our mixer needs.
#
# Sources publish a motor RADIUS (distance from CoM to a rotor). Our sim mixes
# '+'-config — `AttitudeSim::body_torque` builds roll from motors 1/3 only and pitch
# from 0/2 only — while every real Crazyflie is X-config, where all four rotors
# contribute to both axes at an offset a = radius/sqrt(2).
#
# Equating the two (derivation and the numeric check are in
# docs/disturbance_param_sources.md "MOTOR GEOMETRY"):
#     X-config:   tau_x = 4*a*r_f          (4 rotors, per-rotor force offset r_f)
#     our mixer:  tau_x = L*(t3 - t1) = 2*L*r_f
#     =>  L = 2a = radius*sqrt(2)
#
# Feeding the raw radius into `arm_length` therefore under-models roll/pitch authority
# by exactly 1/sqrt(2) = 0.7071. It did, for all three sourced airframes, until
# 05/08/2026. Inertia scaling below still uses the RADIUS (radius-to-radius ratio) —
# the two quantities are kept separate on purpose.
# ---------------------------------------------------------------------------
def axis_arm_from_radius(motor_radius: float) -> float:
	"""Published X-config motor radius -> the per-axis moment arm our mixer needs."""
	return motor_radius * sqrt(2.0)


@dataclass(frozen=True)
class PidAxis:
	"""One axis of a PID loop. `i_limit` is the anti-windup clamp."""

	kp: float
	ki: float
	kd: float
	i_limit: float = 0.0


@dataclass(frozen=True)
class PidGains:
	"""Attitude + rate PID gains, BOUND to the airframe they were tuned against.

	`airframe` must match the `Airframe.name` it is used with — `Airframe.gains()`
	enforces it. Cascaded designs fill both loops; single-loop designs leave `rate`
	as None.

	UNITS ARE NOT SI AND ARE NOT INTERCHANGEABLE. Firmware gains map degrees and
	deg/s to actuator counts; DSL's `*_COEFF_TOR` feed a PWM path scaled by
	MAX_PWM=65535. Our sim's PID emits normalized PWM in [0, 1]. A documented,
	TESTED unit mapping is required before either set drives our plant — inventing
	that mapping would reintroduce exactly the problem this module removes. See
	`unit_note`.
	"""

	airframe: str
	attitude: tuple  # (roll, pitch, yaw) PidAxis — angle -> rate setpoint
	source: str
	rate: Optional[tuple] = None  # (roll, pitch, yaw) PidAxis — rate -> actuator
	unit_note: str = ""


@dataclass(frozen=True)
class Airframe:
	"""A physical vehicle's parameters, in SI, with its provenance attached.

	Field names mirror the Rust `AttitudeSim::new` signature so threading one into
	the sim is a direct splat rather than a translation step (translation layers are
	where unit bugs live).
	"""

	name: str
	mass: float           # kg
	arm_length: float     # m — per-axis torque moment arm (X-config: d*sqrt(2))
	k_thrust: float       # N per pwm^2, per motor (pwm=1 -> k_thrust newtons)
	k_drag: float         # thrust->yaw-torque ratio, m
	inertia: tuple        # (Ixx, Iyy, Izz) kg*m^2
	gravity: float        # m/s^2
	source: str           # REQUIRED — citation for the numbers above
	inertia_source: str   # separate: inertia is often published apart from the rest
	notes: str = ""

	@property
	def thrust_to_weight(self) -> float:
		"""Total available thrust / weight. Below ~1 the vehicle cannot hover."""
		return 4.0 * self.k_thrust / (self.mass * self.gravity)

	@property
	def hover_pwm(self) -> float:
		"""Per-motor PWM that holds hover: thrust ∝ pwm^2, so sqrt(1/t2w)."""
		return (1.0 / self.thrust_to_weight) ** 0.5

	@property
	def max_torque(self) -> float:
		"""One motor at full PWM, N*m — the control-authority scale."""
		return self.arm_length * self.k_thrust

	@property
	def angular_authority(self) -> float:
		"""max_torque / Ixx, rad/s^2. The honest agility comparator: torque alone
		is meaningless without the inertia it has to accelerate."""
		return self.max_torque / self.inertia[0]

	def gains(self, registry_key: Optional[str] = None) -> PidGains:
		"""The PID gains bound to THIS airframe. Refuses a mismatch loudly."""
		key = registry_key or self.name
		g = _GAINS.get(key)
		if g is None:
			raise KeyError(
				f"no PID gains registered for {key!r}; known: {sorted(_GAINS)}")
		if g.airframe != self.name:
			raise ValueError(
				f"gains {key!r} were tuned for airframe {g.airframe!r}, not "
				f"{self.name!r} — using them would mistune the controller silently")
		return g

	@classmethod
	def preset(cls, name: str) -> "Airframe":
		af = _AIRFRAMES.get(name)
		if af is None:
			raise KeyError(
				f"unknown airframe {name!r}; known: {sorted(_AIRFRAMES)}")
		return af

	@classmethod
	def names(cls) -> list:
		return sorted(_AIRFRAMES)


# ---------------------------------------------------------------------------
# LINEAGE A — Crazyflie 2.x as modelled by gym-pybullet-drones.
# Plant and gains come from ONE lineage on purpose: the DSL gains were tuned
# against this exact URDF, so pairing them is sourced rather than assumed.
# ---------------------------------------------------------------------------
_CF2X_URDF = Airframe(
	name="cf2x_urdf",
	mass=0.027,
	# URDF props at (+-0.028, +-0.028, 0): axis offset a = 0.028, so L = 2a = 0.056.
	# Was 0.0397 (the radius hypot(0.028,0.028)) until 05/08/2026 — 0.7071x too small.
	arm_length=axis_arm_from_radius(0.0397),
	# t2w 2.25 * m * g / 4 motors. The URDF gives thrust2weight, not a per-motor
	# newton figure, so this IS a derivation — trivial, but stated.
	k_thrust=2.25 * 0.027 * 9.81 / 4.0,   # 0.148989 N/pwm^2
	k_drag=7.94e-12 / 3.16e-10,           # km/kf = 2.5127e-2 m
	inertia=(1.4e-5, 1.4e-5, 2.17e-5),
	gravity=9.81,
	source="gym_pybullet_drones/assets/cf2x.urdf (Panerati et al. 2021, "
	       "arXiv:2103.02142) — the model Molchanov/QuadSwarm-adjacent work flies",
	inertia_source="same URDF (ixx/iyy/izz on base_link)",
	notes="Props at (+-0.028, +-0.028, 0) — rotor plane AT CoM height, so rotor "
	      "drag has zero moment arm and this model yields no wind-induced attitude "
	      "torque by construction. See the weather-axis note in "
	      "docs/disturbance_param_sources.md.",
)

# ---------------------------------------------------------------------------
# LINEAGE B — Crazyflie 2.1 BRUSHLESS, from Bitcraze's own flight firmware.
# Luiz's focus: heavier, proportionally more thrust, LOWER thrust-to-weight and
# lower agility than the 2.x — the more conservative, more realistic vehicle.
# ---------------------------------------------------------------------------
# INERTIA IS THE ONE UNSOURCED NUMBER HERE, and it is flagged rather than hidden.
# The firmware does not publish inertia (PID needs no plant model, so Bitcraze
# never states it), Bitcraze's crazyflie-simulation repo ships only a 2.x Gazebo
# model with no brushless variant, and no system-ID paper for the brushless was
# found. It is SCALED from Bitcraze's MEASURED 2.x inertia by the geometry ratio
#     I_bl = I_2x * (m_bl/m_2x) * (L_bl/L_2x)^2
# anchoring on a measured value rather than a modelled one. A point-mass
# derivation was rejected: it needs a per-motor mass that is equally unpublished,
# so it would trade one assumption for two.
_CF2X_MEASURED_I = (16.571710e-06, 16.655602e-06, 29.261652e-06)  # Bitcraze Gazebo
_CF2X_MEASURED_M = 0.025 + 4 * 0.0008   # body + 4 rotors = 0.0282 kg
_CF2X_MEASURED_L = 0.031 * (2 ** 0.5)   # props at +-0.031 -> 0.04384 m
# _BL_L is the published motor RADIUS (firmware ARM_LENGTH) — used for the
# radius-to-radius inertia ratio below. The MIXER arm is axis_arm_from_radius(_BL_L).
_BL_M, _BL_L = 0.0393, 0.050
_BL_SCALE = (_BL_M / _CF2X_MEASURED_M) * (_BL_L / _CF2X_MEASURED_L) ** 2

_CF21_BRUSHLESS = Airframe(
	name="cf21_brushless",
	mass=_BL_M,
	# Firmware ARM_LENGTH 0.050 is the X-config motor RADIUS; the mixer needs 2a.
	# Was the raw 0.050 until 05/08/2026 — 0.7071x the real roll/pitch authority.
	arm_length=axis_arm_from_radius(_BL_L),
	k_thrust=0.2,                      # THRUST_MAX, N per motor
	k_drag=0.00569278844371417,        # THRUST2TORQUE, m
	inertia=tuple(i * _BL_SCALE for i in _CF2X_MEASURED_I),
	gravity=9.81,
	source="bitcraze/crazyflie-firmware src/platform/interface/"
	       "platform_defaults_cf21bl.h @master (CF_MASS, ARM_LENGTH, THRUST_MAX, "
	       "THRUST2TORQUE)",
	inertia_source="DERIVED, NOT SOURCED — Bitcraze's measured 2.x Gazebo inertia "
	               "(crazyflie-simulation simulator_files/gazebo/crazyflie/model.sdf) "
	               f"scaled by (m_bl/m_2x)*(L_bl/L_2x)^2 = {_BL_SCALE:.4f}. No "
	               "brushless inertia is published anywhere found. TREAT AS AN "
	               "ASSUMPTION: state it in any paper and sensitivity-check it.",
	notes="Bitcraze's 2.x Gazebo model puts rotors at z=+0.021 m, ABOVE the body "
	      "CoM — unlike the gym-pybullet-drones URDF's z=0. If a wind->attitude "
	      "coupling is ever revisited, that offset is the moment arm the URDF "
	      "lineage lacks.",
)

# The 2.x variant of the FIRMWARE lineage, kept as the real-hardware cross-check
# against LINEAGE A. Note it disagrees with the URDF on mass and arm length —
# they are different builds, which is precisely why blending lineages is refused.
_CF2X_FIRMWARE = Airframe(
	name="cf2x_firmware",
	mass=0.029,
	# ARM_LENGTH 0.046 is the motor radius; mixer arm = 2a. Was raw 0.046 until 05/08.
	arm_length=axis_arm_from_radius(0.046),
	k_thrust=0.18,                     # THRUST_MAX (brushed, upper #ifdef branch)
	k_drag=0.0051648627905205285,      # THRUST2TORQUE
	inertia=_CF2X_MEASURED_I,
	gravity=9.81,
	source="bitcraze/crazyflie-firmware platform_defaults_cf2.h @master",
	inertia_source="bitcraze/crazyflie-simulation gazebo model.sdf (MEASURED — "
	               "body 0.025 kg, Ixx 16.5717e-6, Iyy 16.6556e-6, Izz 29.2617e-6, "
	               "with a non-zero Ixy 0.8308e-6 our diagonal model drops)",
	notes="Cross-check only. Disagrees with cf2x_urdf on mass (0.029 vs 0.027) and "
	      "arm (0.046 vs 0.0397) — different builds behind #ifdefs.",
)

# ---------------------------------------------------------------------------
# LINEAGE C — CTRL-86: the Holybro X500 as the PX4 SITL flies it (Luiz, 27/11/2026:
# PX4 SITL numbers now, measured X500 V2 numbers in 2028). Every number is read from
# PX4-Autopilot tag v1.16.0 (commit 6ea3539157ca358c70a515878b77077af7d4611d) and its
# gz-models submodule PX4-gazebo-models e05f4312d3f28aa621157610584a4870406cb6d3:
# models/x500_base/model.sdf + models/x500/model.sdf (plant) and
# ROMFS/px4fmu_common/init.d-posix/airframes/4001_gz_x500 (ESC range). Derivations are
# docs/ctrl86_x500_airframe_plan.md §1a. The motor lag (gz timeConstantUp/Down) and the
# armed-idle floor (SIM_GZ_EC_MIN) live with the other airframe-bound actuator numbers
# (phased_ga.AIRFRAME_MOTOR_LAG_S / AIRFRAME_PWM_MIN).
#
# NOT FLYABLE YET: no inner loop is registered for it until the PX4 cascade port lands
# (CTRL-86 S3/S4), so every flight path refuses it (`require_inner_loop`) instead of
# falling back silently to the legacy single loop (the cf2x_urdf lesson).
# ---------------------------------------------------------------------------
_X500_PIN = "PX4-Autopilot v1.16.0 (6ea35391) + PX4-gazebo-models e05f4312"
_X500_BODY_M = 2.0                 # x500_base base_link <mass>
_X500_ROTOR_M = 0.016077           # rotor_i <mass>, x4
_X500_ROTOR_XY = 0.174             # rotor_i <pose> (+-0.174, +-0.174, +0.06)
_X500_KF = 8.54858e-06             # x500 <motorConstant>, N/(rad/s)^2
_X500_OMEGA_MAX = 1000.0           # x500 <maxRotVelocity>, rad/s

_X500_SITL = Airframe(
	name="x500_sitl",
	mass=_X500_BODY_M + 4 * _X500_ROTOR_M,                   # 2.064308 kg
	# Motor radius hypot(0.174, 0.174) = 0.24607 m; the '+'-equivalent mixer arm r*sqrt(2)
	# = 0.348 m, the same equivalence cf21 uses (CTRL-86 amendment 1 moves x500 to a true X
	# plant in a later step; this entry is the plant data, not the mixer).
	arm_length=axis_arm_from_radius(sqrt(2.0) * _X500_ROTOR_XY),
	k_thrust=_X500_KF * _X500_OMEGA_MAX ** 2,                 # 8.54858 N at pwm = omega/omega_max = 1
	k_drag=0.016,                                            # x500 <momentConstant>, m
	# Aggregate about the combined CoM (z_c 1.87 mm above the base origin): base inertia
	# 0.021667/0.021667/0.040 plus the four rotors by the parallel-axis theorem plus their
	# self-inertia — the plan's §1a derivation.
	inertia=(0.023839, 0.023942, 0.044000),
	gravity=9.81,
	source=f"{_X500_PIN}: models/x500_base/model.sdf (base_link + rotor_i mass, pose) and "
	       "models/x500/model.sdf (motorConstant 8.54858e-06, maxRotVelocity 1000, "
	       "momentConstant 0.016). k_thrust = kf*omega_max^2; mass = body + 4 rotors.",
	inertia_source=f"DERIVED from {_X500_PIN} models/x500_base/model.sdf: base_link "
	               "<inertia> 0.021667/0.021667/0.040 (products 0) + 4 rotors by the "
	               "parallel-axis theorem about the combined CoM + rotor self-inertia "
	               "(docs/ctrl86_x500_airframe_plan.md §1a). Gravity 9.81 vs gz 9.8 (0.1 %).",
	notes="Rotors at (+-0.174, +-0.174, +0.06) m: ABOVE the base origin, so rotor drag has "
	      "a moment arm (unlike cf2x_urdf). PX4's CA_ROTOR geometry (0.13/0.22) is "
	      "deliberately mismatched to the SDF; the SDF is the plant. "
	      "rollingMomentCoefficient 1e-6 is ignored (no rolling-moment term in the sim).",
)

# ---------------------------------------------------------------------------
# CTRL-172 (report-only cell H2): Crazyflow's independently IDENTIFIED CF2.1 Brushless at OUR
# model structure ('+'-equivalent arm, quadratic thrust, first-order lag). It is never flown as an
# airframe: H2 multiplies the cf21_brushless plant (as armed, all-in draws included) by the ratios
# to this entry (wnn.control_bench.crossflow.h2), so every controller model, the anchor and the
# sensing stay ours. Rotor lag and rotor drag live with the H2 factors (crossflow/h2.py).
# ---------------------------------------------------------------------------
_CRAZYFLOW_PIN = ("utiasDSL/crazyflow 9e85b645e20def1cce7c7da840e8bd6d2fe4b487 (0.4.0) "
                  "crazyflow/dynamics/first_principles/params.toml [cf21B_500]")
_CF21B_CRAZYFLOW = Airframe(
	name="cf21B_crazyflow",
	mass=0.0434,                                             # [cf21B_500] mass
	# Their L = 0.035355 m is the X axis offset a (= 0.050/sqrt 2): the same motor radius as ours.
	arm_length=axis_arm_from_radius(0.050),
	# Their thrust is k1*rpm + k2*rpm^2 (rpm2thrust); at OUR quadratic structure k*pwm^2 with pwm =
	# rpm/rpm_max (D5) the fit is taken at THEIR hover (rpm 15899.9, pwm 0.73404): T_h / pwm_h^2.
	k_thrust=0.19754085232319055,
	# rpm2torque / rpm2thrust at their hover.
	k_drag=0.006112843175819166,
	inertia=(25e-6, 28e-6, 49e-6),                           # [cf21B_500] J diagonal
	gravity=9.81,
	source=f"{_CRAZYFLOW_PIN}: mass, L, rpm2thrust, rpm2torque, thrust_max; rpm_max from "
	       "crazyflow.sim.sim.rotor_vel_limits. Derived values recomputed from the params by "
	       "tests/test_ctrl172_h2.py.",
	inertia_source=f"{_CRAZYFLOW_PIN}: J (their MuJoCo XML diaginertia differs; their dynamics "
	               "read params.toml, docs/ctrl172_cross_sim_check.md §2).",
	notes="Parameter set for the CTRL-172 H2 rescale only (UNFLYABLE as an airframe).",
)

# Airframes whose inner (attitude/rate) loop is not registered yet: every flight path
# refuses them by name (EpisodeConfig.airframe_kwargs / sim_kwargs / cascade_kwargs).
UNFLYABLE_AIRFRAMES = {
	"x500_sitl": "no inner loop registered (the PX4 cascade port is CTRL-86 S3/S4)",
	"cf21B_crazyflow": "CTRL-172 H2 parameter set: flown only as factors on cf21_brushless (crossflow/h2.py)",
}


def require_inner_loop(af: "Airframe") -> None:
	"""Refuse an airframe that has no registered inner loop — never fly it on the legacy
	single loop by accident."""
	why = UNFLYABLE_AIRFRAMES.get(af.name)
	if why is not None:
		raise ValueError(f"airframe '{af.name}' cannot be flown yet: {why}.")


_AIRFRAMES = {
	af.name: af for af in (_CF2X_URDF, _CF21_BRUSHLESS, _CF2X_FIRMWARE, _X500_SITL, _CF21B_CRAZYFLOW)
}


# ---------------------------------------------------------------------------
# Re-deriving the SIM's PID gains for a new airframe.
#
# WHY THIS IS NEEDED. `AttitudePIDConfig` / `AttitudePidRs::new_default()` carry
# hand-tuned constants (roll/pitch kp 1.2, kd 0.30) matched to the RETIRED synthetic
# plant. LQR/LQI/MPC/MPCOF re-derive from the airframe automatically; PID does not, so
# on a sourced airframe PID is the only teacher flying another vehicle's tuning. That
# is an uncontrolled variable in the L4 teacher screen — see
# docs/l4_teacher_screen_results.md "PID-teacher tuning currency".
#
# These gains are the SIM's normalized-PWM gains, NOT the firmware/DSL `_GAINS` above
# (those still await a tested unit mapping). Keeping the two separate is deliberate.
# ---------------------------------------------------------------------------
# The plant the stock gains were hand-tuned against (controller.rs:620-626).
LEGACY_TUNED_PLANT = (0.075, 2.4, 0.0023)   # (arm_length, k_thrust, Ixx)
LEGACY_HOVER = 0.5


def roll_pitch_loop_gain(
	arm_length: float, k_thrust: float, inertia_xx: float, hover: float,
) -> float:
	"""Small-signal roll/pitch loop gain G, rad/s^2 per unit of PID output.

	The sim integrates tau = I*omega_dot and thrust ~ pwm^2, so around hover `p` the
	differential pair contributes d(pwm^2) = 4*p per unit command:
	    G = 4 * arm_length * k_thrust * hover / Ixx
	With u = kp*err - kd*rate the closed loop is theta'' + G*kd*theta' + G*kp*theta = 0,
	hence omega_n = sqrt(G*kp) and zeta = kd*sqrt(G) / (2*sqrt(kp)).
	"""
	return 4.0 * arm_length * k_thrust * hover / inertia_xx


# NO GAIN-DERIVATION FUNCTION LIVES HERE, DELIBERATELY. An earlier draft offered to
# re-derive the legacy hand-tuned (kp, kd) for a new airframe by preserving some
# invariant (omega_n/zeta, the slow pole, LQR's bandwidth, ...). Every one of those
# options manufactures an UNSOURCED number — the precise thing this module exists to
# eliminate — and the choice between them silently decides what an LQ-vs-PID comparison
# measures. Rejected by Luiz, 05/08/2026: "we need to only use citable references".
#
# The citable path instead: `_GAINS[...]` above holds the gains the real vehicle flies,
# and `wnn.control.pid_firmware.AttitudePidFirmware` implements the CASCADE those gains
# belong to (degrees, 500 Hz, force-space output), with the counts->newtons->PWM mapping
# derived from published firmware constants in docs/disturbance_param_sources.md
# "THE UNIT MAPPING". Use that. `roll_pitch_loop_gain` stays because it is a property of
# the plant, not a tuning choice — it is what quantified the legacy gains' staleness.


# ---------------------------------------------------------------------------
# Gains, each bound to one airframe.
# ---------------------------------------------------------------------------
_DSL_UNIT_NOTE = (
	"NOT SI. P/D_COEFF_TOR feed a PWM path with PWM2RPM_SCALE=0.2685, "
	"PWM2RPM_CONST=4070.3, MIN_PWM=20000, MAX_PWM=65535. Our sim's PID emits "
	"normalized PWM in [0,1]; the mapping must be derived and TESTED before use."
)
_FW_UNIT_NOTE = (
	"NOT SI. Attitude loop maps degrees -> deg/s setpoint; rate loop maps deg/s -> "
	"firmware actuator counts. Our sim's PID emits normalized PWM in [0,1]. The "
	"conversion to SI is DONE and pinned: pid_firmware._SiGains.from_firmware is the "
	"only code that sees degrees or counts (training._pid_cascade_kwargs is the "
	"boundary). Never re-derive gains from the airframe — they are sourced, not tuned."
)

_GAINS = {
	# Single-loop (position/attitude) design; no separate rate loop.
	"cf2x_urdf": PidGains(
		airframe="cf2x_urdf",
		attitude=(
			PidAxis(kp=70000.0, ki=0.0, kd=20000.0),
			PidAxis(kp=70000.0, ki=0.0, kd=20000.0),
			PidAxis(kp=60000.0, ki=500.0, kd=12000.0),
		),
		source="gym_pybullet_drones/control/DSLPIDControl.py (UTIAS DSL: Zhou, Xu, "
		       "Du, Vukosavljev, Ngan, Hou) — P/I/D_COEFF_TOR, tuned against cf2x.urdf",
		unit_note=_DSL_UNIT_NOTE,
	),
	# Cascaded attitude + rate, straight from the brushless flight firmware.
	"cf21_brushless": PidGains(
		airframe="cf21_brushless",
		attitude=(
			PidAxis(kp=6.0, ki=3.0, kd=0.0, i_limit=20.0),
			PidAxis(kp=6.0, ki=3.0, kd=0.0, i_limit=20.0),
			PidAxis(kp=6.0, ki=1.0, kd=0.35, i_limit=360.0),
		),
		rate=(
			PidAxis(kp=200.0, ki=400.0, kd=2.5, i_limit=33.3),
			PidAxis(kp=200.0, ki=400.0, kd=2.5, i_limit=33.3),
			PidAxis(kp=120.0, ki=16.7, kd=0.0, i_limit=166.7),
		),
		source="bitcraze/crazyflie-firmware platform_defaults_cf21bl.h @master — the "
		       "gains the real brushless vehicle flies with",
		unit_note=_FW_UNIT_NOTE,
	),
	"cf2x_firmware": PidGains(
		airframe="cf2x_firmware",
		attitude=(
			PidAxis(kp=6.0, ki=3.0, kd=0.0, i_limit=20.0),
			PidAxis(kp=6.0, ki=3.0, kd=0.0, i_limit=20.0),
			PidAxis(kp=6.0, ki=1.0, kd=0.35, i_limit=360.0),
		),
		rate=(
			PidAxis(kp=250.0, ki=500.0, kd=2.5, i_limit=33.3),
			PidAxis(kp=250.0, ki=500.0, kd=2.5, i_limit=33.3),
			PidAxis(kp=120.0, ki=16.7, kd=0.0, i_limit=166.7),
		),
		source="bitcraze/crazyflie-firmware platform_defaults_cf2.h @master",
		unit_note=_FW_UNIT_NOTE,
	),
}
