"""CTRL-100 (ABI 75): the POSITION SENSOR model, Python side — one typed value that spells
the Rust kwarg `pos_sensor=` (ram_controller pos_sensor.rs, POS_SENSOR_KW_LEN = 11 floats).

Every controller that reads the translational state (the WNN student in training, TEST, VAL
and every GA-search scoring pool; the classical rivals PID / MPCOF / LQI incl. row B; the MLP
heads through the same scorers) reads it through this model. The DAgger teachers keep the
truth in training (a privileged labeller). All fields at their defaults = OFF: the kwarg is
not sent and every call is the ABI-74 one, byte for byte.

Sourced values: docs/position_sensor_params_sources.md. The two recommended cases:
	lab mocap   PosSensorConfig(sigma_pos=0.001, sigma_vel=0.01, sigma_alt=0.001, sigma_vz=0.01,
	                            delay_ms=10.0, drop_prob=0.07)
	flow deck   PosSensorConfig(sigma_vel=0.075, sigma_alt=0.02, sigma_vz=0.075, delay_ms=10.0,
	                            rate_xy_hz=100.0, rate_z_hz=40.0, pos_mode="integrated",
	                            vel_scale_err=0.10, alt_offset=0.10)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

POS_MODES = ("white", "integrated")
# The Rust kernel's delay ring (pos_sensor::POS_SENSOR_RING): delay < 128 physics steps.
_RING = 128


@dataclass(frozen=True)
class PosSensorConfig:
	"""What the controllers measure of (x, y, z, vx, vy, vz). Units: m, m/s, ms, Hz."""
	sigma_pos: float = 0.0       # white noise on x, y (m)
	sigma_vel: float = 0.0       # white noise on vx, vy (m/s)
	sigma_alt: float = 0.0       # white noise on z (m)
	sigma_vz: float = 0.0        # white noise on vz (m/s)
	delay_ms: float = 0.0        # every channel reads the truth this long ago (quantized to dt)
	rate_xy_hz: float = 0.0      # zero-order hold of x, y, vx, vy (0 = every physics step)
	rate_z_hz: float = 0.0       # zero-order hold of z, vz (0 = every physics step)
	pos_mode: str = "white"      # "integrated": x, y drift by the integral of the vx, vy error
	vel_scale_err: float = 0.0   # per-episode vx, vy scale U(1 - k, 1 + k) per axis
	alt_offset: float = 0.0      # per-episode z offset U(-a, a) (m)
	drop_prob: float = 0.0       # per refresh and group: the measurement is lost, the last one held

	def is_off(self) -> bool:
		return self.kwarg() == [0.0] * 11

	def is_random(self) -> bool:
		return any(v > 0.0 for v in (self.sigma_pos, self.sigma_vel, self.sigma_alt, self.sigma_vz,
		                             self.vel_scale_err, self.alt_offset, self.drop_prob))

	def kwarg(self) -> list:
		"""The Rust layout [σ_pos, σ_vel, σ_alt, σ_vz, delay ms, rate_xy, rate_z, mode, scale, offset, drop]."""
		return [float(self.sigma_pos), float(self.sigma_vel), float(self.sigma_alt), float(self.sigma_vz),
		        float(self.delay_ms), float(self.rate_xy_hz), float(self.rate_z_hz),
		        float(POS_MODES.index(self.pos_mode)) if self.pos_mode in POS_MODES else -1.0,
		        float(self.vel_scale_err), float(self.alt_offset), float(self.drop_prob)]

	def validate(self, dt: float, translation: bool, weather: bool) -> None:
		"""The Rust refusals, raised at argv time (pos_sensor.rs from_kwarg / scorer_spec /
		RewardGatedConfigPacked::validate_pos_sensor)."""
		v = self.kwarg()
		if self.pos_mode not in POS_MODES:
			raise ValueError(f"pos_mode must be one of {POS_MODES}, got {self.pos_mode!r}")
		if not all(math.isfinite(x) for x in v) or min(v[:7] + [v[9]]) < 0.0:
			raise ValueError(f"sigmas, delay, rates and alt_offset must be finite and >= 0, got {v}")
		if not (0.0 <= v[8] < 1.0 and 0.0 <= v[10] < 1.0):
			raise ValueError(f"vel_scale_err and drop_prob must be in [0, 1), got {v[8]} / {v[10]}")
		if round(v[4] * 1e-3 / dt) >= _RING:
			raise ValueError(f"delay {v[4]} ms exceeds the {_RING - 1}-step ring at dt {dt} s")
		for hz in (v[5], v[6]):
			if hz > 0.0 and round(1.0 / (hz * dt)) < 1:
				raise ValueError(f"rate {hz} Hz exceeds the physics rate {1.0 / dt:g} Hz")
		if self.is_off():
			return
		if not translation:
			raise ValueError("the position sensor needs translation (there is no position to measure)")
		if not weather:
			raise ValueError("the position sensor needs a disturbance (its per-episode draws are keyed on the weather seed)")

	def token(self) -> str:
		"""Provenance token for logs (empty when off)."""
		if self.is_off():
			return ""
		return "pos_sensor:" + ",".join(f"{x:g}" for x in self.kwarg())


# The two sourced cases of docs/position_sensor_params_sources.md ("Recommended DEFAULTS") —
# NAMED presets for re-scoring, never a default: an unset sensor is the truth.
PRESETS = {
	# 100 Hz poses (Preiss 2017: broadcast every 10 ms), ~7 % of 10 ms packets lost, 10 ms delay.
	# The rate matters: refreshed at the 1 kHz physics rate, fresh noise would average down ~sqrt(10)
	# and a drop would cost 1 ms instead of a 10 ms packet.
	"mocap": PosSensorConfig(sigma_pos=0.001, sigma_vel=0.01, sigma_alt=0.001, sigma_vz=0.01,
	                         delay_ms=10.0, rate_xy_hz=100.0, rate_z_hz=100.0, drop_prob=0.07),
	# Flow loop 10 ms (~100 Hz) for x, y, vx, vy; ToF 25 ms (40 Hz) for z, vz (firmware, doc case 2).
	"flow": PosSensorConfig(sigma_vel=0.075, sigma_alt=0.02, sigma_vz=0.075, delay_ms=10.0,
	                        rate_xy_hz=100.0, rate_z_hz=40.0, pos_mode="integrated",
	                        vel_scale_err=0.10, alt_offset=0.10),
}


def parse_pos_sensor(spec: str) -> PosSensorConfig:
	"""A preset name (PRESETS) or the 11 Rust-layout values comma-separated
	(sigma_pos,sigma_vel,sigma_alt,sigma_vz,delay_ms,rate_xy_hz,rate_z_hz,mode(0|1),vel_scale_err,alt_offset,drop_prob)."""
	if spec in PRESETS:
		return PRESETS[spec]
	v = [float(x) for x in spec.split(",")]
	if len(v) != 11 or v[7] not in (0.0, 1.0):
		raise ValueError(f"pos sensor spec {spec!r}: a preset {sorted(PRESETS)} or 11 comma-separated values (mode 0|1)")
	return PosSensorConfig(sigma_pos=v[0], sigma_vel=v[1], sigma_alt=v[2], sigma_vz=v[3], delay_ms=v[4],
	                       rate_xy_hz=v[5], rate_z_hz=v[6], pos_mode=POS_MODES[int(v[7])],
	                       vel_scale_err=v[8], alt_offset=v[9], drop_prob=v[10])
