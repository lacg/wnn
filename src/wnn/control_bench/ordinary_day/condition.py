"""CTRL-219: the ordinary day's settings. Defaults = Luiz's rulings of 29/12/2026: the wider range of two papers that flew brushless Crazyflies (KTH:
Sanchez Roncero 2026, arXiv 2609.37316, Table II; Graefe, arXiv 2603.05944), the thrust error and the attitude error KTH's, the motor wear our own.

The physics is controller/ordinary_day.rs, battery.rs and day_plant.rs. Training and TEST draw from the same ranges, with other drones and other seeds. Every
value is a setting; a half-width h means a factor drawn evenly from 1 - h to 1 + h. No controller is told any of it, and every model keeps its design values.
Four things keep the simulator's earlier arguments: the mass, the inertia, the shared command delay and, on the readers, the wear of one drone.
"""
import dataclasses as dc

NO_THRUST_ERROR = 1e-300   # mismatch/level.py: the hover command's own +-10 % error is gone, its random number is still drawn


@dc.dataclass(frozen=True)
class OrdinaryDay:
	thrust_shared: float = 0.05          # KTH (ruled; Graefe's 0.20 is the alternative)
	thrust_motor: float = 0.03           # KTH
	gain_shared: float = 0.03            # KTH: motor speed per command
	gain_motor: float = 0.02             # KTH
	torque_shared: float = 0.20          # Graefe: reaction torque per thrust
	torque_motor: float = 0.05           # KTH
	lag_shared: float = 0.20             # Graefe: of the nominal lag (KTH 0.15)
	lag_motor: float = 0.05              # KTH
	wear: float = 0.15                   # ours, no source: each motor loses 0 to this share of its thrust, drawn evenly
	centre_of_gravity_m: tuple = (0.002, 0.002)   # Graefe's check of the model against his drone (Luiz 29/12): forward and sideways, m; his training range is +-1 cm
	drag: tuple = (0.136, 0.143)         # KTH: forward and sideways
	mass: float = 0.10                   # Graefe (KTH 0.05)
	inertia: float = 0.20                # both
	delay_ms: tuple = (8.0, 12.0)        # Graefe flies 8 ms, KTH 10 ms
	attitude_mean_deg: tuple = (0.3, 0.0, 0.0)     # KTH: roll, pitch, heading; one error per flight
	attitude_std_deg: tuple = (0.8, 0.6, 6.0)
	attitude_clip_deg: tuple = (1.8, 1.5, 10.0)
	attitude_half_deg: tuple = (0.0, 0.0, 0.0)     # an even draw on top (Graefe: 15 on each)
	velocity_mean: tuple = (0.0, 0.0, -0.051)      # KTH, m/s, forward, sideways and up
	velocity_std: tuple = (0.02, 0.02, 0.005)
	battery: bool = True                 # KTH's battery and the firmware's voltage compensation
	reset_voltage: tuple = (3.45, 4.20)  # KTH's training range (it flew its reads from 3.70)
	noise: float = 1.0                   # of the sensors' own: neither paper varies it
	torque_axis_jitter: float = 0.0      # the older per-axis torque error; the motors' own errors take its place

	def fields(self, wear_per_flight: bool) -> list:
		"""The Rust kwarg `ordinary_day`. The trainers draw the wear per flight, the readers per drone (scored)."""
		import wnn.control._accel as A
		if not hasattr(A, "ordinary_day_fields"):
			raise SystemExit("ordinary day: this ram_controller wheel does not have it (ordinary_day_fields)")
		values = self._values(wear_per_flight)
		names = list(A.ordinary_day_fields())
		if set(names) != set(values):
			raise SystemExit(f"ordinary day: the wheel's fields differ: {sorted(set(names) ^ set(values))}")
		return [float(values[n]) for n in names]

	def _values(self, wear_per_flight: bool) -> dict:
		out = {k: getattr(self, k) for k in ("thrust_shared", "thrust_motor", "gain_shared", "gain_motor", "torque_shared", "torque_motor", "lag_shared", "lag_motor")}
		out.update(wear_max=self.wear if wear_per_flight else 0.0, battery=float(self.battery), v_reset_lo=self.reset_voltage[0], v_reset_hi=self.reset_voltage[1])
		out.update(zip(("cog_x_m", "cog_y_m"), self.centre_of_gravity_m), **dict(zip(("drag_x", "drag_y"), self.drag)))
		for kind in ("mean", "std", "clip", "half"):
			out.update({f"att_{kind}_{axis}": v for axis, v in zip(("roll", "pitch", "yaw"), getattr(self, f"attitude_{kind}_deg"))})
		for kind in ("mean", "std"):
			out.update({f"vel_{kind}_{axis}": v for axis, v in zip("xyz", getattr(self, f"velocity_{kind}"))})
		return out

	def levels(self) -> dict:
		"""The parts a scorer reads from its own arguments (stress_cells.jitter_levels, scoring/gates.py)."""
		return dict(inertia=self.inertia, latency_ms=self.delay_ms)

	def scored(self, ec):
		"""The scored config: `ec` = a run's own TEST config, before this condition. The scorer call also needs fields(False)."""
		from wnn.control_bench.scoring import stress_cells as C
		C.require_nominal_lag(ec, "ordinary day")
		ec = dc.replace(ec, mass_jitter=self.mass, inertia_jitter=self.inertia, control_latency_ms=self.delay_ms, collective_cmd_jitter=NO_THRUST_ERROR)
		return C.wear_between(round(1.0 - self.wear, 6), 1.0)(C.noise_times(self.noise)(self._no_axis_jitter(ec)))

	def trained(self, ec):
		"""The training plant: the same ranges and no other (a paired run's T/W tail or wear spread goes). The packed config also needs set_ordinary_day(fields(True))."""
		ec = self._no_axis_jitter(ec)
		return dc.replace(ec, disturbance=dc.replace(ec.disturbance, motor_asym_mag=0.0), train_mass_jitter=self.mass, train_inertia_jitter=self.inertia, train_latency_ms=self.delay_ms,
			train_noise_scale=None if self.noise == 1.0 else self.noise,
			train_tw_tail=None, train_motor_asym_mag=None, train_motor_asym_range=None, train_motor_lag_range=None)

	def _no_axis_jitter(self, ec):
		if ec.disturbance is None:
			raise SystemExit("ordinary day: needs the weather on (its seed keys every draw)")
		return dc.replace(ec, disturbance=dc.replace(ec.disturbance, torque_scale_jitter=self.torque_axis_jitter))


__all__ = ["OrdinaryDay", "NO_THRUST_ERROR"]
