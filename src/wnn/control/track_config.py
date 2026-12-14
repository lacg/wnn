"""CTRL-101 Phase A (controller ABI 78): the figure-8 TRACKING task of a run, as ONE value.

docs/ctrl101_trajectory_tracking_design.md §1.3 + Amendment 1. Every Rust host gets its
reference from here and NEVER from a Python re-derivation (CLAUDE.md: no Python shortcuts):

  * the TRAINING hosts (DAgger rollouts + per-round eval, calibration sampler, MEMORY
    recorder) take `track=` = kwarg() (7 floats, controller/track_spec.rs) and draw each
    episode's reference in Rust, after the collective jitter;
  * a GA-SEARCH scorer pool flies a randomised per-episode fold (track_fold_tables, ramp
    starts — the scorers' ICs carry no initial velocity);
  * a REPORT / VAL pool flies a fixed figure (eval_period_s) or, unset, the zero (hold)
    table — a population with tracking rows is never scored without a reference.

The tilt clamp (D5) is the position loop's: max_tilt_deg replaces the 30° default for the
teacher, the rivals' derived loop, the student's tilt law and the G5 reference alike.

CTRL-117 (controller ABI 85, --track-att-ref): att_ref picks the feed-forward row of the G5
TRACKING attitude-error reference — "led" (a(t + lead), every ABI <= 84 result) or "now" (a(t)).
It rides the TRAINING hosts (track_train_kwargs: the gate / checkpoint / L4 priority) and every
scorer (track_scorer_kwargs: err / steady / stable, select-tail, the fail / lit tilt columns);
never the student's observation nor the teacher's labels (both keep the lead).

CTRL-146 (controller ABI 90): eval_shape names a SHAPE reference for a REPORT pool instead of the
figure — SimpleFlight's "pentagram:<v>[:<laps>]" / "zigzag" / "poly" or the waypoint mission
"waypoints" (controller/ref_shape_spec.rs, ref_mission.rs). Every table and the mission wire come from
Rust (track_shape_tables); unset (None) every call is the ABI-89 call, byte for byte.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# CTRL-117: the --track-att-ref spellings (controller/track_att_ref.rs TrackAttRef::parse).
ATT_REFS = ("led", "now")


@dataclass(frozen=True)
class TrackConfig:
	"""One run's tracking task (--track fig8 and its knobs)."""
	kind: str = "fig8"
	t_lo: float = 3.5
	t_hi: float = 20.0
	hold_frac: float = 0.25
	ramp_frac: float = 0.25
	ramp_s: float = 1.0
	rotate: bool = True
	lead_s: float = 0.15
	max_tilt_deg: float = 40.0
	crash_m: float = 1.0
	# The figure a REPORT / VAL pool flies (None = the zero table: hold episodes).
	eval_period_s: float | None = None
	# CTRL-107 lever 2 (ABI 83, --track-T-dist): the TRAIN period distribution —
	# "loguniform" (today, the 7-float kwarg) | "freq" | "fastmix:P:LO:HI" (TDIST_KINDS).
	t_dist: str = "loguniform"
	# CTRL-110 (ABI 84): seconds of PREVIEW rows every scorer table carries past its lead rows
	# (RefTable::build_tail) — set for a controller that reads a reference preview (the SimpleFlight
	# MLP: MlpPayload.preview_tail_s()), so its furthest point never reads a frozen final row.
	# 0 = the ABI-83 tables. Not a training knob: the Rust DAgger trainer sets its own tail.
	preview_tail_s: float = 0.0
	# CTRL-117 (ABI 85, --track-att-ref): the G5 tracking attitude-error reference's feed-forward
	# row — "led" = a(t + lead) (today), "now" = a(t) (controller/track_att_ref.rs).
	att_ref: str = "led"
	# CTRL-146 (ABI 90): the SHAPE a REPORT pool flies instead of the figure (None = the figure / zero table).
	eval_shape: str | None = None

	def validate(self) -> None:
		if self.kind != "fig8":
			raise ValueError(f"track kind {self.kind!r}: Phase A builds only 'fig8' (waypoints = Phase C)")
		if not (0.0 < self.t_lo <= self.t_hi and math.isfinite(self.t_hi)):
			raise ValueError(f"track period range must be 0 < lo <= hi, got ({self.t_lo}, {self.t_hi})")
		for name in ("hold_frac", "ramp_frac"):
			if not 0.0 <= getattr(self, name) <= 1.0:
				raise ValueError(f"track {name} must be in [0, 1], got {getattr(self, name)}")
		if not (self.ramp_s >= 0.0 and 0.0 <= self.lead_s <= 1.0 and self.crash_m > 0.0):
			raise ValueError("track ramp_s must be >= 0, lead_s in [0, 1] s (ref_table.rs MAX_LEAD_S) and crash_m > 0")
		if not 0.0 < self.max_tilt_deg < 90.0:
			raise ValueError(f"track max tilt must be in (0, 90) deg, got {self.max_tilt_deg}")
		if self.eval_period_s is not None and not self.eval_period_s > 0.0:
			raise ValueError(f"track eval period must be > 0 s, got {self.eval_period_s}")
		if not 0.0 <= self.preview_tail_s <= 2.0:
			raise ValueError(f"track preview tail must be in [0, 2] s (ref_preview.rs), got {self.preview_tail_s}")
		if self.att_ref not in ATT_REFS:
			raise ValueError(f"track att_ref {self.att_ref!r}: need one of {ATT_REFS}")
		if self.eval_shape is not None and self.eval_period_s is not None:
			raise ValueError(f"track: eval_shape {self.eval_shape!r} and eval_period_s {self.eval_period_s} are exclusive")
		self.t_dist_floats()

	def track_att_ref_kwargs(self) -> dict:
		"""CTRL-117: `track_att_ref=` for every Rust host (RewardGatedConfigPacked and the four scorers),
		only when it is not the default — every "led" call stays byte-identical to ABI 84."""
		return {} if self.att_ref == "led" else {"track_att_ref": self.att_ref}

	def t_dist_floats(self) -> list[float]:
		"""--track-T-dist as the kwarg tail (controller/track_spec.rs PeriodDist): [] for loguniform
		(the kwarg stays today's 7 floats), [1, 0, 0, 0] for freq, [2, P, LO, HI] for fastmix:P:LO:HI.
		Raises ValueError on a malformed or out-of-range spec (Rust re-validates)."""
		kind, _, rest = self.t_dist.partition(":")
		if kind == "loguniform" and not rest:
			return []
		if kind == "freq" and not rest:
			return [1.0, 0.0, 0.0, 0.0]
		if kind != "fastmix":
			raise ValueError(f"track T dist {self.t_dist!r}: need loguniform | freq | fastmix:P:LO:HI")
		try:
			p, lo, hi = (float(x) for x in rest.split(":"))
		except ValueError:
			raise ValueError(f"track T dist {self.t_dist!r}: fastmix needs three numbers P:LO:HI") from None
		if not (0.0 < p < 1.0 and self.t_lo <= lo < hi <= self.t_hi):
			raise ValueError(f"track T dist {self.t_dist!r}: need 0 < P < 1 and {self.t_lo:g} <= LO < HI <= {self.t_hi:g} (the period range)")
		return [2.0, p, lo, hi]

	def kwarg(self) -> list[float]:
		"""RewardGatedConfigPacked(track=): [t_lo, t_hi, hold_frac, ramp_frac, ramp_s, rotate, lead_s]
		(+ [dist, p, lo, hi] only under a non-default --track-T-dist, ABI 83)."""
		self.validate()
		return [float(self.t_lo), float(self.t_hi), float(self.hold_frac), float(self.ramp_frac),
		        float(self.ramp_s), 1.0 if self.rotate else 0.0, float(self.lead_s)] + self.t_dist_floats()

	def max_tilt_rad(self) -> float:
		return math.radians(float(self.max_tilt_deg))

	def lead_steps(self, dt: float) -> int:
		"""THE lead rounding is Rust's (half away from zero, bounded): never re-rounded here —
		Python's round() is half-to-even (pre-deploy review finding 3)."""
		from wnn.control._accel import track_lead_steps
		return int(track_lead_steps(float(self.lead_s), float(dt)))

	@staticmethod
	def step_count(seconds: float, dt: float) -> int:
		"""A duration in steps, by the Rust rounding (track_step_count)."""
		from wnn.control._accel import track_step_count
		return int(track_step_count(float(seconds), float(dt)))

	def fold(self, seed: int, episodes: int, steps: int, dt: float) -> tuple:
		"""The scorers' `track` kwarg for a randomised per-episode SEARCH fold."""
		from wnn.control._accel import track_fold_tables
		table = track_fold_tables(self.kwarg(), int(seed) & 0xFFFF_FFFF_FFFF_FFFF, int(episodes), int(steps), float(dt),
		                          **self._tail_kw())
		w0 = min(self.step_count(self.ramp_s, dt), int(steps) - 1)
		return (table, self.lead_steps(dt), True, w0, float(self.crash_m))

	def fixed(self, period_s: float | None, steps: int, dt: float, w0: int | None = None) -> tuple:
		"""The scorers' `track` kwarg for ONE shared reference: the TEST figure at `period_s`
		(phase 0, d = +1, no rotation, the ramp), or the zero (hold) table when None."""
		from wnn.control._accel import track_reference_table
		lead = self.lead_steps(dt)
		if period_s is None:
			rows = int(steps) + 1 + lead + self._tail_rows(dt)
			return ([0.0] * (rows * 6), lead, False, 0, float(self.crash_m))
		table = track_reference_table(float(period_s), int(steps), float(dt), float(self.lead_s), float(self.ramp_s),
		                              **self._tail_kw())
		w = min(self.step_count(self.ramp_s, dt), int(steps) - 1) if w0 is None else int(w0)
		return (table, lead, False, w, float(self.crash_m))

	def report(self, steps: int, dt: float, episodes: int) -> tuple:
		"""The scorers' `track` kwarg for a REPORT pool: the shape (CTRL-146) when eval_shape is set, else
		fixed(eval_period_s) — the ABI-89 call. A shape is the 6-tuple ([], lead, per_episode, w0, crash_m,
		wire): the Rust host builds the table(s) itself for the episodes it actually flies (one shared, or
		one per flown episode for the random shapes — a floored cell's pool selection never touches them)
		and arms the mission record for the waypoint mission (controller/shape_wire.rs). `episodes` is
		unused for a shape (kept: the figure / zero-table signature)."""
		if self.eval_shape is None:
			return self.fixed(self.eval_period_s, steps, dt)
		from wnn.control._accel import track_shape_wire
		_, w0 = self.shape_steps(dt)
		wire, per_episode = track_shape_wire(str(self.eval_shape), float(dt), float(self.lead_s), float(self.ramp_s),
		                                     float(self.preview_tail_s))
		return ([], self.lead_steps(dt), bool(per_episode), min(int(w0), int(steps) - 1), float(self.crash_m), list(wire))

	def shape_steps(self, dt: float) -> tuple:
		"""CTRL-146: (steps, window start) of the eval shape's TEST episode (Rust track_shape_steps)."""
		from wnn.control._accel import track_shape_steps
		return tuple(int(x) for x in track_shape_steps(str(self.eval_shape), float(self.ramp_s), float(dt)))

	def _tail_kw(self) -> dict:
		"""The table builders' tail kwarg, only when set (every ABI-83 call stays byte-identical)."""
		return {"tail_s": float(self.preview_tail_s)} if self.preview_tail_s > 0.0 else {}

	def _tail_rows(self, dt: float) -> int:
		if self.preview_tail_s <= 0.0:
			return 0
		from wnn.control._accel import track_tail_steps
		return int(track_tail_steps(float(self.preview_tail_s), float(dt)))

	def provenance(self) -> str:
		rot = "rot" if self.rotate else "norot"
		ev = f",eval={self.eval_period_s:g}" if self.eval_period_s is not None else ""
		td = f",Tdist={self.t_dist}" if self.t_dist != "loguniform" else ""
		pv = f",preview_tail={self.preview_tail_s:g}s" if self.preview_tail_s > 0.0 else ""
		ar = f",att_ref={self.att_ref}" if self.att_ref != "led" else ""
		ar += f",shape={self.eval_shape}" if self.eval_shape is not None else ""
		return (f"track:{self.kind}:T[{self.t_lo:g},{self.t_hi:g}]{td},hold={self.hold_frac:g},ramp={self.ramp_frac:g}"
		        f"/{self.ramp_s:g}s,{rot},lead={self.lead_s:g}s,tilt={self.max_tilt_deg:g},crash={self.crash_m:g}m{ev}{pv}{ar}")
