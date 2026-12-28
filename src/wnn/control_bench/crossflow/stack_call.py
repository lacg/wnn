"""One TEST unit's production scorer call, captured exactly as the long scorer captures it
(scoring/long_score.py score_wnn / score_rival), then re-issued with measurement-only extras:
`flight_stack_out` (→ FlightStackBatch, nothing flown) or `track_trace_out` (→ the scorer's own per-step rows).

Rows (the controller names of docs/ctrl172_prereg.md):
  WNN / MLP / SF-PPO / DWC   score_controllers_cpu, via the production evaluator (MLP heads ride ev.score_mlp)
  pid / lqi / mpcofA / mpcofC   score_classical_baseline via classical_baseline.teacher_metrics
  mpcofB   = mpcofA + the probe's Mahony bias compensation (row B, eq-info)
  mpcofB88 = row B + the CTRL-88 TUNED knobs (q_att, q_rate, l) and model lag T_d (THE comparator, with alt-I pi)
"""
import dataclasses as dc

from wnn.control_bench.registry import controller_ids as ids
from wnn.control_bench.registry import mlp_ids as M
from wnn.control_bench.scoring.capture import RecordCall
from wnn.control_bench.scoring.gates import die
from wnn.control_bench.scoring.long_score import long_ec
from wnn.control_bench.scoring.published import load_published, load_run, unit_evaluator
from wnn.control_bench.scoring.rival_variant import RivalVariant

# CTRL-88 TUNED (ctrl101_track_probe.rs CTRL88_TUNED): (T_d model lag s, q_att, q_rate, observer gain l).
CTRL88_TUNED = (0.25, 100.0, 0.125, 0.02)
# The probe rows Python can now build (ABI 110 probe_* kwargs on score_classical_baseline), on the mpcofA call.
PROBE_ROWS = ("mpcofB", "mpcofB88")
# track_trace.rs TRACE_MAX_EPS: the most episodes one scorer call may trace.
TRACE_MAX_EPS = 32


@dc.dataclass(frozen=True)
class UnitCall:
	"""A captured scorer call: the real Rust function and its (args, kwargs)."""
	real: object
	args: tuple
	kwargs: dict

	def reissue(self, extra: dict):
		return self.real(*self.args, **{**self.kwargs, **extra})

	def stacks(self) -> list:
		"""The call's FlightStackBatch objects (one per controller; one for a rival). Nothing is flown."""
		out = []
		self.reissue({"flight_stack_out": out})
		if not out:
			die("flight_stack_out came back empty")
		return out

	def trace(self, episodes) -> list:
		"""The scorer's own per-step trace rows (track_trace.rs TRACE_ROW floats per row) of `episodes`, in episode order.
		One scorer call traces at most TRACE_MAX_EPS episodes, so longer lists are re-issued in chunks and concatenated.
		track_trace_only (ABI 116): each re-issue flies only its own episodes, in parallel, for the same bytes."""
		eps, rows = list(episodes), []
		for i in range(0, len(eps), TRACE_MAX_EPS):
			out = []
			self.reissue({"track_trace_out": out, "track_trace_eps": eps[i:i + TRACE_MAX_EPS], "track_trace_only": True})
			rows += list(out)
		return rows


@dc.dataclass(frozen=True)
class Task:
	"""What a call flies: hold for `seconds`, or the TEST figure-8 at period `T` (scoring/track.py, `laps` laps)."""
	kind: str = "hold"
	seconds: float = 10.0
	T: float = 5.5
	laps: float = 4.0

	def ec(self, ec0, cell, att="led"):
		"""(scored EpisodeConfig, steps) through the scorers' own builders (long_ec / track.track_ec)."""
		if self.kind == "hold":
			return long_ec(ec0, cell, self.seconds)
		from wnn.control_bench.scoring import track as TR
		return TR.track_ec(ec0, cell, self.T, self.laps, att)

	def rival_stable_deg(self):
		"""The rival scorer's per-episode stable bar (track.py _rival_stable_deg on the figure-8; None = the default)."""
		if self.kind == "hold":
			return None
		from wnn.control_bench.scoring import track as TR
		return TR._rival_stable_deg(self.T)


@dc.dataclass(frozen=True)
class HeadRoute:
	"""How a policy head (a non-WNN head flown in the WnnController's policy slot) reaches the production scorer: is_head(id),
	load(id) -> payload, base_id(id) -> the paired WNN run, edit_ec(ec, payload), score(evaluator, payload). The flight
	stack needs nothing per head: it clones the WnnController the scorer call carries, head included."""
	is_head: object
	load: object
	base_id: object
	edit_ec: object
	score: object


def _mlp_route() -> HeadRoute:
	from wnn.control.mlp_payload import with_preview_tail
	return HeadRoute(M.is_mlp, M.load_head, M.base_id, with_preview_tail,
	                 lambda ev, p: ev.score_mlp([p]))


# Every policy-head kind, one route each. MLP, SF-PPO and the CTRL-168 DWC share one: the DWC rides the MLP head slot and
# M.load_head opens either payload.
HEAD_ROUTES = (_mlp_route,)


def head_route(controller: str):
	"""The route of a policy-head id, or None for a WNN genome id."""
	for make in HEAD_ROUTES:
		r = make()
		if r.is_head(controller):
			return r
	return None


def clean_ec(ec):
	"""X0 / H0 (report-only): the simulator as its authors ship it — no W2 disturbance at all (no sensor noise, bias walk,
	dropout, observation delay, gust, tau-bias or wear), TRUTH position, no control latency. Applied to the `nom` cell."""
	return dc.replace(ec, disturbance=None, pos_sensor=None, control_latency_ms=None)


# The W2 fields that model SENSING (DisturbanceConfig D4-D6); every other field is physics (D1-D3, D7).
SENSING_FIELDS = {"gyro_sigma": 0.0, "gyro_bias_walk": 0.0, "accel_sigma": 0.0, "dropout_prob": 0.0, "dropout_len_steps": 0,
                  "obs_delay_steps": 0}


def perfect_ec(ec):
	"""H1p / X1p (report-only, prereg FROZEN v3 §3.1): the cell's PHYSICS kept (every plant draw: mass, inertia, torque scale,
	wear, rotor lag, gust, tau-bias, the T/W floor) and its SENSING dropped — no gyro / accel noise, no bias walk, no
	dropout, no observation delay, TRUTH position, zero control latency."""
	d = ec.disturbance if ec.disturbance is None else dc.replace(ec.disturbance, **SENSING_FIELDS)
	return dc.replace(ec, disturbance=d, pos_sensor=None, control_latency_ms=None)


# A cell's sensing: ours (the cell as scored), perfect (physics only), clean (X0 / H0: nothing).
SENSING = {"ours": None, "perfect": perfect_ec, "clean": clean_ec}


def sensed_ec(ec, sensing: str):
	if sensing not in SENSING:
		die(f"unknown sensing {sensing!r} (one of {sorted(SENSING)})")
	edit = SENSING[sensing]
	return ec if edit is None else edit(ec)


def wnn_call(controller: str, cell: str, task: Task, unit: int, sensing: str = "ours", published=load_published) -> UnitCall:
	"""The WNN (or policy-head) TEST-unit call of long_score.score_wnn / track.score_pc. published(id): the run's loader (a
	PublishedShelf keeps one load per run: ~13 s of YAML + threshold fit, the same for every unit)."""
	route, head = head_route(controller), None
	if route is not None:
		head, controller = route.load(controller), route.base_id(controller)
	pc = published(controller)
	spec = pc.spec
	if task.kind == "hold":
		ec, _ = task.ec(pc.ec0, cell)
	else:
		from wnn.control.tracking import tilt_clamp_override
		from wnn.control_bench.scoring import track as TR
		spec, _ = tilt_clamp_override(pc.spec, None)
		ec, _ = task.ec(pc.ec0, cell, TR.run_att_ref(pc.ec0))
	ec = sensed_ec(ec, sensing)
	if route is not None:
		ec = route.edit_ec(ec, head)
	cap = RecordCall("score_controllers_cpu", cell, "wnn")
	try:
		ev = unit_evaluator(pc, spec, ec, unit, cell)
		ev.score_genomes([pc.genome]) if route is None else route.score(ev, head)
	finally:
		cap.restore()
	if len(cap.calls) != 1:
		die(f"{controller} u{unit}: {len(cap.calls)} scorer calls, expected 1")
	return UnitCall(cap.real, *cap.calls[0])


# CTRL-172 arm B (ABI 113, Luiz 21/12): the motor-level rivals fly arm B as their own CTBR cascade at hold 1 — PID = the
# C2 cascade rival (bit-equal to the motor-level PID row at hold 1, abi38_tests::c2_rival_hold1_equals_the_pid_row); LQI =
# its rate identity ω_sp = −K_ω⁻¹·K_rest·z_rest (AttitudeLqiRs::rate_setpoint, ctrl172_lqi_rate_tests.rs).
ARM_B_HOLD = {"pid": 1, "lqi": 1}


def rival_unit_call(rival: str, cell: str, task: Task, unit: int, alt_integral: str = "off", sensing: str = "ours",
		arm_b: bool = False) -> UnitCall:
	"""A rival's TEST-unit call (long_score.score_rival / track.score_rival: the reference run's config, the rival's
	teacher, hold and feed); mpcofB / mpcofB88 = the mpcofA call + the ABI-110 probe options."""
	from wnn.control import classical_baseline as CB
	from wnn.control_bench.fair.hook import armed
	from wnn.control_bench.scoring.published import pool_episodes
	_, _, a, ec0 = load_run("l2bnm_s1")
	ec, steps = task.ec(ec0, cell)
	ec = RivalVariant(ai=alt_integral).edit(ec)
	ec = sensed_ec(ec, sensing)
	_, tid, hold, est, label = ids.rival("mpcofA" if rival in PROBE_ROWS else rival)
	hold = int(a.action_repeat) if hold is None else hold
	if arm_b and hold == 0:
		if rival not in ARM_B_HOLD:
			die(f"{rival}: a motor-level rival with no arm-B rate decision")
		hold = ARM_B_HOLD[rival]
	sd = task.rival_stable_deg()
	cap = RecordCall("score_classical_baseline", cell, "rival")
	try:
		draw = CB.HoldoutDraw(seed=unit, episodes=pool_episodes(a, cell), steps=steps, eval_folds=a.num_eval_folds,
		                      **({} if sd is None else {"stable_deg": sd}))
		with armed(rival):
			CB.teacher_metrics(ec, draw, CB.TeacherFeed(use_estimator=est), tid, hold, label)
	finally:
		cap.restore()
	if len(cap.calls) != 1:
		die(f"{rival} u{unit}: {len(cap.calls)} scorer calls, expected 1")
	aa, kk = cap.calls[0]
	return UnitCall(cap.real, aa, {**kk, **probe_kwargs(rival)})


def probe_kwargs(rival: str) -> dict:
	"""score_classical_baseline's ABI-110 probe options for the probe rows ({} for every other rival)."""
	if rival == "mpcofB":
		return {"probe_bias_comp": True}
	if rival == "mpcofB88":
		td, qa, qr, l = CTRL88_TUNED
		return {"probe_bias_comp": True, "probe_mpc_weights": (qa, qr, 1.0), "probe_observer_gain": l, "model_motor_lag_s": td}
	return {}


def unit_call(controller: str, cell: str, task: Task, unit: int, alt_integral: str = "off", sensing: str = "ours",
		arm_b: bool = False, published=load_published) -> UnitCall:
	"""Any controller id: a registry WNN id, an MLP id, a classical rival or a probe row. sensing: SENSING (ours | perfect
	= H1p / X1p | clean = X0 / H0). arm_b: a motor-level rival flies its CTBR cascade (ARM_B_HOLD) so the stack
	carries a rate setpoint; every other controller is unchanged (WNN / MLP / mpcof rows are CTBR already)."""
	if controller in ids.RIVAL_IDS + ids.FAIR_IDS + PROBE_ROWS:
		return rival_unit_call(controller, cell, task, unit, alt_integral, sensing, arm_b)
	return wnn_call(controller, cell, task, unit, sensing, published)


def set_pos_sensor(spec: str) -> None:
	"""The scoring position sensor, exactly as the production reads set it (stress_cells.with_pos_sensor reads ONLY
	ALLIN_POS_SENSOR; 'mocap' = the standard all-in read, '' = truth). Set before the first call of a process."""
	import os
	os.environ["ALLIN_POS_SENSOR"] = spec
