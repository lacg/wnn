"""Score ONE (controller x cell x horizon) on the 35 TEST units (the all-in backbone; CTRL-93 long-flight probe).
REPORT-ONLY. WNN-7: moved from logs/controller/ctrl93/long_score.py.

  python -m wnn.control_bench.scoring.long_score <controller> <cell> <seconds> <out.npz> [--alt-integral off|pi|pole3]
                                                 [--rival-teacher-omega W]
    --alt-integral (CTRL-148, Luiz 13/12): a RIVAL flies the L3 altitude integrator in its (Rust) altitude law —
                   EpisodeConfig.alt_integral, the kwarg classical_baseline.teacher_metrics already passes; off = as before
    --rival-teacher-omega (CTRL-152 / CTRL-153): a RIVAL flies its position loop at omega_n = W (EpisodeConfig.
                   teacher_pos_omega -> score_classical_baseline, ABI >= 97); its G5 reference stays the read's.
                   --rival-knobs (row B88's MPC retune) has no binding in the classical scorer: refused.
    controller: a registry WNN id | mpcofA | pid | lqi      (row B = scoring/rowb.py, the cargo probe)
                | an MLP id (registry/mlp_ids.py: the VAL-selected head flown on its paired WNN run's plant / episodes /
                  spec via ControllerEvaluator.score_mlp — the SAME Rust call + gates)
    cell      : nom | all  (stress_cells; `all` = Amendment 5, T/W >= 1.44 floor + pool resampling)
    seconds   : episode length; steps = seconds / dt (dt = 1 ms)

The ONLY change vs cell_score is EpisodeConfig.steps_per_episode on the SCORED config. The WNN's thermometer
thresholds are fitted on the NOMINAL 2 s config (ec0, untouched), exactly as the stress cells do. Episodes per unit =
the run's TEST count (100), so the floored cell uses stress_cells.floor_args unchanged and the row-B probe (asserts
100/unit) flies the identical episodes.

Per unit stored: [unit, stable, err deg, steady deg, fails, diverged, episodes_hold, err_yaw deg, pos m, track_fail,
n_succ, tilt deg, tilt_succ deg, pos_succ m, err_roll deg, err_pitch deg]. Caches written before 28/11 have 8 columns
(no pos), before CTRL-110 9 (no track_fail), before CTRL-114 10 (no literature block). track_fail = the sim diverged or
the TRUE 3-D distance from the reference exceeded 1 m at any step (controller/track_fail.rs), the SAME verdict for
every row. The literature block (lit.py): n_succ, tilt over every episode, tilt_succ / pos_succ over n_succ (NaN when
none), err_roll / err_pitch = the axis split's whole-episode means, DEGREES for every row. Measurement only.
  WNN    diverged = exact (episode-tail sink sentinel: a diverged episode = SENT); episodes_hold from axis_out.
  rival  diverged = n/a here (the classical scorer has no per-episode output); episodes_hold from axes=True.
Gates (exit 2): WNN G1 (the evaluator's metrics == the one call's row) every unit; G2 plant identity WNN vs rival on
unit 1; G5 floor (both sides accept the same count) on unit 1; steps reached both calls.
"""
import dataclasses as dc
import math
import os
import sys
import time

os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
import numpy as np  # noqa: E402

from wnn.control_bench.registry import controller_ids as ids  # noqa: E402
from wnn.control_bench.registry import mlp_ids as M  # noqa: E402
from wnn.control_bench.scoring import stress_cells as C  # noqa: E402
from wnn.control_bench.scoring.capture import N_MET, SENT, OneCall  # noqa: E402,F401
from wnn.control_bench.scoring.gates import bound, die, plant_identity  # noqa: E402
from wnn.control_bench.scoring.lit import lit_summary, lit_unit  # noqa: E402
from wnn.control_bench.scoring.published import UNITS, load_published, load_run, unit_evaluator  # noqa: E402
from wnn.control_bench.scoring.rival_rows import rival_call  # noqa: E402
from wnn.control_bench.scoring.rival_variant import RivalVariant  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

RIVAL = {r[0]: r for r in ids.RIVALS}
COLUMNS = ["unit", "stable", "err", "steady", "fails", "diverged", "episodes_hold", "err_yaw", "pos", "track_fail",
           "n_succ", "tilt", "tilt_succ", "pos_succ", "err_roll", "err_pitch"]


def long_ec(ec0, cell, seconds):
	ec = C.with_pos_sensor(C.apply(cell, ec0))  # CTRL-100: the sensor comes ONLY from ALLIN_POS_SENSOR (unset = the truth)
	steps = int(round(seconds / float(ec.dt)))
	return dc.replace(ec, steps_per_episode=steps), steps


def axes_get(ax, name):
	from wnn.control.classical_baseline import AXIS_FIELDS
	return float(ax[AXIS_FIELDS.index(name)])


# CTRL-173 (ABI 114): the WNN scorer per device. Both carry the same sinks and, since ABI 114, produce the SAME
# bytes (rows, episode tail, axis split, track-fail, literature record) — device_identity.py checks it.
SCORER = {"cpu": "score_controllers_cpu", "gpu": "score_controllers_metal"}
EVAL_MODE = {"cpu": "0", "gpu": "1"}


def score_wnn(controller, cell, seconds, mlp=None, device="cpu", units=UNITS):
	"""mlp (CTRL-84): an MlpPayload; `controller` is then the paired WNN id whose run supplies argv / plant /
	episodes / spec / thresholds, and the scored controller is that head (ev.score_mlp), not the winner.
	device (CTRL-173): "cpu" (the published caches' scorer) | "gpu" (the Metal scorer, ABI >= 114)."""
	import wnn.control._accel as A
	pc = load_published(controller)
	ec, steps = long_ec(pc.ec0, cell, seconds)
	if mlp is not None:   # CTRL-110: a preview head's tables carry its preview tail
		from wnn.control.mlp_payload import with_preview_tail
		ec = with_preview_tail(ec, mlp)
	name = SCORER[device]
	real = getattr(A, name)
	U = []
	for unit in units:
		cap = OneCall(name, cell, "wnn")
		os.environ["WNN_CONTROLLER_GPU_EVAL"] = EVAL_MODE[device]
		try:
			ev = unit_evaluator(pc, pc.spec, ec, unit, cell, gpu=device == "gpu")
			m = ev.score_genomes([pc.genome])[0] if mlp is None else ev.score_mlp([mlp])[0]
		finally:
			setattr(A, name, real)
			os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
		if not cap.calls:
			die(f"{pc.tag} u{unit}: the evaluator never called {name} (device {device})")
		U.append(_wnn_row(pc, ec, cell, unit, steps, cap, m, real))
	return pc.tag, pc.a, steps, np.array(U)


def _wnn_row(pc, ec, cell, unit, steps, cap, m, real):
	a, tag = pc.a, pc.tag
	aa, kk = cap.calls[0]
	wkw = bound(real, aa, kk)
	if int(wkw["steps"]) != steps:
		die(f"{tag} u{unit}: WNN call steps {wkw['steps']} != {steps}")
	if len(cap.calls) != 1:
		die(f"{tag} u{unit}: {len(cap.calls)} scorer calls, expected 1")
	ax, row = list(cap.ax), cap.rows[0]
	if len(cap.fl) != 2 or int(cap.fl[1]) != a.test_episodes:
		die(f"{tag} u{unit}: track-fail sink {cap.fl} (expected [lost, {a.test_episodes}])")
	ne = int(row[N_MET]); ep = np.array(row[N_MET + 1:N_MET + 1 + ne])
	if ne != a.test_episodes:
		die(f"{tag} u{unit}: flew {ne} episodes, expected {a.test_episodes}")
	if abs(math.degrees(row[1]) - m.mean_attitude_error_deg) > 1e-9 or abs(math.degrees(row[5]) - m.mean_steady_error_deg) > 1e-9:
		die(f"{tag} u{unit}: G1 re-issued row != scored metrics")
	if unit == UNITS[0]:
		_, rcall, rreal, rkept = rival_call(a, ec, unit, RIVAL["mpcofA"], cell)
		plant_identity(wkw, bound(rreal, *rcall), unit)
		if cap.kept and rkept != cap.kept[0]:
			die(f"u{unit}: G5 the WNN and rival floors accepted {cap.kept[0]} vs {rkept}")
	st = float(row[2])
	lit = lit_unit(cap.fl, cap.lit, a.test_episodes, f"{tag} u{unit}")
	return ([unit, st, math.degrees(row[1]), math.degrees(row[5]), round((1 - st) * ne), int((ep >= SENT).sum()),
	         axes_get(ax, "episodes_hold"), math.degrees(axes_get(ax, "err_yaw")), m.mean_position_error_m, lit[0]]
	        + lit[1:] + [math.degrees(axes_get(ax, "err_roll")), math.degrees(axes_get(ax, "err_pitch"))])


def score_rival(controller, cell, seconds, variant=RivalVariant()):
	variant.require_classical(controller)
	tag, txt, a, ec0 = load_run("l2bnm_s1")
	ec, steps = long_ec(ec0, cell, seconds)
	ec = variant.edit(ec)   # CTRL-148 L3 altitude integral, CTRL-152/153 flown omega (the published row: unchanged)
	U = []
	for unit in UNITS:
		r, _, _, _ = rival_call(a, ec, unit, RIVAL[controller], cell, axes=True)
		st, n = float(r["stable_rate"]), a.test_episodes
		ax = r["axes"]
		if int(ax["episodes_all"]) != n:
			die(f"{controller} u{unit}: axes episodes_all {ax['episodes_all']} != {n}")
		U.append([unit, st, r["mean_attitude_error_deg"], r["mean_steady_error_deg"], round((1 - st) * n), -1,
		          float(ax["episodes_hold"]), math.degrees(float(ax["err_yaw"])), r["mean_position_error_m"], r["lit"][0]]
		         + r["lit"][1:] + [math.degrees(float(ax["err_roll"])), math.degrees(float(ax["err_pitch"]))])
	return tag, a, steps, np.array(U)


def score(controller, cell, seconds, variant=RivalVariant()):
	if not variant.is_published() and (M.is_mlp(controller) or ids.is_wnn(controller)):
		sys.exit(f"long_score --alt-integral / --rival-*: rivals only ({controller} flies its run's own flags)")
	if M.is_mlp(controller):
		return score_wnn(M.base_id(controller), cell, seconds, mlp=M.load_head(controller))
	if ids.is_wnn(controller):
		return score_wnn(controller, cell, seconds)
	return score_rival(controller, cell, seconds, variant)


def variant_arg(rest) -> RivalVariant:
	"""The trailing options (RivalVariant.add_options) -> the variant; [] = the published row (exit on anything else)."""
	import argparse
	ap = argparse.ArgumentParser(prog="long_score", add_help=False)
	RivalVariant.add_options(ap)
	return RivalVariant.from_options(ap.parse_args(rest))


def variant_meta(variant) -> dict:
	"""The npz meta keys a variant adds (the published row: none, the meta of before, byte-identical)."""
	out = {} if variant.ai == "off" else {"alt_integral": variant.ai}   # CTRL-148
	return out if variant.tpo is None else {**out, "teacher_pos_omega": float(variant.tpo)}   # CTRL-153


def main():
	controller, cell, seconds, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
	variant = variant_arg(sys.argv[5:])
	if cell not in ("nom", "all"):
		sys.exit("cell must be nom | all")
	t0 = time.time()
	tag, a, steps, U = score(controller, cell, seconds, variant)
	meta = dict(controller=controller, cell=cell, seconds=seconds, steps=steps, tag=tag, units=len(U),
	            episodes=int(a.test_episodes), abi=int(__import__("ram_controller").ABI_VERSION),
	            wall_s=round(time.time() - t0, 1), err_yaw_units="deg", err_roll_pitch_units="deg", columns=COLUMNS,
	            mlp_payload=M.payload_path(controller) if M.is_mlp(controller) else None, **variant_meta(variant))
	tmp = out + ".tmp.npz"
	np.savez(tmp, units=U, meta=ry.dumps_line(meta))
	os.replace(tmp, out)
	m = U.mean(0)
	lt = lit_summary(U, 9)
	print(f"[ctrl93] {controller:9s} {cell:4s} {seconds:6.1f}s stable {100*m[1]:.2f} err {m[2]:.3f} steady {m[3]:.3f} "
	      f"pos {m[8]:.4f} fails {int(U[:,4].sum())} track-fail {lt['track_fail']} tilt {lt['tilt']:.3f} "
	      f"pos_succ {lt['pos_succ'] if lt['pos_succ'] is None else round(lt['pos_succ'], 4)} "
	      f"div {int(U[:,5].sum()) if U[0,5] >= 0 else 'n/a'} hold-reached {int(U[:,6].sum())} "
	      f"| {meta['wall_s']}s", flush=True)


if __name__ == "__main__":
	main()
