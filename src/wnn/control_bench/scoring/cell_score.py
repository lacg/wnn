"""CTRL-83 stress panel: score ONE (controller x cell) at 2 s on the 35 TEST units 99990101..135.

  python -m wnn.control_bench.scoring.cell_score <controller> <cell> <out.npz> [--rival-tail]
    controller: a registry controller id (wnn_sN, <arm>_sN) | mpcofA | mpcofC | pid | lqi
                | an MLP id (registry/mlp_ids.py: the VAL-selected head flown on its paired WNN run's
                  plant/episodes, through ControllerEvaluator.score_mlp; primary cell `all`, `nom` = reference)
    cell      : a stress_cells.CELLS id

REPORT-ONLY (WNN-7: moved from logs/controller/ctrl83/score_cell.py). Scorers (never reimplemented):
  WNN    ControllerEvaluator.score_genomes -> score_controllers_cpu (CPU), the call captured and re-issued with
         episode_errs=True.
  rivals classical_baseline.teacher_metrics -> score_classical_baseline, the call captured; --rival-tail re-issues it
         on every prefix 1..100 and differences the means to get the per-episode error.

Gates (exit 2 on failure, nothing written):
  G1 re-issued WNN row == scored metrics.
  G2 PLANT IDENTITY WNN vs rival on every unit (scoring/gates.py).
  G3 the cell's stress actually reached the call (the stressed kwarg differs from nominal).
  G5 floored cells (`all`, `allz90`): every flown episode clears the cell's T/W floor and every unit flies exactly 100
     (stress_cells.floor_args on the CAPTURED call of both scorers; G2 then compares the SELECTED calls). The per-unit
     count of the first 100 pool episodes accepted is stored in meta["floor"].
  G4 cell nom only: WNN reproduces its logged END headline (run_log.END_TOL); rivals reproduce the per-unit rival lines
     the run printed ("vs PID[est]", "vs MPCOF>rate(h10)[est]"; 0.01 deg print precision).
"""
import argparse
import math
import os
import time

os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
import numpy as np  # noqa: E402

from wnn.control_bench.paths import BenchPaths  # noqa: E402
from wnn.control_bench.registry import controller_ids as ids  # noqa: E402
from wnn.control_bench.registry import mlp_ids as M  # noqa: E402
from wnn.control_bench.registry.run_log import END_TOL, logged_end, unit_rows  # noqa: E402
from wnn.control_bench.scoring import stress_cells as C  # noqa: E402
from wnn.control_bench.scoring.capture import N_MET, Capture  # noqa: E402
from wnn.control_bench.scoring.gates import AXIS_KW, PLANT_MAP, as_arr, bound, die, gate_jitter, plant_identity  # noqa: E402
from wnn.control_bench.scoring.lit import lit_summary, lit_unit  # noqa: E402
from wnn.control_bench.scoring.published import UNITS, load_published, load_run, unit_evaluator  # noqa: E402
from wnn.control_bench.scoring.rival_rows import rival_call, rival_episodes  # noqa: E402
from wnn.io import research_yaml as ry  # noqa: E402

CAP_DEG = 8.0       # per-episode err cap for the tail (episode_tail.rs gate limit); applied to BOTH sides at report
                    # time — the WNN scorer caps only episodes it flags diverged, so raw values are cached


def score_rival(controller, cell, tail):
	rv = ids.rival(controller)
	tag, txt, a, ec0 = load_run("wnn_s1")
	ec = C.apply(cell, ec0)
	U, EPS, KEPT = [], [], []
	for unit in UNITS:
		r, call, real, kept = rival_call(a, ec, unit, rv, cell)
		KEPT.append(kept)
		n = a.test_episodes
		st = float(r["stable_rate"])
		U.append([unit, st, r["mean_attitude_error_deg"], r["mean_steady_error_deg"], r["mean_position_error_m"],
		          r["mean_altitude_error_m"], r["mean_position_hold_m"], round((1 - st) * n)] + r["lit"])
		if tail:
			EPS += _rival_tail(controller, unit, real, call, n, r)
	return tag, a, np.array(U), np.array(EPS) if EPS else np.zeros((0, 4)), KEPT


def _rival_tail(controller, unit, real, call, n, r):
	e, s = rival_episodes(real, call, n)
	if abs(e.mean() - r["mean_attitude_error_deg"]) > 1e-6:
		die(f"{controller} u{unit}: prefix-differenced episodes do not average to the row")
	return [[unit, i, float(x), round(float(y))] for i, (x, y) in enumerate(zip(e, s))]  # raw; the report caps both


def score_wnn(controller, cell, mlp=None):
	"""mlp (CTRL-84): an MlpPayload — `controller` is then the paired WNN id whose run supplies the argv / plant /
	episodes / spec, and the scored controller is that head (ev.score_mlp), not the winner."""
	import wnn.control._accel as A
	pc = load_published(controller)
	if pc.genome.cells is None and mlp is None:
		die(f"{pc.tag}: winner has no cells")
	ec = C.apply(cell, pc.ec0)
	if mlp is not None:   # CTRL-110: a preview head's tables carry its preview tail
		from wnn.control.mlp_payload import with_preview_tail
		ec = with_preview_tail(ec, mlp)
	real = A.score_controllers_cpu
	U, EPS, KEPT = [], [], []
	for unit in UNITS:
		row, m, wkw, kept, fl, lit, ep = _wnn_unit(pc, ec, unit, cell, mlp, real)
		KEPT.append(kept)
		_gate_unit(pc, ec, cell, unit, wkw, kept)
		st = float(row[2])
		a = pc.a
		U.append([unit, st, math.degrees(row[1]), math.degrees(row[5]), m.mean_position_error_m, m.mean_altitude_error_m,
		          m.mean_position_hold_m, round((1 - st) * a.test_episodes)]
		         + lit_unit(fl, lit, a.test_episodes, f"{pc.tag} u{unit}"))
		EPS += [[unit, i, float(e), -1] for i, e in enumerate(ep)]
	return pc.tag, pc.a, np.array(U), np.array(EPS), KEPT


def _wnn_unit(pc, ec, unit, cell, mlp, real):
	"""Score one unit, then re-issue the captured call with the per-episode + literature sinks (G1 on the row)."""
	import wnn.control._accel as A
	cap = Capture("score_controllers_cpu", cell, "wnn")
	try:
		ev = unit_evaluator(pc, pc.spec, ec, unit, cell)
		m = ev.score_genomes([pc.genome])[0] if mlp is None else ev.score_mlp([mlp])[0]
	finally:
		A.score_controllers_cpu = real
	if len(cap.calls) != 1:
		die(f"{pc.tag} u{unit}: {len(cap.calls)} scorer calls, expected 1")
	aa, kk = cap.calls[0]
	ax, fl, lit = [], [], []
	row = real(*aa, **{**kk, "axis_out": ax, "episode_errs": True, "tail_diverged_err_deg": CAP_DEG,
	                   "fail_out": fl, "lit_out": lit})[0]
	ne = int(row[N_MET]); ep = list(row[N_MET + 1:N_MET + 1 + ne])
	if ne != pc.a.test_episodes:
		die(f"{pc.tag} u{unit}: flew {ne} episodes, expected {pc.a.test_episodes}")
	if abs(math.degrees(row[1]) - m.mean_attitude_error_deg) > 1e-9 or abs(math.degrees(row[5]) - m.mean_steady_error_deg) > 1e-9:
		die(f"{pc.tag} u{unit}: G1 re-issued row != scored metrics")
	return row, m, bound(real, aa, kk), (cap.kept[0] if cap.kept else None), fl, lit, ep


def _gate_unit(pc, ec, cell, unit, wkw, kept):
	"""G2 (the rivals fly this plant too: one MPCOF est-fed call on the same config), G5, and G3 on unit 1."""
	_, rcall, rreal, rkept = rival_call(pc.a, ec, unit, ids.RIVALS[0], cell)
	plant_identity(wkw, bound(rreal, *rcall), unit)
	if rkept != kept:
		die(f"u{unit}: G5 the WNN and rival floors accepted {kept} vs {rkept} of the first 100")
	axis = C.CELL[cell][1]
	if axis in AXIS_KW and unit == UNITS[0]:
		_gate_stress(pc, cell, axis, unit, wkw)


def _gate_stress(pc, cell, axis, unit, wkw):
	nom_kw = _nominal_kw(pc.a, pc.ec0, unit)
	for kw in AXIS_KW[axis]:
		got, nom = as_arr(wkw.get(kw)), as_arr(nom_kw.get(PLANT_MAP[kw]))
		if got is None or (nom is not None and got.shape == nom.shape and np.allclose(got, nom)):
			die(f"{cell}: {kw} identical to nominal — the stress did not reach the WNN scorer")
	# D1 (ABI 66): a lag cell holds every model at the nominal design lag.
	if axis in ("lag", "joint") and not np.allclose(as_arr(wkw.get("model_motor_lag_s")), C.NOMINAL["lag_T"]):
		die(f"{cell}: model_motor_lag_s {wkw.get('model_motor_lag_s')} is not the nominal design lag")
	# Cell `all`: the plant's BASE lag (= the WNN twin) is the nominal one; only the per-episode draw moves.
	if axis == "joint":
		if not np.allclose(as_arr(wkw.get("motor_lag_s")), C.NOMINAL["lag_T"]):
			die(f"{cell}: motor_lag_s {wkw.get('motor_lag_s')} is not the nominal lag the twin keeps")
		if not np.allclose(as_arr(wkw.get("train_motor_lag_range")), C.CELL_LAG_RANGE[cell]):
			die(f"{cell}: train_motor_lag_range {wkw.get('train_motor_lag_range')} != {C.CELL_LAG_RANGE[cell]}")
		gate_jitter(cell, wkw)


def _nominal_kw(a, ec0, unit):
	_, rcall, rreal, _ = rival_call(a, ec0, unit, ids.RIVALS[0])
	return bound(rreal, *rcall)


def gate_nominal(controller, tag, U):
	m = U.mean(0)
	if ids.is_wnn(controller):
		end = logged_end(tag)
		v = dict(stable=100 * m[1], err=m[2], steady=m[3], pos=m[4])
		bad = [f"{k} {v[k]:.4f} vs logged {end[k]}" for k in END_TOL if abs(v[k] - end[k]) > END_TOL[k]]
		if int(U[:, 7].sum()) != end["fails"]:
			bad.append(f"fails {int(U[:, 7].sum())} vs logged {end['fails']}")
		if bad:
			die(f"{tag}: nominal re-score does not reproduce the logged END: " + "; ".join(bad))
		return f"G4 ok: reproduces logged END stable {end['stable']} err {end['err']} steady {end['steady']} pos {end['pos']} fails {end['fails']}"
	printed = {"pid": "PID[est]", "mpcofA": "MPCOF>rate(h10)[est]"}.get(controller)
	if printed is None:
		return "G4 n/a: the run prints no per-unit line for this rival"
	rows = unit_rows(str(BenchPaths.from_env().run_out(tag)))[printed]
	worst, worst_st = 0.0, 0.0
	for u in U:
		p = rows[int(u[0])]
		worst_st = max(worst_st, abs(100 * u[1] - p[0]))
		worst = max(worst, abs(u[2] - p[1]), abs(u[3] - p[2]), abs(u[4] - p[3]))
	if worst > 0.0051 or worst_st > 0.051:
		die(f"{controller}: nominal does not reproduce the run's printed per-unit '{printed}' lines (max dev {worst:.4f})")
	return f"G4 ok: 35/35 units reproduce the run's printed '{printed}' lines (max dev {worst:.4f}, print precision 0.005)"


def score(controller, cell, rival_tail):
	if M.is_mlp(controller):
		from wnn.control.mlp_payload import MlpPayload
		return score_wnn(M.base_id(controller), cell, mlp=MlpPayload.load(M.payload_path(controller)))
	if ids.is_wnn(controller):
		return score_wnn(controller, cell)
	return score_rival(controller, cell, rival_tail)


def write(o, tag, a, U, EPS, KEPT, t0):
	g4 = gate_nominal(o.controller, tag, U) if o.cell == "nom" else "G4 n/a (stressed cell)"
	abi = int(__import__("ram_controller").ABI_VERSION)
	meta = dict(controller=o.controller, cell=o.cell, cell_def=C.CELL[o.cell][2], tag=tag, abi=abi,
	            seconds=round(time.time() - t0, 1), gate=g4, units=len(U), episodes=int(a.test_episodes))
	fl = C.floor_of(o.cell)
	if fl is not None:
		meta["floor"] = dict(tw_floor=fl, pool=C.FLOOR_POOL, accepted_first100=[int(k) for k in KEPT],
		                     acceptance=round(sum(KEPT) / (len(KEPT) * a.test_episodes), 4))
	tmp = o.out + ".tmp.npz"
	np.savez(tmp, units=U, eps=EPS, meta=ry.dumps_line(meta))
	os.replace(tmp, o.out)
	return meta, fl


def report(o, a, U, EPS, meta, fl):
	m = U.mean(0)
	fails = int(U[:, 7].sum())
	tail = (f"p99.9(cap {CAP_DEG:g}) {np.percentile(np.minimum(EPS[:, 2], CAP_DEG), 99.9, method='inverted_cdf'):.3f}"
	        if len(EPS) else "p99.9 n/a")
	lt = lit_summary(U, 8)
	print(f"[ctrl83] {o.controller:8s} {o.cell:7s} stable {100*m[1]:.2f} err {m[2]:.3f} steady {m[3]:.3f} pos {m[4]:.4f} "
	      f"fails {fails}/{len(U)*a.test_episodes} track-fail {lt['track_fail']} tilt {lt['tilt']:.3f} worst-unit err {U[:, 2].max():.3f} {tail} | ABI {meta['abi']} | {meta['seconds']}s | {meta['gate']}"
	      + (f" | G5 floor T/W>={fl:g}: acceptance {100 * meta['floor']['acceptance']:.1f}%" if fl is not None else ""), flush=True)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("controller", choices=ids.all_controllers() + M.MLP_IDS)
	ap.add_argument("cell", choices=list(C.CELL))
	ap.add_argument("out")
	ap.add_argument("--rival-tail", action="store_true")
	o = ap.parse_args()
	t0 = time.time()
	tag, a, U, EPS, KEPT = score(o.controller, o.cell, o.rival_tail)
	meta, fl = write(o, tag, a, U, EPS, KEPT, t0)
	report(o, a, U, EPS, meta, fl)


if __name__ == "__main__":
	main()
