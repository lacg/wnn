"""WNN-11 / CTRL-144 crash-onset decomposition (REPORT-ONLY diagnostic). One controller key per invocation.

Per failed episode of the key's fail-probe dump (cell, T; the production scoring sensor): re-fly the unit through
trace_probe.traced (track.py's own score_wnn + the ABI-79 trace), GATE the crashed flags against the dump, then on
TRUTH kinematics:
  s = a + g z^ (specific force, world), b = body z (quaternion), f/m := s.b (what an ideal acc_z reads)
  dAz = a_z - a_ref,z = (f/m - f_ref/m) cos th + f_ref/m (cos th - cos th_ref) + resid
  f_ref/m = sqrt(a_ref,xy^2 + (g + a_ref,z)^2), cos th_ref = (g + a_ref,z) / (f_ref/m)
and, at the onset (first |e_z| > 0.3 m), the 0.5 s window's thrust / tilt / residual share of the divergence and how
much of each input row sat past its outermost cut. Writes a compact per-episode YAML <out-dir>/onset_<key>.yaml;
crash_onset_report.py aggregates them. Method: docs/wnn11_crash_onset_decomposition.md (ported unchanged from the
09/12 /tmp/wnn11_onset/onset.py; the 09/12 base outputs are in logs/controller/ctrl144/onset/base/).

  python -m wnn.control_bench.probes.crash_onset --arm l2bnmp_mocap_trpl2h5otb10az --seed 1 [--cell all] [--T 3.5]
          [--laps 4] [--units N] [--out-dir <logs>/ctrl144/onset]
  python -m wnn.control_bench.probes.crash_onset --key l2bnmp_mocap_trpl2h5otb10_s2
"""
import argparse
import os
import sys
import time

import numpy as np

from wnn.control._accel import require_accel
from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.probes import fail_probe as FP
from wnn.control_bench.probes import sat_probe as SP
from wnn.control_bench.probes import scoring_sensor as SS
from wnn.control_bench.probes import trace_probe as TP
from wnn.control_bench.scoring import track as TK
from wnn.control_bench.scoring.published import load_published
from wnn.io import research_yaml as ry

G = 9.81
ONSET_M = 0.3
WIN_S = 0.5
MAX_FAILS_PER_UNIT = 32
MAX_SURVIVORS_PER_UNIT = 8


def default_out_dir() -> str:
	return os.path.join(str(BenchPaths.from_env().logs), "ctrl144", "onset")


def out_path(out_dir: str, key: str) -> str:
	return os.path.join(out_dir, f"onset_{key}.yaml")


# ---- kinematics helpers ---------------------------------------------------------------------------------------

def quat_bz(q):
	w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
	return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=1)


def smooth_diff(v, dt, n=10):
	k = np.ones(n) / n
	vp = np.concatenate([np.repeat(v[:1], n, 0), v, np.repeat(v[-1:], n, 0)])
	vs = np.stack([np.convolve(vp[:, i], k, mode="same") for i in range(v.shape[1])], axis=1)[n:-n]
	return np.gradient(vs, dt, axis=0)


def lagged(x, dt, tau=0.2):
	y = np.empty_like(x)
	y[0] = x[0]
	al = dt / tau
	for i in range(1, len(x)):
		y[i] = y[i - 1] + al * (x[i] - y[i - 1])
	return y


def thrust_gain(fm, pwm, t, dt):
	"""kappa = (thrust/m) / mean(pwm_applied^2): pwm_applied ~ first-order lag (0.2 s) of the commanded pwm.
	Fitted over t in [0.3 s, end]; kappa/g = measured mean-motor T/W, sqrt(g/kappa) = measured hover pwm."""
	pl = np.stack([lagged(pwm[:, j], dt) for j in range(4)], axis=1)
	p2 = (pl ** 2).mean(1)
	m = t >= 0.3
	if m.sum() < 200:
		m = t >= 0.0
	return float(np.sum(fm[m] * p2[m]) / np.sum(p2[m] ** 2))


def tilt_law(e, ev, ar, wn, zeta, mt):
	ax = ar[:, 0] + wn * wn * e[:, 0] + 2 * zeta * wn * ev[:, 0]
	ay = ar[:, 1] + wn * wn * e[:, 1] + 2 * zeta * wn * ev[:, 1]
	roll, pitch = (np.asarray(v) for v in require_accel().ideal_tilt("exact", ax.tolist(), ay.tolist(), G, mt))
	return roll, pitch, ax, ay


# ---- per-episode analysis -------------------------------------------------------------------------------------

def _until_crash(r):
	"""The episode's rows up to and including the first crashed row; (rows, crashed row indices)."""
	cr = np.nonzero(r[:, TP.C_CRASH] > 0)[0]
	ic = cr[0] if len(cr) else len(r) - 1
	return r[:ic + 1], cr


def _decompose(r, table, lead, dt, law):
	"""Truth kinematics + the dAz decomposition + the attitude-law errors, as a dict of per-step arrays."""
	k = r[:, TP.C_K].astype(int)
	v = r[:, [TP.C_VX, TP.C_VY, TP.C_VZ]]
	a = smooth_diff(v, dt)
	bz = quat_bz(r[:, 24:28])
	fm = ((a + np.array([0, 0, G])) * bz).sum(1)          # specific force along body z (= ideal acc_z, truth)
	cth = bz[:, 2]
	ref = table[k]                                         # x,y,vx,vy,ax,ay at row k
	azr = np.gradient(np.gradient(r[:, TP.C_ZREF], dt), dt)
	fref = np.sqrt(ref[:, 4] ** 2 + ref[:, 5] ** 2 + (G + azr) ** 2)
	cref = (G + azr) / fref
	d = dict(v=v, fm=fm, cth=cth, fref=fref, cref=cref, daz=a[:, 2] - azr)
	d.update(_terms(d))
	d.update(_law_errors(r, table, k, lead, ref, v, d["fref"], d["cth"], law))
	return d


def _terms(d):
	thr = (d["fm"] - d["fref"]) * d["cth"]
	tlt = d["fref"] * (d["cth"] - d["cref"])
	return dict(thr=thr, tlt=tlt, res=d["daz"] - thr - tlt)


def _law_errors(r, table, k, lead, ref, v, fref, cth, law):
	"""Roll / pitch error vs the outer tilt law, and the tilt term against the student's own commanded tilt."""
	wn, zeta, mt = law
	arl = table[np.minimum(k + lead, len(table) - 1), 4:6]
	e = r[:, [TP.C_EX, TP.C_EY]]
	ev = ref[:, 2:4] - v[:, :2]
	rr, pr, axc, ayc = tilt_law(e, ev, arl, wn, zeta, mt)
	fcmd = np.sqrt(axc ** 2 + ayc ** 2 + G * G)
	ccmd = G / fcmd
	return dict(roll_err=rr - r[:, TP.C_ROLL], pitch_err=pr - r[:, TP.C_PITCH], tlt_cmd=fref * (cth - ccmd))


def _crash_summary(r, cr, d, dt):
	ez = r[:, TP.C_EZ]
	out = dict(crashed=bool(len(cr)), t_crash=float(r[-1, TP.C_T]), ez_crash=float(ez[-1]),
	           exy_crash=float(np.hypot(*r[-1, [TP.C_EX, TP.C_EY]])))
	kap = thrust_gain(d["fm"], r[:, TP.C_PWM], r[:, TP.C_T], dt)
	anc0 = float(r[0, TP.C_ANCHOR])
	out.update(kappa=kap, tw_meas=kap / G, hover_pwm=float(np.sqrt(G / kap)), anchor=anc0,
	           anchor_surplus=kap * anc0 ** 2 / G - 1.0, max_abs_ez=float(np.max(np.abs(ez))),
	           ez_extreme=float(ez[np.argmax(np.abs(ez))]))
	out["kind"] = "climb" if ez[-1] < 0 else "sink"          # e_z = z_ref - z: negative = above the reference
	out["z_dom"] = bool(abs(ez[-1]) >= out["exy_crash"])
	return out


def _onset_window(r, io, dt):
	"""(window slice, divergence sign) for onset row io: +1 = climbing away (z above ref) => divergence is +a_z."""
	i0 = max(0, io - int(WIN_S / dt))
	return slice(i0, io + 1), -np.sign(r[io, TP.C_EZ])


def _onset_terms(d, sl, sgn, dt):
	integ = lambda x: float(np.sum(x[sl]) * dt)
	mean = lambda x: float(np.mean(x[sl]))
	return dict(dv_daz=sgn * integ(d["daz"]), dv_thr=sgn * integ(d["thr"]), dv_tilt=sgn * integ(d["tlt"]),
	            dv_res=sgn * integ(d["res"]), dv_tilt_cmd=sgn * integ(d["tlt_cmd"]),
	            m_daz=mean(d["daz"]), m_thr=mean(d["thr"]), m_tilt=mean(d["tlt"]), m_res=mean(d["res"]),
	            fm_mean=mean(d["fm"]), fref_mean=mean(d["fref"]))


def _onset_attitude(r, d, sl):
	pwm = r[:, TP.C_PWM].mean(1)
	deg = lambda c: float(np.degrees(np.mean(np.arccos(np.clip(c[sl], -1, 1)))))
	return dict(tilt_deg=deg(d["cth"]), tilt_ref_deg=deg(d["cref"]),
	            pwm_minus_anchor=float(np.mean(pwm[sl] - r[sl, TP.C_ANCHOR])), sp_T=float(np.nanmean(r[sl, TP.C_SPT])),
	            att_err_deg=float(np.degrees(np.mean(r[sl, 35]))))


def _onset_range(r, d, sl, io, cuts):
	"""Share of the window past each row's outermost cut, and the row's value at the onset instant."""
	past = lambda x, c: float(np.mean(np.abs(x[sl]) > max(abs(c[0]), abs(c[-1]))))
	fm, vz, alt = d["fm"], d["v"][:, 2], r[:, TP.C_ALTERR]
	out = dict(accz_past=_outside(fm[sl], cuts["acc_z"]), accz_at=float(fm[io]),
	            alt_err_past=past(alt, cuts["alt_err"]), alt_err_at=float(alt[io]),
	            roll_err_past=past(d["roll_err"], cuts["roll_err"]), roll_err_at=float(d["roll_err"][io]),
	            pitch_err_past=past(d["pitch_err"], cuts["pitch_err"]), pitch_err_at=float(d["pitch_err"][io]),
	            vz_past=past(vz, cuts["vz"]), vz_at=float(vz[io]), vz_o_past=past(vz, cuts["vz_o"]),
	            roll_err_o_past=past(d["roll_err"], cuts["roll_err_o"]))
	if "acc_z_o" in cuts:                                  # CTRL-144 arm A: the g-centred acc_z twin (not zero-referenced)
		out["accz_o_past"] = _outside(fm[sl], cuts["acc_z_o"])
	return out


def _outside(x, c):
	"""Share of x below the lowest or above the highest cut (rows that are NOT zero-referenced, e.g. acc_z)."""
	return float(np.mean((x > c[-1]) | (x < c[0])))


def _onset(r, d, dt, cuts):
	big = np.nonzero(np.abs(r[:, TP.C_EZ]) > ONSET_M)[0]
	if not len(big):
		return None
	io = big[0]
	sl, sgn = _onset_window(r, io, dt)
	o = dict(t_on=float(r[io, TP.C_T]), dir="climb" if sgn > 0 else "sink")
	o.update(_onset_terms(d, sl, sgn, dt))
	o.update(_onset_attitude(r, d, sl))
	o.update(_onset_range(r, d, sl, io, cuts))
	return o


def analyse(r, table, lead, dt, cuts, law):
	"""One traced episode -> the crash summary + the onset decomposition (None if |e_z| never passed 0.3 m)."""
	r, cr = _until_crash(r)
	d = _decompose(r, table, lead, dt, law)
	out = _crash_summary(r, cr, d, dt)
	out["onset"] = _onset(r, d, dt, cuts)
	return out


# ---- one key: trace every failing unit --------------------------------------------------------------------------

def _failures(k, cell, t):
	fp = FP.existing(k, cell, t)
	if fp is None:
		sys.exit(f"[onset] no fail-probe dump of {k} {cell} T={t:g} on this sensor: run the 'probe' scoring stage first")
	dump = ry.load(fp)["episodes"]
	fails = {}
	for e in dump:
		if e["crashed"]:
			fails.setdefault(e["unit"], []).append(e["ep"])
	return dump, fails


def _context(k, cell, t, laps):
	"""(published, cuts, reference table, lead, outer-law (wn, zeta, max tilt), dt) for key k."""
	pc = load_published(k)
	cuts = {n: np.asarray(c) for n, c in SP.all_cuts(pc).items()}
	table, lead, _w0, _steps = SP.reference(pc.ec0, cell, t, laps)
	ec, _ = TK.track_ec(pc.ec0, cell, t, laps, TK.run_att_ref(pc.ec0))
	law = (float(getattr(ec, "pos_omega_n", 1.0)), float(getattr(ec, "pos_zeta", 1.0)), float(ec.pos_max_tilt_rad))
	return pc, cuts, table, lead, law, float(pc.ec0.dt)


def _unit_episodes(dump, fails, u):
	"""Up to 32 failed episodes of unit u, topped up with survivors (at most 8, 32 in all)."""
	fl = sorted(fails[u])[:MAX_FAILS_PER_UNIT]
	room = max(0, min(MAX_SURVIVORS_PER_UNIT, MAX_FAILS_PER_UNIT - len(fl)))
	return fl + [e["ep"] for e in dump if e["unit"] == u and not e["crashed"]][:room]


def _trace_unit(k, cell, t, laps, dump, u, eps):
	tr, sink = TP.traced(k, cell, t, laps, None, u, eps)
	bad = TP.mismatches(dump, u, eps, sink)
	if bad:
		sys.exit(f"GATE FAIL u{u} eps {bad}")
	return tr


def run(k, cell, t, laps, only_units, out_dir):
	print(SS.resolve(TK.data_dir(), k, cell, t, None), flush=True)
	dump, fails = _failures(k, cell, t)
	pc, cuts, table, lead, law, dt = _context(k, cell, t, laps)
	print(f"[onset] {k} fails {sum(map(len, fails.values()))} units {len(fails)} lead {lead} wn {law[0]} zeta {law[1]} "
	      f"mt {law[2]:.3f} dt {dt}", flush=True)
	units = sorted(fails)[:only_units] if only_units else sorted(fails)
	res = []
	for u in units:
		t0, eps = time.time(), _unit_episodes(dump, fails, u)
		tr = _trace_unit(k, cell, t, laps, dump, u, eps)
		res.extend(dict(analyse(tr[tr[:, TP.C_EP] == ep], table, lead, dt, cuts, law), unit=u, ep=ep) for ep in eps)
		del tr
		print(f"[onset] u{u} {len(eps)} eps gate ok {time.time() - t0:.1f}s", flush=True)
	return _write(out_dir, k, pc, law, lead, res)


def _write(out_dir, k, pc, law, lead, res):
	os.makedirs(out_dir, exist_ok=True)
	out = out_path(out_dir, k)
	ry.dump(dict(controller=k, tag=pc.tag, wn=law[0], zeta=law[1], mt=law[2], lead=lead, episodes=res), out)
	print(f"[onset] -> {out}")
	return out


def _key(a) -> str:
	if a.key:
		return a.key
	if not a.arm or a.seed is None:
		sys.exit("[onset] pass --key <arm>_sN, or --arm <arm> --seed N")
	return f"{a.arm}_s{a.seed}"


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--key", help="controller key incl. seed, e.g. l2bnmp_mocap_trpl2h5otb10_s2")
	ap.add_argument("--arm", help="registry arm, e.g. l2bnmp_mocap_trpl2h5otb10az (with --seed)")
	ap.add_argument("--seed", type=int)
	ap.add_argument("--cell", default="all")
	ap.add_argument("--T", type=float, default=3.5)
	ap.add_argument("--laps", type=float, default=4.0)
	ap.add_argument("--units", type=int, default=0, help="only the first N failing units (0 = all)")
	ap.add_argument("--out-dir", default=default_out_dir())
	a = ap.parse_args()
	run(_key(a), a.cell, a.T, a.laps, a.units, a.out_dir)


if __name__ == "__main__":
	main()
