"""CTRL-154 P3: the roll loop shape of a published CTBR student vs its teacher's law, and the describing-function
prediction of the hold limit cycle. REPORT-ONLY; every student decision is the controller's own
(WnnController.decide_from_features: read-only, on a clone), nothing is re-derived in Python.

1. Hover context: the student's own hover records (ram_controller.sample_student_records, probes/fsn_records.py, the
   training plant, student flying): the median feature vector of the rows after 2 s = the frozen context f0, and the
   teacher's p label fitted on those rows, p* = a roll_err + b gyro_x + c (least squares; the teacher's local law).
2. Staircase: the output layer sees ONE frame (legacy output layer), so the p-bank decision depends on the CURRENT
   features only and is constant inside a thermometer bin: decide at every (roll_err bin, gyro_x bin) centre of f0.
   On a fresh controller the held p setpoint is the decision's delta (the accumulator starts at its anchor); flown,
   u_k = anchor + leak (u_{k-1} - anchor) + delta_k (delta control), DC gain 1 / (1 - leak).
3. Describing function: roll theta = A sin(wt) sampled at the decision rate, roll_err = s_e theta, gyro_x = d theta/dt
   (s_e = the sign that makes the teacher's law restoring), delta_k from the staircase (bin lookup = exact), through the
   leak accumulator; N(A, w) = first harmonic of u / theta. Plant P(jw) = e^{-jwL} / (jw (1 + jw tau)) (rate loop +
   motor lag as one lag tau, L = latency). Harmonic balance N P = 1 -> the predicted limit cycle (f, A); the teacher's
   linear law gives its phase margin instead.

  python -m wnn.control_bench.probes.loop_shape <controller> [--eps 8] [--tau 0.05] [--latency 0.010] --out <yaml>
"""
import argparse
import cmath
import math

import numpy as np

from wnn.control_bench.probes import fsn_records as FR
from wnn.io import research_yaml as ry

P_BANK = 1
HOVER_AFTER_S = 2.0
AMPS_DEG = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
FREQS_HZ = tuple(np.round(np.arange(0.5, 12.01, 0.1), 2))


def controller_of(pc):
	from wnn.control.evaluator import build_controller, controller_genome_from_arch
	return build_controller(controller_genome_from_arch(pc.genome, pc.spec, list(pc.thr)))


def hover_rows(pc, n_eps, seed):
	f, y, ep, steps = FR.sample(pc, None, None, n_eps, seed)
	per_ep = np.bincount(ep).max()
	k = np.concatenate([np.arange((ep == e).sum()) for e in np.unique(ep)])
	keep = k >= int(round(HOVER_AFTER_S / (steps * float(pc.ec0.dt) / per_ep)))
	return f[keep], y[keep], float(steps * float(pc.ec0.dt) / per_ep)


def teacher_law(f, y, ir, ig):
	X = np.stack([f[:, ir], f[:, ig], np.ones(len(f))], 1)
	coef, res, _, _ = np.linalg.lstsq(X, y[:, P_BANK], rcond=None)
	r2 = 1.0 - float(((X @ coef - y[:, P_BANK]) ** 2).sum() / ((y[:, P_BANK] - y[:, P_BANK].mean()) ** 2).sum())
	return dict(a=float(coef[0]), b=float(coef[1]), c=float(coef[2]), r2=r2)


def bin_centres(cuts, span):
	"""One representative value per thermometer bin (outer bins at +/- span past the last cut)."""
	c = np.asarray(cuts, dtype=float)
	edges = np.concatenate([[c[0] - span], c, [c[-1] + span]])
	return (edges[:-1] + edges[1:]) / 2.0


def decide_p(ctl, f0, ir, ig, roll_err, gyro_x, gyro0):
	f = np.array(f0, dtype=np.float32)
	f[ir], f[ig] = roll_err, gyro_x
	_, _, sp, _ = ctl.decide_from_features(f.tolist(), [float(gyro_x), float(gyro0[1]), float(gyro0[2])], None)
	return float(sp[P_BANK])


def staircase(ctl, f0, ir, ig, cuts_r, cuts_g, gyro0):
	cr, cg = bin_centres(cuts_r, 0.05), bin_centres(cuts_g, 0.5)
	M = np.array([[decide_p(ctl, f0, ir, ig, r, g, gyro0) for g in cg] for r in cr])
	return cr, cg, M


def lookup(cuts, x):
	return np.searchsorted(np.asarray(cuts, dtype=float), x, side="right")


def first_harmonic(u, theta, w, dt):
	t = np.arange(len(u)) * dt
	e = np.exp(-1j * w * t)
	return complex((u * e).sum() / (theta * e).sum())


def df_student(M, cuts_r, cuts_g, s_e, leak, amp, f_hz, dt):
	w, n = 2 * math.pi * f_hz, int(round(6.0 / f_hz / dt))
	t = np.arange(n) * dt
	th, dth = amp * np.sin(w * t), amp * w * np.cos(w * t)
	delta = M[lookup(cuts_r, s_e * th), lookup(cuts_g, dth)]
	u = np.zeros(n)
	for k in range(1, n):
		u[k] = leak * u[k - 1] + delta[k]
	h = n // 3
	return first_harmonic(u[h:], th[h:], w, dt)


def df_teacher(law, s_e, w):
	return complex(law["a"] * s_e + law["b"] * 1j * w)


def plant(w, tau, lat):
	return cmath.exp(-1j * w * lat) / (1j * w * (1 + 1j * w * tau))


def balance(Ns, tau, lat):
	"""Per amplitude: the frequency where arg(N P) crosses 0 (mod 2 pi) and |N P| there; the limit cycle sits where
	|N P| crosses 1 along A."""
	out = []
	for amp, row in Ns.items():
		g = [n * plant(2 * math.pi * f, tau, lat) for f, n in zip(FREQS_HZ, row)]
		ph = np.unwrap(np.angle(g))
		idx = [i for i in range(1, len(ph)) if math.floor(ph[i - 1] / (2 * math.pi)) != math.floor(ph[i] / (2 * math.pi))]
		i = idx[0] if idx else None
		out.append(dict(amp_deg=amp, f_cross_hz=None if i is None else float(FREQS_HZ[i]), loop_gain_at_cross=None if i is None else float(abs(g[i]))))
	return out


def teacher_margin(law, s_e, tau, lat):
	"""Gain crossover |N P| = 1 of the teacher's linear law; phase margin = |arg(N P)| there (oscillation at arg 0)."""
	g = [df_teacher(law, s_e, 2 * math.pi * f) * plant(2 * math.pi * f, tau, lat) for f in FREQS_HZ]
	i = int(np.argmin(np.abs(np.abs(g) - 1.0)))
	return dict(f_gain_cross_hz=float(FREQS_HZ[i]), phase_margin_deg=round(abs(math.degrees(cmath.phase(g[i]))), 1))


def run(o):
	from wnn.control.feature_layout import feature_names
	from wnn.control_bench.probes.sat_probe import all_cuts
	from wnn.control_bench.scoring.published import load_published
	pc = load_published(o.controller)
	names, cuts = feature_names(pc.spec), all_cuts(pc)
	ir, ig = names.index("roll_err"), names.index("gyro_x")
	f, y, dt = hover_rows(pc, o.eps, o.seed)
	f0 = np.median(f, 0)
	law = teacher_law(f, y, ir, ig)
	s_e = -1.0 if law["a"] * law["b"] > 0 else 1.0   # restoring: d p / d theta has the sign of d p / d gyro
	ctl = controller_of(pc)
	cr, cg, M = staircase(ctl, f0, ir, ig, cuts["roll_err"], cuts["gyro_x"], [f0[ig], f0[names.index("gyro_y")], f0[names.index("gyro_z")]])
	leak = float(pc.spec.delta_leak)
	Ns = {a: [df_student(M, cuts["roll_err"], cuts["gyro_x"], s_e, leak, math.radians(a), fz, dt) for fz in FREQS_HZ] for a in AMPS_DEG}
	return dict(story="CTRL-154", probe="P3 loop shape", controller=o.controller, decision_dt=dt, leak=leak, s_e=s_e,
	            tau=o.tau, latency=o.latency, hover_rows=int(len(f)), teacher_law=law,
	            roll_err_bins_deg=np.round(np.degrees(cr), 3).tolist(), gyro_x_bins_rad_s=np.round(cg, 4).tolist(),
	            p_delta_staircase=np.round(M, 4).tolist(),
	            df_gain_phase={a: {f"{fz:g}": [round(abs(n), 4), round(math.degrees(cmath.phase(n)), 1)] for fz, n in zip(FREQS_HZ, Ns[a]) if fz in (1.0, 2.0, 2.5, 3.0, 5.0)} for a in AMPS_DEG},
	            teacher_df={f"{fz:g}": [round(abs(df_teacher(law, s_e, 2 * math.pi * fz)), 4), round(math.degrees(cmath.phase(df_teacher(law, s_e, 2 * math.pi * fz))), 1)] for fz in (1.0, 2.0, 2.5, 3.0, 5.0)},
	            balance=balance(Ns, o.tau, o.latency), teacher_margin=teacher_margin(law, s_e, o.tau, o.latency))


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("controller")
	ap.add_argument("--eps", type=int, default=8)
	ap.add_argument("--seed", type=int, default=154)
	ap.add_argument("--tau", type=float, default=0.05)
	ap.add_argument("--latency", type=float, default=0.010)
	ap.add_argument("--out", required=True)
	o = ap.parse_args()
	res = run(o)
	print(f"[C154] -> {ry.dump(res, o.out)}")
	print(ry.dumps_line(dict(teacher_law=res["teacher_law"], teacher_margin=res["teacher_margin"])))
	for b in res["balance"]:
		print(ry.dumps_line(b))


if __name__ == "__main__":
	main()
