"""CTRL-154 P2: decompose the HOLD attitude error of traced episodes (probes/hold_gap_trace.py) into bias / low-frequency
/ 1-10 Hz / jitter parts, per controller, and the student-minus-teacher gap per part. ANALYSIS of traces only (no
controller logic is re-run; the G5 reference is recomputed from the traced TRUE position / velocity and checked against
the scorer's own per-step error, col 35, at the read's omega).

Steady window = the scorer tail (k - 1 >= ceil(0.8 steps)). Per episode, the (roll, pitch) deviation d = true - ref(omega) splits as
  bias = |mean d|, lowf = rms of the 1 s moving average of (d - bias) (< ~1 Hz),
  mid = rms of (0.1 s avg - 1 s avg) (~1-10 Hz), jit = rms of the rest (> ~10 Hz); bias^2+lowf^2+mid^2+jit^2 ~ rms^2.
Plus the roll / pitch split of mid, the peak frequency and 1-5 Hz power share of the window deviation, the in-flight roll
loop phasors at the dominant 1-6 Hz line (roll_loop: command gain / lag vs the deviation, rate / command), the held CTBR
p / q setpoint sd, and the scorer's err over t<2 / 2-8 / window. Not-stable episodes (col 36) are excluded.

  python -m wnn.control_bench.probes.hold_gap_decomp --src LABEL=GLOB[@KEYPREFIX] ... [--pair STUDENT:TEACHER ...]
          [--omega 1 --omega 2] --out <file.yaml>
"""
import argparse
import glob
import math

import numpy as np

from wnn.control._accel import require_accel
from wnn.io import research_yaml as ry

G, ZETA, MAX_TILT = 9.81, 1.0, 0.5236   # PositionLoop::tilt_ref constants (position_loop.rs)
C_EP, C_K, C_T, C_X, C_Y, C_VX, C_VY = 1, 2, 3, 4, 5, 7, 8
C_SPP, C_SPQ, C_Q, C_ROLL, C_PITCH, C_ERR, C_NOTSTABLE = 17, 18, slice(24, 28), 28, 29, 35, 36
PARTS = ("bias", "lowf", "mid", "jit")
MEDIAN_KEYS = ("lc_hz", "k_ctrl", "lag_ctrl_deg", "k_plant", "lag_plant_deg")   # per-episode phasor reads: median


def qmul(a, b):
	w1, x1, y1, z1 = a.T
	w2, x2, y2, z2 = b.T
	return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
	                 w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


def rp_quat(roll, pitch):
	cr, sr, cp, sp = np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2)
	return np.stack([cr * cp, sr * cp, cr * sp, -sr * sp], 1)


def geodesic(qr, q):
	c = qr.copy()
	c[:, 1:] *= -1
	d = qmul(c, q)
	return 2 * np.arctan2(np.linalg.norm(d[:, 1:], axis=1), np.abs(d[:, 0]))


def ref_tilt(r, omega):
	"""Hold reference (roll, pitch) from the TRUE state, e = -p (the hold target is the origin). The SIMPLE law: the
	scorer's own when these traces were flown (since ABI 117 it scores hold with "exact")."""
	ex, ey, vx, vy = -r[:, C_X], -r[:, C_Y], r[:, C_VX], r[:, C_VY]
	ax, ay = omega * omega * ex - 2 * ZETA * omega * vx, omega * omega * ey - 2 * ZETA * omega * vy
	return np.stack(require_accel().ideal_tilt("simple", ax.tolist(), ay.tolist(), G, MAX_TILT), 1)


def movavg(x, n):
	k = np.ones(n) / n
	pad = lambda c: np.pad(c, (n // 2, n - 1 - n // 2), mode="edge")  # noqa: E731
	return np.stack([np.convolve(pad(x[:, i]), k, "valid") for i in range(x.shape[1])], 1)


def bands(d, dt):
	"""rms parts of a (n, 2) deviation: bias, lowf, mid, jit (+ the mid per axis)."""
	bias = d.mean(0)
	x = d - bias
	lp1, lp01 = movavg(x, max(int(round(1.0 / dt)), 1)), movavg(x, max(int(round(0.1 / dt)), 1))
	mid = lp01 - lp1
	rms = lambda a: float(np.sqrt((a ** 2).sum(1).mean()))  # noqa: E731
	return dict(rms=rms(d), bias=float(np.linalg.norm(bias)), lowf=rms(lp1), mid=rms(mid), jit=rms(x - lp01),
	            mid_roll=float(np.sqrt((mid[:, 0] ** 2).mean())), mid_pitch=float(np.sqrt((mid[:, 1] ** 2).mean())))


def spectrum(d, dt):
	"""Power of the detrended window deviation (both axes summed): (freqs, power)."""
	x = d - d.mean(0)
	return np.fft.rfftfreq(len(x), dt), (np.abs(np.fft.rfft(x, axis=0)) ** 2).sum(1)


def steady_window(r, steps):
	"""The scorer's tail k - 1 >= ceil(0.8 steps) (col 33 reads 1 on every row of this hold path)."""
	return (r[:, C_K] - 1) >= math.ceil(0.8 * steps - 1e-9)


def err_segments(r, win):
	t, e = r[:, C_T], np.degrees(r[:, C_ERR])
	return dict(err=float(e.mean()), err_t_lt2=float(e[t < 2.0].mean()), err_2_8=float(e[(t >= 2.0) & ~win].mean()),
	            steady=float(e[win].mean()))


def omega_parts(r, win, omega, dt):
	d = np.stack([r[win, C_ROLL], r[win, C_PITCH]], 1) - ref_tilt(r[win], omega)
	return {f"w{omega:g}_{k}": math.degrees(v) for k, v in bands(d, dt).items()}


def ref_check(r, omega):
	"""max |recomputed geodesic err - scorer col 35| (deg) at this omega (~0 at the read's omega)."""
	rt = ref_tilt(r, omega)
	return math.degrees(float(np.abs(geodesic(rp_quat(rt[:, 0], rt[:, 1]), r[:, C_Q]) - r[:, C_ERR]).max()))


LOOP_BAND_HZ = (1.5, 3.5)   # the students' limit-cycle band (P2): the transfer estimates are taken HERE for every row


def band_transfer(y, x, sel):
	"""Least-squares transfer y / x over the selected FFT bins (sum Y X* / sum |X|^2)."""
	return complex((y[sel] * np.conj(x[sel])).sum() / (np.abs(x[sel]) ** 2).sum())


def roll_loop(r, omega, dt):
	"""In-flight roll loop over t >= 2 s: the dominant 1-6 Hz line of the roll deviation (frequency, amplitude), and
	in the fixed LOOP_BAND_HZ the transfers command / deviation (gain, lag behind an ideal restoring law -K) and roll
	rate / command (the rate loop + motors + plant), so a teacher with no limit cycle is read in the same band."""
	m = r[:, C_T] >= 2.0
	dev = r[m, C_ROLL] - ref_tilt(r[m], omega)[:, 0]
	D = np.fft.rfft(dev - dev.mean())
	U = np.fft.rfft(r[m, C_SPP] - np.nanmean(r[m, C_SPP]))
	R = np.fft.rfft(np.gradient(r[m, C_ROLL], dt))
	f = np.fft.rfftfreq(int(m.sum()), dt)
	peak = (f >= 1.0) & (f <= 6.0)
	i = int(np.argmax(np.abs(D) * peak))
	sel = (f >= LOOP_BAND_HZ[0]) & (f <= LOOP_BAND_HZ[1])
	hc, hp = band_transfer(U, D, sel), band_transfer(R, U, sel)
	return dict(lc_hz=float(f[i]), lc_amp_deg=math.degrees(2 * abs(D[i]) / int(m.sum())), k_ctrl=abs(hc),
	            lag_ctrl_deg=-math.degrees(np.angle(-hc)), k_plant=abs(hp), lag_plant_deg=-math.degrees(np.angle(hp)))


def episode(r, omegas, dt, steps):
	win = steady_window(r, steps)
	o = err_segments(r, win)
	for w in omegas:
		o.update(omega_parts(r, win, w, dt))
	o["sd_sp_p"], o["sd_sp_q"] = (math.degrees(float(np.nanstd(r[win, c]))) for c in (C_SPP, C_SPQ))
	o.update(roll_loop(r, omegas[0], dt))
	o["ref_check_w1"] = ref_check(r, 1.0)
	return o, spectrum(np.stack([r[win, C_ROLL], r[win, C_PITCH]], 1) - ref_tilt(r[win], omegas[0]), dt)


def load_traces(spec):
	"""LABEL=GLOB[@KEYPREFIX] -> (label, [trace arrays])."""
	label, rest = spec.split("=", 1)
	path, _, prefix = rest.partition("@")
	out = []
	for f in sorted(glob.glob(path)):
		z = np.load(f)
		out += [z[k].astype(np.float64) for k in sorted(z.files) if (k.startswith(prefix) if prefix else k == "trace")]
	return label, out


def summarize(traces, omegas):
	eps, P, f = [], None, None
	for tr in traces:
		dt, steps = float(tr[1, C_T] - tr[0, C_T]), int(tr[:, C_K].max())
		for ep in np.unique(tr[:, C_EP]):
			r = tr[tr[:, C_EP] == ep]
			if r[0, C_NOTSTABLE] > 0:
				continue
			o, (f, p) = episode(r, omegas, dt, steps)
			eps.append(o)
			P = p if P is None else P + p
	m = {k: round(float(np.median([e[k] for e in eps]) if k in MEDIAN_KEYS else np.mean([e[k] for e in eps])), 4) for k in eps[0]}
	i = int(np.argmax(P[1:])) + 1
	m.update(episodes=len(eps), peak_hz=float(f[i]), share_1_5hz=round(float(P[(f >= 1) & (f < 5)].sum() / P[1:].sum()), 3),
	         share_1_10hz=round(float(P[(f >= 1) & (f < 10)].sum() / P[1:].sum()), 3))
	return m


def gap(s, t, omega):
	"""student - teacher per part, and each part's share of the squared-rms gap."""
	k = lambda p: f"w{omega:g}_{p}"  # noqa: E731
	d2 = {p: s[k(p)] ** 2 - t[k(p)] ** 2 for p in PARTS}
	tot = sum(d2.values())
	return dict(rms_student=s[k("rms")], rms_teacher=t[k("rms")], err_gap=round(s["err"] - t["err"], 4),
	            steady_gap=round(s["steady"] - t["steady"], 4),
	            **{f"{p}_gap": round(s[k(p)] - t[k(p)], 4) for p in PARTS},
	            **{f"{p}_share_of_sq_gap": round(d2[p] / tot, 3) if tot > 0 else None for p in PARTS})


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--src", action="append", required=True)
	ap.add_argument("--pair", action="append", default=[])
	ap.add_argument("--omega", action="append", type=float, default=None)
	ap.add_argument("--out", required=True)
	o = ap.parse_args()
	omegas = o.omega or [1.0]
	res = {}
	for spec in o.src:
		label, traces = load_traces(spec)
		res[label] = summarize(traces, omegas)
		print(f"[C154] {label}: {len(traces)} traces", ry.dumps_line(res[label]), flush=True)
	gaps = {}
	for p in o.pair:
		s, t = p.split(":")
		gaps[p] = {f"w{w:g}": gap(res[s], res[t], w) for w in omegas}
	ry.dump(dict(story="CTRL-154", probe="P2 hold-gap decomposition", omegas=omegas, controllers=res, gaps=gaps), o.out)
	print(f"[C154] -> {o.out}")


if __name__ == "__main__":
	main()
