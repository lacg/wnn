"""CTRL-222: the split of an error signal into parts whose mean squares ADD UP exactly (docs/ctrl222_error_split.md). Arithmetic on trace rows only, no controller logic.

Per flight and axis, over a window of whole laps (figure-8) or a stretch of the hold:
  standing   the mean
  size       the error in phase with the reference, at the axis' own harmonic (world x: the lap, world y: twice the lap)
  late       the error a quarter turn from it, same harmonic
  shape      harmonics 1 to HARMONICS of the lap that are not the axis' own (what leaks from the other axis, or a bent figure)
  slow       the rest below CUT_HZ
  fast       the rest above CUT_HZ
On the hold there is no path: size = late = shape = 0. Slow and fast are cut in the cosine transform of the rest, which does not ring at the window's ends.
CUT_HZ = 1: the position loops (1 to 4 rad/s) and the paths' own harmonics lie below it, the attitude loop and its 1.5 to 3.5 Hz limit cycle (CTRL-154) above.
"""
import numpy as np
from scipy.fft import dct

PARTS = ("standing", "size", "late", "shape", "slow", "fast")
HARMONICS, CUT_HZ = 6, 1.0
OWN = (1, 2, None)   # the reference's harmonic on world x, y, z


def harmonics(t, x, period: float) -> tuple:
	"""(mean, complex amplitudes C_1..C_HARMONICS of x ~ mean + Re sum C_h exp(i h w t), what they leave); x = (samples, axes)."""
	w = 2 * np.pi / period
	basis = np.column_stack([np.ones_like(t)] + [f(h * w * t) for h in range(1, HARMONICS + 1) for f in (np.cos, np.sin)])
	k, *_ = np.linalg.lstsq(basis, x, rcond=None)
	return k[0], k[1::2] - 1j * k[2::2], x - basis @ k


def slow_fast(x, dt: float, cut_hz: float) -> tuple:
	"""Mean square of x (samples, axes; zero mean) below and above the cut."""
	power = dct(x, axis=0, norm="ortho") ** 2 / len(x)
	below = np.arange(len(x)) / (2 * len(x) * dt) < cut_hz
	return power[below].sum(0), power[~below].sum(0)


def split(t, e, ref, period: "float | None", cut_hz: float = CUT_HZ) -> dict:
	"""One flight: e and ref (samples, 3). -> ms (6 parts, 3 axes; its column sums are the mean square of e), mean (3), ratio (2, complex: C_e / C_ref of x and y)."""
	ms, dt, ratio = np.zeros((len(PARTS), 3)), float(t[1] - t[0]), np.full(2, np.nan, complex)
	if period is None:
		mean, rest = e.mean(0), e - e.mean(0)
	else:
		mean, c, rest = harmonics(t, e, period)
		_, r, _ = harmonics(t, ref, period)
		power = np.abs(c) ** 2 / 2
		for axis, h in enumerate(OWN):
			ms[3, axis] = power[:, axis].sum() - (power[h - 1, axis] if h else 0.0)
			if h:
				ratio[axis] = c[h - 1, axis] / r[h - 1, axis]
				scale = abs(r[h - 1, axis]) ** 2 / 2
				ms[1, axis], ms[2, axis] = ratio[axis].real ** 2 * scale, ratio[axis].imag ** 2 * scale
	ms[0] = mean ** 2
	ms[4], ms[5] = slow_fast(rest, dt, cut_hz)
	return dict(ms=ms, mean=mean, ratio=ratio)


def gain_lag(ratio, period: float) -> tuple:
	"""C_e / C_ref -> (gain, lag in s) of the flown figure on x and y; e = reference - flown."""
	h = 1 - np.asarray(ratio)
	return np.abs(h), -np.angle(h) / (2 * np.pi) * period / np.array(OWN[:2])


def lean(axis_a, axis_b):
	"""The rotation vector (rad, world) that turns unit thrust axis a into b: its length is the angle between them."""
	c = np.cross(axis_a, axis_b)
	s = np.linalg.norm(c, axis=1, keepdims=True)
	angle = np.arctan2(s, (axis_a * axis_b).sum(1, keepdims=True))
	return np.where(s > 1e-12, c / np.maximum(s, 1e-12) * angle, 0.0)


def thrust_axis(q):
	"""World thrust axis of attitude quaternions (w, x, y, z)."""
	w, x, y, z = q.T
	return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)


def path_axis(a, v, drag: float, g: float = 9.81):
	"""The thrust axis the path needs (scoring/path_attitude.py): its acceleration plus the rotor drag at its speed, both (samples, 2)."""
	need = np.column_stack([a + drag * v, np.full(len(a), g)])
	return need / np.linalg.norm(need, axis=1, keepdims=True)


__all__ = ["PARTS", "CUT_HZ", "OWN", "split", "gain_lag", "lean", "thrust_axis", "path_axis", "harmonics", "slow_fast"]
