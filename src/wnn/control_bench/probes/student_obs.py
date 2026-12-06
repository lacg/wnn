"""CTRL-116 #0 (b): the STUDENT's OWN observed input values in closed loop, per input row, vs its thermometer cuts.

The CPU scorer's ABI-79 trace carries the plant state, not the observation vector, so the ONE Rust path that returns
the controller's own feature values is the ABI-49 student sampler (ram_controller.sample_student_features via
evaluator.collect_student_feature_samples): the DAgger trainer's rollout with the STUDENT flying (expert_drives off,
explore 0), its compute_features output sampled — byte-for-byte what step() thermometer-encodes. Its plant is the
run's TRAINING plant (reference_packed_config of the nominal run config: L4C weather, per-episode wear, mass, the
mocap position sensor), NOT the stressed TEST 'all' cell, and its figure is the training draw, here pinned:
period T exactly (t_lo = t_hi = T), no hold episodes, every episode a ramp start, no rotation (x at ω, y at 2ω as the
TEST figure), the TEST length (ramp + laps·T). The trainer rollout does not stop at the 1 m tracking crash, so each
episode's samples are cut at the first row whose OBSERVED |(e_x, e_y)| exceeds crash_m (when rows split evenly per
episode), and the ramp rows are dropped.
"""
import dataclasses as dc

import numpy as np

from wnn.control_bench.scoring import track as TK

# CTRL-127 check (b): a hover sample is as long as the all-in hold episode (10 s).
HOLD_S = 10.0


def pinned_ec(ec0, t, laps):
	"""The run's nominal config flying ONE figure period T over the TEST length (see the module note)."""
	from wnn.control._accel import track_test_steps
	steps, _ = track_test_steps(float(t), float(laps), TK.RAMP_S, float(ec0.dt))
	tr = dc.replace(ec0.track, t_lo=float(t), t_hi=float(t), hold_frac=0.0, ramp_frac=1.0, rotate=False, t_dist="loguniform")
	return dc.replace(ec0, steps_per_episode=int(steps), track=tr), int(steps)


def pinned_hold_ec(ec0, seconds):
	"""CTRL-127 check (b): the run's nominal config HOVERING (the zero table: hold_frac 1) for `seconds`."""
	steps = int(round(float(seconds) / float(ec0.dt)))
	tr = dc.replace(ec0.track, hold_frac=1.0, ramp_frac=0.0, rotate=False, t_dist="loguniform")
	return dc.replace(ec0, steps_per_episode=steps, track=tr), steps


def sample(pc, t, laps, n_eps, seed):
	"""(features [n_feat, rows], rows per episode or None) of the published student flying the pinned figure,
	or hovering for HOLD_S when t is None."""
	from wnn.control.evaluator import collect_student_feature_samples, controller_genome_from_arch
	ec, steps = pinned_hold_ec(pc.ec0, HOLD_S) if t is None else pinned_ec(pc.ec0, t, laps)
	g = controller_genome_from_arch(pc.genome, pc.spec, list(pc.thr))
	cols = np.asarray(collect_student_feature_samples(g, ec, int(n_eps), int(seed)), dtype=np.float64)
	per = cols.shape[1] // int(n_eps) if cols.shape[1] % int(n_eps) == 0 else None
	return cols, per, steps


def keep_mask(cols, names, per, steps, dt, crash_m):
	"""Per-row keep flags: drop the ramp rows and every row from an episode's first observed |e| > crash_m on."""
	if per is None or "e_x" not in names:
		return np.ones(cols.shape[1], dtype=bool)
	e = np.hypot(cols[names.index("e_x")], cols[names.index("e_y")]).reshape(-1, per)
	gone = np.cumsum(e > crash_m, axis=1) > 0
	ramp = np.arange(per) < int(round(TK.RAMP_S / (steps * dt / per)))
	return (~gone & ~ramp[None, :]).reshape(-1)


def occupancy(x, cuts):
	"""Fraction of samples per thermometer bin: bin i = the number of cuts strictly below x (len(cuts) + 1 bins)."""
	x = np.asarray(x, dtype=float)
	if not len(x):
		return [float("nan")] * (len(cuts) + 1)
	b = np.searchsorted(np.asarray(cuts, dtype=float), x, side="left")
	return (np.bincount(b, minlength=len(cuts) + 1) / len(x)).tolist()


def past(x, cuts):
	"""Fraction of samples strictly outside [cuts[0], cuts[-1]] (the outermost cut, either side)."""
	x = np.asarray(x, dtype=float)
	return float(np.mean((x < cuts[0]) | (x > cuts[-1]))) if len(x) else float("nan")


def quantiles(x):
	"""CTRL-127 check (a): the row's spread — signed p1 / p50 / p99 and |x| p99 / p99.9 (the ladder's physical range)."""
	x = np.asarray(x, dtype=float)
	if not len(x):
		return {}
	q = np.quantile(x, [0.01, 0.5, 0.99])
	a = np.quantile(np.abs(x), [0.99, 0.999])
	return dict(p01=float(q[0]), p50=float(q[1]), p99=float(q[2]), abs_p99=float(a[0]), abs_p999=float(a[1]))
