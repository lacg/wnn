"""WNN-11 P1b: the published student's own training records (features + teacher label per decision step) per regime.

The ONE Rust path is ram_controller.sample_student_records (ABI 87, controller/student_records.rs): the ABI-49 student
sampler's flight (the DAgger trainer's rollout, the run's training plant, the student flying, cells never written) with
the bank-space label [T, p, q, r] the trainer would write. The figure is pinned per period exactly as
probes/student_obs.py pins it (T fixed, ramp starts, no rotation, the TEST length ramp + laps * T); 'hold' = hover.
Rows from an episode's first observed |(e_x, e_y)| > crash_m on are dropped, and the ramp rows.

CPU only. Run with nice -n 15.
"""
from __future__ import annotations

import numpy as np

from wnn.control_bench.probes import student_obs as SO
from wnn.control_bench.scoring import track as TK


def regime_ec(pc, t, laps):
	"""(EpisodeConfig, physical steps) of one regime: figure period t (s) or hover (t None)."""
	return SO.pinned_hold_ec(pc.ec0, SO.HOLD_S) if t is None else SO.pinned_ec(pc.ec0, t, laps)


def sample(pc, t, laps, n_eps, seed):
	"""(features [rows, nf], labels [rows, 4], episode [rows]) of the published student on one regime."""
	from wnn.control import _accel as ra
	from wnn.control.evaluator import build_controller, controller_genome_from_arch, reference_packed_config
	ec, steps = regime_ec(pc, t, laps)
	g = controller_genome_from_arch(pc.genome, pc.spec, list(pc.thr))
	f, y, ep = ra.sample_student_records(build_controller(g), reference_packed_config(ec), int(n_eps), int(seed))
	return np.asarray(f), np.asarray(y), np.asarray(ep), steps


def ramp_rows(t, episode, steps, dt):
	"""Decision rows of the 1 s ramp (0 for hover): RAMP_S over the decision period of a full-length episode."""
	if t is None:
		return 0
	full = np.bincount(episode).max()
	return int(round(TK.RAMP_S / (steps * dt / full)))


def keep_rows(features, episode, names, ramp):
	"""Per-row keep flags: drop each episode's first `ramp` rows and every row from its first observed |e| > CRASH_M."""
	keep = np.ones(len(episode), dtype=bool)
	if "e_x" not in names:
		return keep
	e = np.hypot(features[:, names.index("e_x")], features[:, names.index("e_y")])
	for ep in np.unique(episode):
		rows = np.flatnonzero(episode == ep)
		keep[rows] = (np.arange(len(rows)) >= ramp) & ~(np.cumsum(e[rows] > TK.CRASH_M) > 0)
	return keep
