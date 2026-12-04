"""CTRL-83/89 (ABI 70): every joint stress cell and its scoring/gates.py gate read ONE source.

For each joint cell, the stressed config's scorer kwargs (EpisodeConfig.stress_kwargs, what both
the WNN and the rival scorers receive) must carry EXACTLY the inertia / latency levels
cells.jitter_levels(cell) declares (the dict gates.gate_jitter checks), and the per-episode
lag range cells.CELL_LAG_RANGE[cell]. Pins the per-cell policy (Luiz 28/11): the golden `all`
carries inertia 0.20 + latency (8, 12) ms; `allz90` its Zhang-derived levels; `all_v1` / `all_a69`
none. Needs the ABI-70 controller wheel on PYTHONPATH.

Run: PYTHONPATH=<abi70 wheel dir>:src python tests/controller_ctrl83_cells.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from wnn.control_bench.scoring import stress_cells as C  # noqa: E402

WANT_JITTER = {
	"all": {"inertia_jitter": 0.20, "control_latency_ms": (8.0, 12.0)},
	"all_a70": {"inertia_jitter": 0.20, "control_latency_ms": (8.0, 12.0)},
	"allz90": {"inertia_jitter": 0.44, "control_latency_ms": (6.4, 14.4)},
	"all_v1": {},
	"all_a69": {},
}


def _nominal_ec():
	from wnn.control.training import EpisodeConfig, DisturbanceConfig
	return EpisodeConfig(translation=True, disturbance=DisturbanceConfig.preset("L4C", seed=911), motor_lag_s=0.20)


def _joint_cells():
	return [c[0] for c in C.CELLS if c[1] == "joint"]


def test_policy_pinned():
	assert sorted(_joint_cells()) == sorted(WANT_JITTER), _joint_cells()
	assert sorted(C.CELL_LEVELS) == sorted(WANT_JITTER)
	for cell, want in WANT_JITTER.items():
		assert C.jitter_levels(cell) == want, (cell, C.jitter_levels(cell))
	print(f"✓ per-cell inertia/latency policy: {WANT_JITTER}")


def test_cell_matches_gate():
	ec0 = _nominal_ec()
	for cell in _joint_cells():
		kw = C.apply(cell, ec0).stress_kwargs()
		want = C.jitter_levels(cell)
		for k in ("inertia_jitter", "control_latency_ms"):
			got = kw.get(k)
			if k in want:
				assert got is not None and np.allclose(got, want[k]), (cell, k, got, want[k])
			else:
				assert got is None or not np.any(np.asarray(got, dtype=float) != 0.0), (cell, k, got)
		assert np.allclose(kw["train_motor_lag_range"], C.CELL_LAG_RANGE[cell]), (cell, kw["train_motor_lag_range"])
		print(f"✓ {cell:8s} stress_kwargs == gate: jitter {want or 'none'}, lag {C.CELL_LAG_RANGE[cell]}")


# Amendment 5 (Luiz 28/11): the floored cells, their floor, and the loss-only wear range (per-motor factor <= 1).
WANT_FLOOR = {"all": 1.44, "allz90": 1.44, "all_a70": None, "all_a69": None, "all_v1": None, "nom": None}


def test_floor_and_loss_only_wear():
	for cell, want in WANT_FLOOR.items():
		assert C.floor_of(cell) == want, (cell, C.floor_of(cell))
	ec0 = _nominal_ec()
	for cell in ("all", "allz90"):
		d = C.apply(cell, ec0).disturbance
		lo, hi = C.CELL_LEVELS[cell]["wear_range"]
		b, m = d.motor_asym[0], d.motor_asym_mag
		assert np.isclose(b * (1 - m), lo) and np.isclose(b * (1 + m), hi) and hi <= 1.0, (cell, b, m)
	print(f"✓ floors {WANT_FLOOR}; `all` / `allz90` wear factor <= 1.00 (loss only)")


def test_floor_selection():
	"""floor_args: accepted slots < n keep their episode, rejected ones take the next accepted pool episode >= n,
	every per-episode argument moves together, every selected episode clears the floor, and an unknown
	pool-length argument is refused."""
	rng = np.random.default_rng(7)
	pool, n, k, g = 40, 10, 0.2, 9.81
	mass = list(rng.uniform(0.025, 0.055, pool))
	named = dict(init_qs=list(range(4 * pool)), init_omegas=list(range(3 * pool)), s1_mass=mass,
	             **{f: list(range(pool)) for f in ("s1_init_z", "s1_init_vz", "s1_collective_frac", "s2_init_x", "s2_init_y")},
	             dist_motor_asym=[0.7, 0.9, 1.0, 0.8], af_k_thrust=k, af_gravity=g, af_pid_att=list(range(12)))
	out, kept = C.floor_args(named, "rival", 1.44, n)
	tw = C.tw_equal_thrust(named["dist_motor_asym"], mass, k, g)
	idx = [int(i) for i in out["s1_init_z"]]
	assert len(idx) == n and kept == int((tw[:n] >= 1.44).sum())
	assert all(idx[i] == i for i in range(n) if tw[i] >= 1.44)
	assert [j for j in idx if j >= n] == [j for j in range(n, pool) if tw[j] >= 1.44][:n - kept]
	assert out["init_qs"] == [4 * j + t for j in idx for t in range(4)] and (tw[idx] >= 1.44).all()
	try:
		C.floor_args({**named, "s3_new": list(range(pool))}, "rival", 1.44, n)
		raise AssertionError("an unselected per-episode argument was accepted")
	except SystemExit:
		pass
	print(f"✓ floor selection: {kept}/{n} kept in place, {n - kept} resampled from the pool tail, unknown arg refused")


def test_nominal_carries_none():
	kw = C.apply("nom", _nominal_ec()).stress_kwargs()
	assert "inertia_jitter" not in kw and "control_latency_ms" not in kw, kw
	print("✓ nom: no inertia / latency kwargs (byte-identical call)")


if __name__ == "__main__":
	test_policy_pinned()
	test_cell_matches_gate()
	test_floor_and_loss_only_wear()
	test_floor_selection()
	test_nominal_carries_none()
