"""CTRL-110 (controller ABI 84): the SimpleFlight rival's Python side.

  1. ELU + LayerNorm export: the fitter's exported head (payload shift/scale/params through a numpy twin of the Rust
     forward in mlp_head.rs — per hidden layer W, b, ELU, then LayerNorm gamma/beta; linear out) equals the torch
     model, for a 3-hidden-layer head; the PPO actor exports the same way.
  2. the action-change penalty: pairs are consecutive records of ONE rollout (never across rounds / folds), a
     positive lambda without rollout ids is refused, and the penalty measurably smooths the fitted outputs.
  3. RunningNorm: the parallel-Welford statistics equal numpy's on the concatenation; normalize is the Rust map.
  4. the GPU gate: busy / unreadable -> cpu; forced devices; a bad device string is refused.
  5. the TEST track-fail aggregation (tracking.summarize_sink, wnn.control_bench.tables.formatting.track_fail_pct).

Run: PYTHONPATH=src python tests/controller_ctrl110_sf.py   (CPU torch; no wheel needed)
"""

from __future__ import annotations

import numpy as np

from wnn.control.mlp_fitter import MlpFitConfig, MlpFitter

IN, OUT = 7, 4


def ref_forward(p, x: np.ndarray) -> np.ndarray:
	"""numpy twin of MlpHead::forward (mlp_head.rs) incl. CTRL-110 ELU + LayerNorm, float64, unclamped."""
	z = (x.astype(np.float64) - p.shift) * p.scale
	ln = p.activation.endswith("+ln")
	act = p.activation[:-3] if ln else p.activation
	widths, off = (p.in_dim, *p.hidden, p.out_dim), 0
	for li, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
		w = p.params[off:off + a * b].reshape(b, a).astype(np.float64)
		off += a * b
		z = z @ w.T + p.params[off:off + b]
		off += b
		if li < len(widths) - 2:
			z = np.where(z > 0, z, np.expm1(np.minimum(z, 0))) if act == "elu" else np.maximum(z, 0.0)
			if ln:
				mu = z.mean(axis=1, keepdims=True)
				var = ((z - mu) ** 2).mean(axis=1, keepdims=True)
				z = (z - mu) / np.sqrt(var + 1e-5) * p.params[off:off + b] + p.params[off + b:off + 2 * b]
				off += 2 * b
	assert off == p.params.size, "layout: not every parameter consumed"
	return z


def sf_fitter(smooth: float = 0.0, seed: int = 3) -> MlpFitter:
	cfg = MlpFitConfig(hidden=(16, 12, 8), activation="elu+ln", epochs=3, batch_size=64, seed=seed, device="cpu",
	                   obs="sf", smooth_lambda=smooth)
	return MlpFitter(cfg, IN, OUT, 0.5)


def test_elu_ln_export_matches_torch():
	import torch
	rng = np.random.default_rng(1)
	f = sf_fitter()
	x = rng.normal(size=(300, IN)).astype(np.float32)
	y = rng.uniform(0, 1, size=(300, OUT)).astype(np.float32)
	f(x.ravel(), y.ravel(), 300, IN, OUT, 0, np.repeat(np.arange(10, dtype=np.uint32), 30))
	p = f.payload()
	assert p.obs == "sf" and p.activation == "elu+ln" and p.params.size == 7 * 16 + 16 + 16 * 12 + 12 + 12 * 8 + 8 + 8 * 4 + 4 + 2 * (16 + 12 + 8)
	xs = rng.normal(size=(40, IN)).astype(np.float32)
	with torch.no_grad():
		want = f.model(torch.from_numpy((xs - p.shift) * p.scale)).numpy()
	got = ref_forward(p, xs)
	assert np.allclose(got, want, atol=2e-5), np.abs(got - want).max()
	print(f"elu+ln export: max |numpy layout - torch| = {np.abs(got - want).max():.2e}")


def test_smoothness_pairs_and_refusal():
	f = sf_fitter(smooth=0.4)
	rng = np.random.default_rng(2)
	x = rng.normal(size=(9, IN)).astype(np.float32)
	y = rng.uniform(0, 1, size=(9, OUT)).astype(np.float32)
	try:
		f(x.ravel(), y.ravel(), 9, IN, OUT, 0)
		raise AssertionError("smooth_lambda > 0 without rollout ids must be refused")
	except ValueError:
		pass
	f(x.ravel(), y.ravel(), 9, IN, OUT, 0, np.array([5, 5, 5, 6, 6, 9, 9, 9, 9], dtype=np.uint32))
	# round 2 reuses rollout id 9 (ids are per fold): it must NOT pair with round 1's last record
	f(x[:3].ravel(), y[:3].ravel(), 3, IN, OUT, 1, np.array([9, 9, 2], dtype=np.uint32))
	seg = f._seg[0]
	assert seg.tolist() == [0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 4], seg.tolist()
	assert MlpFitter.smooth_pairs(seg).tolist() == [0, 1, 3, 5, 6, 7, 9]
	print("smoothness pairs: consecutive records of one rollout only; ids relabelled per arrival")


def _roughness(f, x) -> float:
	import torch
	with torch.no_grad():
		o = f.model(torch.from_numpy((x - f.shift) * f.scale)).numpy()
	return float(np.mean(np.sum(np.diff(o, axis=0) ** 2, axis=1)))


def test_smoothness_penalty_smooths():
	rng = np.random.default_rng(4)
	n = 2000
	t = np.linspace(0, 20, n, dtype=np.float32)
	x = np.stack([np.sin(t * (k + 1) * 0.3) for k in range(IN)], axis=1).astype(np.float32)
	y = (0.5 + 0.2 * np.sin(t)[:, None] + rng.normal(0, 0.15, size=(n, OUT))).astype(np.float32)   # noisy labels
	seg = (np.arange(n) // 200).astype(np.uint32)
	rough = {}
	for lam in (0.0, 0.4):
		f = sf_fitter(smooth=lam, seed=7)
		f.cfg.epochs = 30
		f(x.ravel(), y.ravel(), n, IN, OUT, 0, seg)
		rough[lam] = _roughness(f, x)
	assert rough[0.4] < rough[0.0], rough
	print(f"action-change penalty: mean |dy|^2 lambda 0 {rough[0.0]:.2e} -> lambda 0.4 {rough[0.4]:.2e}")


def test_running_norm():
	from wnn.control.running_norm import RunningNorm, STD_FLOOR
	rng = np.random.default_rng(5)
	parts = [rng.normal(3.0, 2.0, size=(k, 3)) for k in (1, 7, 50, 3)]
	parts[0][:, 2] = parts[1][:, 2] = parts[2][:, 2] = parts[3][:, 2] = 1.5   # constant column
	rn = RunningNorm(3)
	for p in parts:
		rn.update(p)
	allx = np.concatenate(parts)
	assert np.allclose(rn.mean, allx.mean(0)) and np.allclose(rn.std(), allx.std(0))
	shift, scale = rn.shift_scale_f32()
	assert scale[2] == np.float32(1.0 / STD_FLOOR)
	z = rn.normalize(allx)
	assert np.array_equal(z, (allx.astype(np.float32) - shift) * scale)
	print("running norm: Welford == numpy; normalize == the Rust map")


def test_ppo_actor_exports_in_rust_order():
	import torch
	from wnn.control.mlp_payload import MlpPayload
	from wnn.control.ppo_policy import SfActorCritic
	net = SfActorCritic(torch, IN, OUT, (16, 12, 8), "elu+ln", 0.5, -2.3)
	with torch.no_grad():
		for prm in net.actor.parameters():
			prm.add_(torch.randn_like(prm) * 0.3)
	p = MlpPayload(in_dim=IN, hidden=(16, 12, 8), activation="elu+ln", shift=np.zeros(IN), scale=np.ones(IN),
	               params=net.actor_params_rust_order(), out_dim=OUT, obs="sf")
	xs = np.random.default_rng(6).normal(size=(20, IN)).astype(np.float32)
	with torch.no_grad():
		want = net.actor(torch.from_numpy(xs)).numpy()
		v = net.value(torch.from_numpy(xs), torch.zeros(20))
	assert np.allclose(ref_forward(p, xs), want, atol=2e-5)
	assert v.shape == (20,)
	print("ppo actor: exported mean head == torch actor")


def test_gpu_gate():
	import torch
	from wnn.control import gpu_gate as G
	real = G.gpu_utilization
	try:
		G.gpu_utilization = lambda: 90.0
		assert G.pick_device(torch, "auto", 25.0)[0].type == "cpu"
		G.gpu_utilization = lambda: None
		assert G.pick_device(torch, "auto", 25.0)[0].type == "cpu", "unreadable = busy"
		G.gpu_utilization = lambda: 3.0
		want = "mps" if torch.backends.mps.is_available() else "cpu"
		assert G.pick_device(torch, "auto", 25.0)[0].type == want
	finally:
		G.gpu_utilization = real
	assert G.pick_device(torch, "cpu", 25.0)[0].type == "cpu"
	try:
		G.pick_device(torch, "cuda", 25.0)
		raise AssertionError("a bad device must be refused")
	except ValueError:
		pass
	print(f"gpu gate: busy/unreadable -> cpu; live utilisation now {real()}")


def test_track_fail_aggregation():
	"""track_fail = the sink's crash flags only (a non-crashed episode that never reached the window is a `fail`
	but NOT a track-fail); the table cell is '?' for a cache that predates the column."""
	import sys
	from wnn.control.tracking import summarize_sink
	from wnn.control_bench.tables.formatting import track_fail_pct
	ok, crashed, no_window = [1.0, 1.0, 1.0, 0.5, 0.0, -1.0, 4.0, 1.2], [0.0, 0.0, 0.0, 0.0, 1.0, 37.0, 0.0, 0.0], [0.0] * 8
	s = summarize_sink(ok + crashed + crashed + no_window)
	assert (s["episodes"], s["fails"], s["track_fail"]) == (4, 3, 2) and s["track_fail_pct"] == 50.0, s
	assert track_fail_pct(None, 3500) == "?" and track_fail_pct(7, 3500) == "0.20"
	print("track-fail aggregation: crash flags only; '?' for pre-column caches")


if __name__ == "__main__":
	test_elu_ln_export_matches_torch()
	test_smoothness_pairs_and_refusal()
	test_smoothness_penalty_smooths()
	test_running_norm()
	test_ppo_actor_exports_in_rust_order()
	test_gpu_gate()
	test_track_fail_aggregation()
	print("ok")
