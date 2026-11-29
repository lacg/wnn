"""CTRL-84 MlpFitter: the standardisation refit is function-preserving, and the best-checkpoint
restore mirrors the WNN's restore_cells (records after the best round dropped).

  1. refold algebra: W1' z' + b1' == W1 z + b1 for z = (x - mu) * s, z' = (x - mu') * s'.
  2. fitter refit: the EXPORTED head (payload shift/scale/params, through a numpy reference of the
     Rust forward in mlp_head.rs: per layer W[out][in] then b, ReLU on hidden, linear out) gives the
     same outputs before and after a refit that moves the stats; the torch model agrees with it.
  3. best_round = the Rust rule (first strict max from -inf; None when off), and end_fold restores
     the kept round's records / weights / stats.

Run: PYTHONPATH=src python tests/controller_ctrl84_mlp_fitter.py   (CPU torch; no wheel needed)
"""

from __future__ import annotations

import numpy as np

from wnn.control.mlp_fitter import MlpFitConfig, MlpFitter, refold_first_layer, robust_norm

IN, OUT = 6, 4


def ref_forward(p, x: np.ndarray) -> np.ndarray:
	"""numpy twin of MlpHead::forward (mlp_head.rs), float64."""
	z = (x.astype(np.float64) - p.shift) * p.scale
	widths, off = (p.in_dim, *p.hidden, p.out_dim), 0
	for li, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
		w = p.params[off:off + a * b].reshape(b, a).astype(np.float64)
		off += a * b
		z = z @ w.T + p.params[off:off + b]
		off += b
		if li < len(widths) - 2:
			z = np.maximum(z, 0.0)
	return z


def data(rng, n: int, loc: float, spread: float) -> tuple:
	x = rng.normal(loc, spread, size=(n, IN)).astype(np.float32)
	x[:, 2] = 3.0                                                     # a constant input (scale 0)
	return x, rng.uniform(0, 1, size=(n, OUT)).astype(np.float32)


def fitter() -> MlpFitter:
	return MlpFitter(MlpFitConfig(hidden=(16, 8), epochs=2, batch_size=64, seed=3, device="cpu"), IN, OUT, 0.5)


def test_refold_algebra():
	rng = np.random.default_rng(0)
	w, b = rng.normal(size=(5, IN)), rng.normal(size=5)
	mu0, s0 = rng.normal(size=IN), rng.uniform(0.1, 3, IN)
	mu1, s1 = rng.normal(size=IN), rng.uniform(0.1, 3, IN)
	s0[1] = 0.0                                                       # unreadable before, readable after
	w2, b2 = refold_first_layer(w, b, mu0, s0, mu1, s1)
	x = rng.normal(size=(50, IN))
	h0 = ((x - mu0) * s0) @ w.T + b
	h1 = ((x - mu1) * s1) @ w2.astype(np.float64).T + b2
	assert np.allclose(h0, h1, rtol=1e-5, atol=1e-5), np.abs(h0 - h1).max()
	print(f"refold algebra: max |dh| = {np.abs(h0 - h1).max():.2e}")


def test_fitter_refit_preserves_function():
	rng = np.random.default_rng(1)
	f = fitter()
	x0, y0 = data(rng, 400, 0.0, 1.0)
	f(x0.ravel(), y0.ravel(), 400, IN, OUT, 0)                        # first fit: stats from x0, trained
	x1, y1 = data(rng, 2000, 5.0, 40.0)                               # the stats will move a lot
	f._append(x1.ravel(), y1.ravel(), 2000)
	probe = np.vstack([x0[:50], x1[:50]])
	before, sh0, sc0 = ref_forward(f.payload(), probe), f.shift.copy(), f.scale.copy()
	f._refit_norm(f._feats[0])
	after = ref_forward(f.payload(), probe)
	torch_out = f.model(f.torch.from_numpy(((probe - f.shift) * f.scale).astype(np.float32))).detach().numpy()
	assert not np.allclose(sh0, f.shift) and not np.allclose(sc0, f.scale), "the refit must move the stats"
	assert f.scale[2] == 0.0, "a constant input keeps scale 0"
	d = np.abs(before - after).max() / max(np.abs(before).max(), 1.0)
	assert d < 1e-5, f"refit changed the exported head's outputs: rel {d:.2e}"
	assert np.allclose(torch_out, after, rtol=1e-4, atol=1e-5), "torch model != exported head"
	print(f"refit preserves the exported head: max rel |dy| = {d:.2e} (scale {np.round(sc0, 3)} -> {np.round(f.scale, 3)})")


def test_robust_norm_ignores_crash_tail():
	rng = np.random.default_rng(2)
	x = rng.normal(0, 1, size=(10000, IN))
	x[:400] *= 200                                                    # 4 % crash states, 200x larger
	sh, sc = robust_norm(x, np.zeros(IN, np.float32), np.ones(IN, np.float32))
	keep = [j for j in range(IN) if j != 2]
	assert np.all(np.abs(1 / sc[keep] - 1) < 0.25), 1 / sc
	print(f"robust scale with a 4 % x200 tail: width {np.round(1 / sc, 3)} vs std {np.round(x.std(0), 1)}")


def test_best_round_and_end_fold():
	assert MlpFitter.best_round([0.1, 0.5, 0.5, 0.2], True) == 1      # first strict max
	assert MlpFitter.best_round([0.1, 0.5], False) is None
	assert MlpFitter.best_round([float("nan")] * 3, True) is None
	rng = np.random.default_rng(3)
	f, kept = fitter(), None
	for r in range(4):
		x, y = data(rng, 100, 0.0, 1.0 + r)
		f(x.ravel(), y.ravel(), 100, IN, OUT, r)
		if r == 1:
			kept = (f.payload(), f.n_records)
	assert f.end_fold([0.1, 0.9, 0.3, 0.9], True) == 1
	p = f.payload()
	assert f.n_records == kept[1] == 200 and f._feats[0].shape[0] == 200, "records after the best round must be dropped"
	assert all((getattr(p, k) == getattr(kept[0], k)).all() for k in ("params", "shift", "scale"))
	x, y = data(rng, 100, 0.0, 1.0)
	f(x.ravel(), y.ravel(), 100, IN, OUT, 0)                          # next fold continues from it
	assert f.n_records == 300
	print("best_round / end_fold: kept round 1, 400 -> 200 records, state = the round-1 head; next fold appends")


if __name__ == "__main__":
	test_refold_algebra()
	test_fitter_refit_preserves_function()
	test_robust_norm_ignores_crash_tail()
	test_best_round_and_end_fold()
	print("ALL PASS")
