"""CTRL-168: the pure-PyTorch DWC port (src/wnn/control_bench/rivals/dwc/).

  1. EFD forward / backward == a literal loop port of torch_dwn efd_cuda_kernel.cu (the CUDA oracle we cannot run here);
  2. the learnable mapping's backward == upstream LearnableMappingFunction's formulas;
  3. the Gaussian thermometer == DWC thermometer.py ThermometerGaussian's thresholds (63 bits, clip 10, one at 0);
  4. the frozen payload: numpy lookup forward == the torch eval forward, bit for bit; .npz save/load round trip;
  5. CPU == MPS (forward exact, gradients within float tolerance) when MPS exists;
  6. B1 fitter (DAgger contract) learns a synthetic teacher; end_fold restores the kept round;
  7. B2 SAC trainer runs its CleanRL loop on a fake vectorised env (plumbing only);
  8. the wire tuple (controller/dwc_pyapi.rs form) round-trips; the D3 pooled VAL pick is deterministic with its tie-breaks;
  9. with the ABI-108 controller wheel: the Rust DwcHead flown by WnnController.step == lookup_forward bit for bit, and
     dwc_head_export returns the installed head (skipped on an older wheel).
Run: python tests/control_bench_ctrl168_dwc_test.py   (or pytest)
"""
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from wnn.control_bench.rivals.dwc.dwc_config import DwcConfig  # noqa: E402
from wnn.control_bench.rivals.dwc.dwc_fit_config import DwcFitConfig  # noqa: E402
from wnn.control_bench.rivals.dwc.dwc_fitter import DwcFitter  # noqa: E402
from wnn.control_bench.rivals.dwc.dwc_lookup import lookup_forward  # noqa: E402
from wnn.control_bench.rivals.dwc.dwc_payload import DwcPayload  # noqa: E402
from wnn.control_bench.rivals.dwc.dwc_policy import DwcPolicy  # noqa: E402
from wnn.control_bench.rivals.dwc.efd_function import EfdFunction, efd_kernel  # noqa: E402
from wnn.control_bench.rivals.dwc.gaussian_thermometer import GaussianThermometer  # noqa: E402
from wnn.control_bench.rivals.dwc.learnable_mapping import LearnableMappingFunction  # noqa: E402
from wnn.control_bench.rivals.dwc.sac_config import SacConfig  # noqa: E402
from wnn.control_bench.rivals.dwc.dwc_sac_trainer import DwcSacTrainer  # noqa: E402

SMALL = DwcConfig(bits=7, sizes=(32, 16), n=6, seed=3)


def cuda_oracle(x, mapping, luts, alpha, beta, g):
	"""Literal loop port of efd_cuda_forward_kernel / efd_cuda_backward_kernel (float64 accumulation)."""
	B, L, n, m = x.shape[0], luts.shape[0], mapping.shape[1], luts.shape[1]
	out = np.zeros((B, L)); ig = np.zeros(x.shape); lg = np.zeros(luts.shape)
	for i in range(B):
		for j in range(L):
			addr = 0
			for l in range(n):
				addr |= int(x[i, mapping[j, l]] > 0) << l
			out[i, j] = luts[j, addr]
			lg[j, addr] += g[i, j]
			for l in range(n):
				w = 0.0
				a_off = addr & ~(1 << l)
				for a2 in range(m):
					dist = bin(a_off ^ (a2 & ~(1 << l))).count("1")
					fd = luts[j, a2] * alpha * beta ** dist
					w += fd if (a2 >> l) & 1 else -fd
				ig[i, mapping[j, l]] += w * g[i, j]
	return out, ig, lg


def test_efd_matches_cuda_kernel_loop_port():
	rng = np.random.default_rng(0)
	B, In, L, n = 5, 20, 7, 6
	x = (rng.random((B, In)) > 0.5).astype(np.float32)
	mapping = rng.integers(0, In, (L, n)).astype(np.int32)
	luts = rng.uniform(-1, 1, (L, 1 << n)).astype(np.float32)
	g = rng.normal(size=(B, L)).astype(np.float32)
	alpha, beta = 0.5 * 0.75 ** (n - 1), 0.25 / 0.75
	xt = torch.tensor(x, requires_grad=True)
	lt = torch.tensor(luts, requires_grad=True)
	out = EfdFunction.apply(xt, torch.tensor(mapping), lt, efd_kernel(n, alpha, beta))
	out.backward(torch.tensor(g))
	o_ref, ig_ref, lg_ref = cuda_oracle(x, mapping, luts, alpha, beta, g)
	assert np.array_equal(out.detach().numpy(), o_ref.astype(np.float32))
	assert np.allclose(xt.grad.numpy(), ig_ref, atol=1e-5)
	assert np.allclose(lt.grad.numpy(), lg_ref, atol=1e-5)


def test_learnable_mapping_backward_is_upstream_formula():
	torch.manual_seed(1)
	x = (torch.rand(4, 9) > 0.5).float().requires_grad_(True)
	w = torch.rand(9, 6, requires_grad=True)
	y = LearnableMappingFunction.apply(x, w, w.detach().argmax(0), 0.001)
	assert torch.equal(y.detach(), x.detach()[:, w.detach().argmax(0)])
	g = torch.randn(4, 6)
	y.backward(g)
	assert torch.allclose(w.grad, (2 * x.detach() - 1).T @ g)
	assert torch.allclose(x.grad, g @ torch.softmax(w.detach() / 0.001, dim=0).T)


def test_thermometer_thresholds_are_the_papers():
	t = GaussianThermometer(63, 10.0).thresholds
	assert t.shape == (63,) and float(t.max()) == 10.0 and float(t[31]) == 0.0
	assert torch.all(t[1:] > t[:-1]) and torch.allclose(t, -t.flip(0), atol=1e-5)
	bits = GaussianThermometer(63, 10.0)(torch.tensor([[0.0, 10.0, -11.0]]))
	assert bits.shape == (1, 189) and bits[0, :63].sum() == 31 and bits[0, 63:126].sum() == 62 and bits[0, 126:].sum() == 0


def trained_small_policy(squash="clamp01"):
	cfg = DwcConfig(bits=SMALL.bits, sizes=SMALL.sizes, n=SMALL.n, seed=SMALL.seed, squash=squash, beta_init=0.5)
	p = DwcPolicy(cfg, 5, 4)
	x = torch.randn(256, 5) * 3 + 1
	p.norm.update(x)
	opt = torch.optim.Adam(p.parameters(), lr=1e-2)
	for _ in range(20):
		loss = ((p(x) - torch.sigmoid(x[:, :4])) ** 2).mean()
		opt.zero_grad(); loss.backward(); opt.step()
	return p.eval(), x


def test_lookup_forward_equals_torch_eval_bit_for_bit_and_roundtrips():
	for squash in ("clamp01", "tanh01"):
		p, x = trained_small_policy(squash)
		pay = p.payload("feat", dict(cid="t"))
		with torch.no_grad():
			ref = p.act(x).numpy()
		assert np.array_equal(lookup_forward(pay, x.numpy()), ref), squash
		with tempfile.TemporaryDirectory() as d:
			f = os.path.join(d, "h.npz")
			pay.save(f)
			back = DwcPayload.load(f)
		assert back.meta == {"cid": "t"} and back.shape_key() == pay.shape_key()
		assert np.array_equal(lookup_forward(back, x.numpy()), ref)


def test_cpu_matches_mps():
	if not torch.backends.mps.is_available():
		return
	torch.manual_seed(0)
	cfg = DwcConfig(bits=63, sizes=(256, 256), n=6, seed=5)
	cpu = DwcPolicy(cfg, 24, 4)
	x = torch.randn(512, 24)
	cpu.norm.update(x)
	mps = DwcPolicy(cfg, 24, 4)
	mps.load_state_dict(cpu.state_dict())
	mps = mps.to("mps")
	yc, ym = cpu(x), mps(x.to("mps"))
	assert torch.equal(yc.detach(), ym.detach().cpu())
	yc.square().sum().backward()
	ym.square().sum().backward()
	for (name, a), b in zip(cpu.named_parameters(), mps.parameters()):
		assert torch.allclose(a.grad, b.grad.cpu(), rtol=1e-4, atol=1e-5), name


def test_fitter_learns_and_end_fold_restores():
	rng = np.random.default_rng(2)
	teacher = lambda x: 1 / (1 + np.exp(-x[:, :4]))
	f = DwcFitter(DwcConfig(bits=15, sizes=(128, 128), n=6, beta_init=0.5, seed=1), DwcFitConfig(lr=3e-3, epochs=6, batch_size=128), 6, 4, "feat")
	losses = []
	for r in range(3):
		x = rng.normal(size=(800, 6)).astype(np.float32)
		p = f(x.ravel(), teacher(x).astype(np.float32).ravel(), 800, 6, 4, r)
		losses.append(f.fit_log[-1]["loss"])
	assert p[0] == "dwc" and losses[-1] < losses[0]
	best = f.end_fold([0.1, 0.5, 0.2], True)
	assert best == 1 and f.n_records == 1600


class FakeEnv:
	"""PpoEnvBatch's Python surface: reset / step -> (obs, t_frac, reward, done, ep_return, ep_len)."""
	def __init__(self, n, od=6, ad=4):
		self.n_envs, self.obs_dim, self.act_dim, self.t = n, od, ad, np.zeros(n)
		self.rng = np.random.default_rng(0)

	def _out(self, r, done):
		return (self.rng.normal(size=self.n_envs * self.obs_dim).astype(np.float32), (self.t / 50).astype(np.float32),
		        r.astype(np.float32), done.astype(np.float32), np.where(done, 1.0, 0.0), np.where(done, 50, 0))

	def reset(self):
		return self._out(np.zeros(self.n_envs), np.zeros(self.n_envs, bool))

	def step(self, a):
		assert a.dtype == np.float32 and a.size == self.n_envs * self.act_dim and a.min() >= 0 and a.max() <= 1
		self.t += 1
		done = self.t >= 50
		self.t[done] = 0
		return self._out(1 - np.abs(a.reshape(self.n_envs, -1) - 0.7).mean(1), done)


def test_sac_loop_runs_on_vector_env():
	sac = SacConfig(total_steps=400, learning_starts=100, batch_size=32, buffer_size=1000, n_envs=2, ckpt_every=200, device="cpu")
	tr = DwcSacTrainer(FakeEnv(2), sac, DwcConfig(bits=7, sizes=(32, 32), squash="tanh01", seed=0), log=lambda m: None)
	hist = tr.train(sac.total_steps)
	assert [h["step"] for h in hist] == [200, 400] and tr.updates == 300
	assert all(math.isfinite(h["q_loss"]) for h in hist)
	pay = tr.payload()
	assert pay.squash == "tanh01" and pay.sizes == (32, 32)


def test_wire_tuple_roundtrip():
	p, _ = trained_small_policy("clamp01")
	pay = p.payload("feat")
	back = DwcPayload.from_rust(4, pay.rust_tuple(), "feat")
	assert back.same_head(pay)
	t = list(pay.rust_tuple())
	t[10] = [0.0] * len(t[10])
	assert not DwcPayload.from_rust(4, tuple(t), "feat").same_head(pay)


def test_pooled_pick_rule():
	from wnn.control_bench.rivals.dwc import dwc_hp_grid as G
	row = lambda i, f, e, st: dict(hp=i, val=dict(fails=f, err=e, steady=st))
	# config 2 has the fewest pooled fails although config 1 wins seed 1 alone
	by = {1: [row(0, 5, 3.0, 1.0), row(1, 0, 2.0, 1.0), row(2, 1, 2.5, 1.0), row(3, 9, 1.0, 1.0)],
	      2: [row(0, 5, 3.0, 1.0), row(1, 4, 2.0, 1.0), row(2, 1, 2.5, 1.0), row(3, 9, 1.0, 1.0)],
	      3: [row(0, 5, 3.0, 1.0), row(1, 4, 2.0, 1.0), row(2, 1, 2.5, 1.0), row(3, 9, 1.0, 1.0)]}
	assert G.pick(by) == 2
	# full tie on fails -> lowest mean err; full tie everywhere -> lowest index (the paper's lr)
	tie = {s: [row(i, 0, 2.0 - 0.1 * (i == 3), 1.0) for i in range(4)] for s in (1, 2, 3)}
	assert G.pick(tie) == 3
	flat = {s: [row(i, 0, 2.0, 1.0) for i in range(4)] for s in (1, 2, 3)}
	assert G.pick(flat) == 0
	try:
		G.pick({1: by[1], 2: by[2]})
		raise AssertionError("a pick without s3 must be refused")
	except ValueError:
		pass


def test_first_layer_skips_only_the_unused_input_gradient():
	"""CTRL-181: the weight gradient is the same whether or not the input asks for one."""
	torch.manual_seed(1)
	x, w, g = (torch.rand(8, 20) > 0.5).float(), torch.rand(20, 12), torch.randn(8, 12)
	grads = []
	for wants_input in (False, True):
		xi, wi = x.clone().requires_grad_(wants_input), w.clone().requires_grad_(True)
		LearnableMappingFunction.apply(xi, wi, wi.detach().argmax(0), 0.001).backward(g)
		grads.append(wi.grad)
		assert (xi.grad is not None) == wants_input
	assert torch.equal(*grads)


def test_robust_norm_is_the_mlp_rivals_scaling():
	from wnn.control.mlp_fitter import robust_norm
	rng = np.random.default_rng(4)
	x = rng.normal(2.0, 0.5, size=(4000, 5)).astype(np.float32)
	x[:800] *= 60.0          # the crash states of the early rounds
	x[:, 4] = 3.0            # never varies: unread
	p = DwcPolicy(DwcConfig(bits=15, sizes=(32, 16), norm="robust", seed=2), 5, 4)
	p.norm.refit(x)
	shift, scale = robust_norm(x, np.zeros(5, np.float32), np.zeros(5, np.float32))
	z = p.norm(torch.from_numpy(x)).numpy()
	assert np.allclose(z[:, :4], np.clip((x - shift) * scale, -10, 10)[:, :4], atol=1e-4)
	moved = torch.from_numpy(x[:3]).clone()
	moved[:, 4] = torch.tensor([-5.0, 0.0, 700.0])          # an unread input gives the same bits, whatever its sign
	assert np.all(z[:, 4] == z[0, 4]) and torch.all(p.norm(moved)[:, 4] == float(z[0, 4]))
	assert z[800:, :4].std() > 0.5
	pay = p.eval().payload("feat")
	with torch.no_grad():
		assert np.array_equal(lookup_forward(pay, x), p.act(torch.from_numpy(x)).numpy())


def test_strong_configs_fit_restore_and_fly_in_rust():
	"""Robust scaling and a fixed second interconnect: fitted, restored to the kept round, bit-identical in Rust."""
	from wnn.control_bench.rivals.dwc import dwc_hp_grid as G
	assert G.GRIDS["b1"] is G.GRID and all("norm" not in c and "sizes" not in c for c in G.GRID)
	c = _rust_controller()
	nf, nm = (int(c.mlp_obs_dim("feat")), int(c.num_motors)) if c is not None else (6, 4)
	arch = DwcConfig(bits=15, sizes=(128, 128), beta_init=0.5, seed=1, norm="robust", fixed_layers=(1,))
	f, rng, kept = DwcFitter(arch, DwcFitConfig(lr=3e-3, epochs=6, batch_size=128), nf, nm, "feat"), np.random.default_rng(2), {}
	wiring1 = f.model.layers[1].wiring().clone()
	for r in range(3):
		x = rng.normal(size=(800, nf)).astype(np.float32)
		f(x.ravel(), (1 / (1 + np.exp(-x[:, :nm]))).ravel(), 800, nf, nm, r)
		kept[r] = f.payload()
	assert f.fit_log[-1]["loss"] < f.fit_log[0]["loss"] and f.end_fold([0.1, 0.5, 0.2], True) == 1
	assert f.payload().same_head(kept[1]) and not f.payload().same_head(kept[2])
	assert torch.equal(f.model.layers[1].wiring(), wiring1)
	with tempfile.TemporaryDirectory() as d:      # the large circuit's snapshots live on disk: the same head, the same next fit
		g, rng = DwcFitter(arch, DwcFitConfig(lr=3e-3, epochs=6, batch_size=128, snapshot_dir=os.path.join(d, "s")), nf, nm, "feat"), np.random.default_rng(2)
		for r in range(3):
			x = rng.normal(size=(800, nf)).astype(np.float32)
			g(x.ravel(), (1 / (1 + np.exp(-x[:, :nm]))).ravel(), 800, nf, nm, r)
		assert g.end_fold([0.1, 0.5, 0.2], True) == 1 and g.payload().same_head(kept[1]) and not os.path.exists(os.path.join(d, "s"))
	x = rng.normal(size=(800, nf)).astype(np.float32)
	for h in (f, g):
		h(x.ravel(), (1 / (1 + np.exp(-x[:, :nm]))).ravel(), 800, nf, nm, 0)
	assert g.payload().same_head(f.payload()) and g.fit_log[-1]["loss"] == f.fit_log[-1]["loss"]
	if c is not None:
		kept[1].attach(c)
		assert DwcPayload.from_rust(nm, c.dwc_head_export(), "feat").same_head(kept[1])
		c.step([0.1, -0.2, 0.05], [0.0, 0.0, 9.81], [0.0, 0.0, 0.0])
		x = np.asarray(c.mlp_last_input(), dtype=np.float32)[None, :]
		assert np.array_equal(np.asarray(c.mlp_last_outputs(), dtype=np.float32), lookup_forward(kept[1], x)[0])


def test_fused_adam_moves_the_wiring():
	"""CTRL-181: the fused kernel does not bump the weights' version; the cached argmax must follow the weights anyway."""
	rng = np.random.default_rng(3)
	x = rng.normal(size=(600, 6)).astype(np.float32)
	f = DwcFitter(DwcConfig(bits=15, sizes=(64, 64), seed=1), DwcFitConfig(lr=1e-2, epochs=4, batch_size=64, fused=True), 6, 4, "feat")
	before = [l.wiring().clone() for l in f.model.layers]
	f(x.ravel(), (1 / (1 + np.exp(-x[:, :4]))).ravel(), 600, 6, 4, 0)
	for l, w in zip(f.model.layers, before):
		assert torch.equal(l.wiring().ravel(), l.mapping.weights.detach().argmax(0)) and not torch.equal(l.wiring(), w)


def _rust_controller():
	"""A small controller (ram_controller ABI >= 108), or None on an older wheel."""
	try:
		import wnn.control._accel as A
	except Exception:
		return None
	if not hasattr(A.WnnController, "set_dwc_head"):
		return None
	from wnn.control.evaluator import ControllerSpec, build_controller, ControllerGenome, random_connectivity
	spec = ControllerSpec(state_neurons=0, levels_per_motor=16, output_bits_per_neuron=8, obs_peraxis_p=True, obs_peraxis_i=True)
	sc, oc = random_connectivity(spec, seed=0)
	thr = [0.0] * (spec.num_features() * spec.bits_per_feature)
	return build_controller(ControllerGenome(spec=spec, thresholds=thr, state_connections=sc, output_connections=oc))


def test_rust_dwc_head_equals_the_python_lookup():
	c = _rust_controller()
	if c is None:
		return
	nf, nm = int(c.mlp_obs_dim("feat")), int(c.num_motors)
	p = DwcPolicy(DwcConfig(bits=15, sizes=(128, 64), n=6, seed=11, beta_init=0.5), nf, nm)
	p.norm.update(torch.randn(512, nf) * 0.5)
	pay = p.eval().payload("feat")
	pay.attach(c)
	assert c.mlp_head_obs() == "feat" and c.dwc_head_info()[0] == nf and c.mlp_head_export() is None
	assert DwcPayload.from_rust(nm, c.dwc_head_export(), "feat").same_head(pay)
	rng = np.random.default_rng(5)
	checked, seen = 0, set()
	for k in range(300):
		c.step([float(v) for v in rng.normal(0, 0.3, 3)], [0.0, 0.0, 9.81], [0.0, 0.0, 0.0])
		x = np.asarray(c.mlp_last_input(), dtype=np.float32)[None, :]
		y = np.asarray(c.mlp_last_outputs(), dtype=np.float32)
		assert np.array_equal(y, lookup_forward(pay, x)[0]), k
		checked += 1
		seen.add(y.tobytes())
	assert checked == 300 and len(seen) > 5, f"vacuous: {len(seen)} distinct outputs"


if __name__ == "__main__":
	for name, fn in list(globals().items()):
		if name.startswith("test_"):
			fn()
			print("ok", name)
