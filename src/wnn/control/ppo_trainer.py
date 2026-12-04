"""CTRL-110 Step 2: PPO (Schulman et al. 2017; SimpleFlight's learner) for the SimpleFlight head, on the Rust env.

The env (ram_controller.PpoEnvBatch, controller/ppo_env.rs) owns every physical step, the reward and the resets;
this class owns only the policy, its observation normaliser and the clipped-surrogate update — Python orchestrates,
Rust simulates (CLAUDE.md). One iteration = collect n_envs x rollout_len decisions, then update_epochs x minibatches
of Adam steps. Device per iteration from gpu_gate.pick_device (MPS only while the GPU is idle; the IDS worker keeps
absolute priority), the model and optimiser moved when it changes.

Value targets are GAE(gamma, lambda) returns, the critic fitting them normalised by a running mean / std (the
OmniDrones ValueNorm idea). A done step (loss of track, instability, or the episode length — the time-aware critic
makes the time limit a terminal state, SimpleFlight Factor 2) does not bootstrap.

The deployable policy is the actor's MEAN with the observation normaliser folded into the head's input
standardisation (RunningNorm: z = (x - shift) * scale, the Rust head's own map) — `payload()`.
"""

from __future__ import annotations

import time

import numpy as np

from .gpu_gate import pick_device
from .mlp_payload import MlpPayload
from .ppo_policy import SfActorCritic
from .running_norm import RunningNorm


class PpoTrainer:
	def __init__(self, env, cfg, neutral: float, obs_spelling: str, log=print):
		import torch
		self.torch = torch
		torch.manual_seed(int(cfg.seed))
		torch.set_num_threads(int(cfg.torch_threads))
		self.env, self.cfg, self.log, self.obs_spelling = env, cfg, log, str(obs_spelling)
		self.obs_norm = RunningNorm(env.obs_dim)
		self.ret_norm = RunningNorm(1)
		self.net = SfActorCritic(torch, env.obs_dim, env.act_dim, cfg.hidden, cfg.kind, neutral, cfg.log_std_init)
		self.opt = torch.optim.Adam(self.net.parameters(), lr=float(cfg.lr))
		self.device = torch.device("cpu")
		self.gen = torch.Generator().manual_seed(int(cfg.seed) + 1)
		self.history: list = []

	# ---- device -------------------------------------------------------------------------------------------
	def _place(self) -> str:
		dev, why = pick_device(self.torch, self.cfg.device, float(self.cfg.gpu_util_max))
		if dev != self.device:
			self.net.to(dev)
			for st in self.opt.state.values():
				for k, v in st.items():
					if self.torch.is_tensor(v):
						st[k] = v.to(dev)
			self.device = dev
		return why

	def _t(self, x):
		return self.torch.as_tensor(np.asarray(x, dtype=np.float32), device=self.device)

	# ---- collection ---------------------------------------------------------------------------------------
	def _act(self, obs: np.ndarray, t_frac: np.ndarray) -> tuple:
		"""Normalise (updating the statistics), sample, evaluate: (z, actions, log-probs, values)."""
		self.obs_norm.update(obs)
		z = self.obs_norm.normalize(obs)
		with self.torch.no_grad():
			Z = self._t(z)
			d = self.net.dist(Z)
			a = d.sample()
			lp = d.log_prob(a).sum(-1)
			v = self._denorm_v(self.net.value(Z, self._t(t_frac)))
		return z, a.cpu().numpy(), lp.cpu().numpy(), v

	def _denorm_v(self, vn) -> np.ndarray:
		return vn.cpu().numpy() * float(self.ret_norm.scale()[0] ** -1) + float(self.ret_norm.mean[0])

	def _collect(self, obs: np.ndarray, t_frac: np.ndarray) -> tuple:
		T, n, d, k = int(self.cfg.rollout_len), self.env.n_envs, self.env.obs_dim, self.env.act_dim
		buf = {name: np.zeros(shape, dtype=np.float32) for name, shape in
		       (("z", (T, n, d)), ("tf", (T, n)), ("a", (T, n, k)), ("lp", (T, n)), ("v", (T, n)), ("r", (T, n)), ("done", (T, n)))}
		eps = []
		for s in range(T):
			z, a, lp, v = self._act(obs.reshape(n, d), t_frac)
			buf["z"][s], buf["tf"][s], buf["a"][s], buf["lp"][s], buf["v"][s] = z, t_frac, a, lp, v
			obs, t_frac, r, done, ep_ret, ep_len = self.env.step(a.reshape(-1).astype(np.float32))
			buf["r"][s], buf["done"][s] = r, done
			eps += [(float(ep_ret[i]), int(ep_len[i])) for i in np.nonzero(done)[0]]
		with self.torch.no_grad():
			z_last = self.obs_norm.normalize(obs.reshape(n, d))
			buf["v_last"] = self._denorm_v(self.net.value(self._t(z_last), self._t(t_frac)))
		return buf, obs, t_frac, eps

	def _gae(self, buf: dict) -> tuple:
		g, lam = float(self.cfg.gamma), float(self.cfg.gae_lambda)
		adv = np.zeros_like(buf["r"])
		last = np.zeros(buf["r"].shape[1], dtype=np.float32)
		for s in reversed(range(buf["r"].shape[0])):
			alive = 1.0 - buf["done"][s]
			nxt = buf["v_last"] if s == buf["r"].shape[0] - 1 else buf["v"][s + 1]
			delta = buf["r"][s] + g * nxt * alive - buf["v"][s]
			last = delta + g * lam * alive * last
			adv[s] = last
		return adv, adv + buf["v"]

	# ---- update -------------------------------------------------------------------------------------------
	def _loss(self, mb: dict):
		t, c = self.torch, self.cfg
		d = self.net.dist(mb["z"])
		lp = d.log_prob(mb["a"]).sum(-1)
		ratio = (lp - mb["lp"]).exp()
		surr = t.min(ratio * mb["adv"], ratio.clamp(1 - c.clip, 1 + c.clip) * mb["adv"]).mean()
		ent = d.entropy().sum(-1).mean()
		v_loss = ((self.net.value(mb["z"], mb["tf"]) - mb["ret_n"]) ** 2).mean()
		loss = -surr + float(c.vf_coef) * v_loss - float(c.ent_coef) * ent
		return loss, surr.detach().item(), v_loss.detach().item(), ent.detach().item()

	def _flat(self, buf: dict, adv: np.ndarray, ret: np.ndarray) -> dict:
		self.ret_norm.update(ret.reshape(-1, 1))
		ret_n = (ret - self.ret_norm.mean[0]) * self.ret_norm.scale()[0]
		a = adv.reshape(-1)
		a = (a - a.mean()) / (a.std() + 1e-8)
		flat = dict(z=buf["z"].reshape(-1, buf["z"].shape[-1]), tf=buf["tf"].reshape(-1), a=buf["a"].reshape(-1, buf["a"].shape[-1]),
		            lp=buf["lp"].reshape(-1), adv=a, ret_n=ret_n.reshape(-1))
		return {k: self._t(v) for k, v in flat.items()}

	def _update(self, flat: dict) -> dict:
		n = flat["z"].shape[0]
		mbs = max(n // int(self.cfg.minibatches), 1)
		agg = np.zeros(3)
		steps = 0
		for _ in range(int(self.cfg.update_epochs)):
			perm = self.torch.randperm(n, generator=self.gen).to(self.device)
			for i in range(0, n - mbs + 1, mbs):
				mb = {k: v[perm[i:i + mbs]] for k, v in flat.items()}
				loss, surr, vl, ent = self._loss(mb)
				self.opt.zero_grad(set_to_none=True)
				loss.backward()
				self.torch.nn.utils.clip_grad_norm_(self.net.parameters(), float(self.cfg.max_grad_norm))
				self.opt.step()
				agg += (surr, vl, ent)
				steps += 1
		return dict(zip(("surr", "v_loss", "entropy"), (agg / max(steps, 1)).tolist()))

	# ---- the loop -----------------------------------------------------------------------------------------
	def train(self, iterations: int, on_checkpoint=None) -> list:
		obs, t_frac, *_ = self.env.reset()
		for it in range(int(iterations)):
			t0 = time.time()
			why = self._place()
			buf, obs, t_frac, eps = self._collect(obs, t_frac)
			t1 = time.time()
			adv, ret = self._gae(buf)
			stats = self._update(self._flat(buf, adv, ret))
			self._record(it, eps, buf, stats, why, t1 - t0, time.time() - t1)
			last = it == int(iterations) - 1
			if on_checkpoint is not None and (last or (it + 1) % int(self.cfg.ckpt_every) == 0):
				on_checkpoint(it + 1, self.payload(dict(iteration=it + 1)))
		return self.history

	def _record(self, it: int, eps: list, buf: dict, stats: dict, why: str, t_col: float, t_upd: float) -> None:
		n_dec = buf["r"].size
		row = dict(it=it + 1, episodes=len(eps), ep_return=float(np.mean([e[0] for e in eps])) if eps else float("nan"),
		           ep_len=float(np.mean([e[1] for e in eps])) if eps else float("nan"), reward=float(buf["r"].mean()),
		           std=float(self.net.log_std.detach().exp().mean()), fps=n_dec / max(t_col, 1e-9), collect_s=t_col,
		           update_s=t_upd, device=why, **stats)
		self.history.append(row)
		if it == 0 or (it + 1) % 10 == 0:
			self.log(f"[ppo] it {it + 1}: ep return {row['ep_return']:.2f} len {row['ep_len']:.0f} dec | r/dec {row['reward']:.3f} | "
			         f"std {row['std']:.3f} | v_loss {stats['v_loss']:.3f} ent {stats['entropy']:.2f} | "
			         f"{row['fps']:.0f} dec/s collect {t_col:.1f}s update {t_upd:.1f}s | {why}")

	def payload(self, meta: dict | None = None) -> MlpPayload:
		"""The deployable head: the actor's mean, the observation normaliser as the input standardisation."""
		shift, scale = self.obs_norm.shift_scale_f32()
		return MlpPayload(in_dim=self.env.obs_dim, hidden=tuple(self.cfg.hidden), activation=self.cfg.kind, shift=shift,
		                  scale=scale, params=self.net.actor_params_rust_order(), out_dim=self.env.act_dim,
		                  meta=dict(meta or {}, method="ppo"), obs=self.obs_spelling)
