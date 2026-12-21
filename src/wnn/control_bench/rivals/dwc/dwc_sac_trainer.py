"""CTRL-168 B2: SAC (Haarnoja et al. 2018; CleanRL sac_continuous_action, the DWC paper's learner) with the DWC actor on
the Rust RL env (ram_controller.PpoEnvBatch, controller/ppo_env.rs — the env the SF-PPO rival trains on: our plant,
sensor, CTBR interface, episode draw and SimpleFlight's code reward). Python owns the policy, the critics and the update;
Rust owns every physical step (CLAUDE.md).

CleanRL loop, verbatim in structure: uniform random actions until learning_starts; then per env step one critic update
(batch 256, twin Q, target min, entropy-adjusted), every policy_frequency updates policy_frequency actor (+ alpha)
updates, Polyak targets every target_network_frequency. With n_envs > 1 each vector step runs n_envs updates
(update-to-data ratio 1, as CleanRL's single env). Observations are normalised by the actor's running normaliser
(updated on every new observation, used by actor AND critics, as DWC sac.py). DEVIATION (stated): the env's `done` joins
loss-of-track and the time limit (no final observation is returned), so both stop the bootstrap; the critics read t / T
(time-aware), which makes that consistent — the SF-PPO rival's convention."""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from .dwc_config import DwcConfig
from .dwc_sac_actor import DwcSacActor
from .replay_buffer import ReplayBuffer
from .sac_config import SacConfig
from .soft_q_network import SoftQNetwork


class DwcSacTrainer:
	def __init__(self, env, sac: SacConfig, arch: DwcConfig, log=print):
		torch.manual_seed(int(sac.seed))
		torch.set_num_threads(int(sac.torch_threads))
		self.env, self.cfg, self.log = env, sac, log
		self.device = torch.device(sac.device)
		od, ad = int(env.obs_dim), int(env.act_dim)
		self.actor = DwcSacActor(arch, od, ad, sac.logstd_hidden).to(self.device)
		self.qf = [SoftQNetwork(od, ad, sac.critic_hidden).to(self.device) for _ in range(2)]
		self.qt = [SoftQNetwork(od, ad, sac.critic_hidden).to(self.device) for _ in range(2)]
		for q, t in zip(self.qf, self.qt):
			t.load_state_dict(q.state_dict())
		self.q_opt = torch.optim.Adam([p for q in self.qf for p in q.parameters()], lr=sac.q_lr)
		self.a_opt = torch.optim.Adam(self.actor.parameters(), lr=sac.policy_lr, eps=1e-5)
		self.target_entropy = -float(ad)
		self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
		self.al_opt = torch.optim.Adam([self.log_alpha], lr=sac.q_lr)
		self.alpha = float(self.log_alpha.detach().exp()) if sac.autotune else float(sac.alpha)
		self.rb = ReplayBuffer(sac.buffer_size, od, ad, sac.seed + 1)
		self.rng = np.random.default_rng(int(sac.seed) + 2)
		self.updates = 0
		self.last_actor_loss = float("nan")
		self.history: list = []

	def _t(self, x):
		return torch.as_tensor(np.asarray(x, dtype=np.float32), device=self.device)

	def _act(self, obs: np.ndarray, step: int) -> np.ndarray:
		n, ad = self.env.n_envs, self.env.act_dim
		if step < int(self.cfg.learning_starts):
			return self.rng.uniform(0.0, 1.0, (n, ad)).astype(np.float32)
		with torch.no_grad():
			a, _, _ = self.actor.get_action(self._t(obs))
		return a.cpu().numpy().astype(np.float32)

	def _critic_step(self, b: dict) -> float:
		norm = self.actor.dwc.norm
		with torch.no_grad():
			o, no = norm(self._t(b["obs"])), norm(self._t(b["next_obs"]))
			na, nlp, _ = self.actor.get_action(self._t(b["next_obs"]))
			ntf = self._t(b["next_tf"])
			qn = torch.min(self.qt[0](no, ntf, na), self.qt[1](no, ntf, na)) - self.alpha * nlp
			y = self._t(b["rew"]) + (1 - self._t(b["done"])) * float(self.cfg.gamma) * qn.view(-1)
		tf, a = self._t(b["tf"]), self._t(b["act"])
		loss = F.mse_loss(self.qf[0](o, tf, a).view(-1), y) + F.mse_loss(self.qf[1](o, tf, a).view(-1), y)
		self.q_opt.zero_grad(set_to_none=True)
		loss.backward()
		self.q_opt.step()
		return float(loss.detach())

	def _actor_step(self, b: dict) -> float:
		x = self._t(b["obs"])
		o, tf = self.actor.dwc.norm(x).detach(), self._t(b["tf"])
		pi, lp, _ = self.actor.get_action(x)
		loss = (self.alpha * lp - torch.min(self.qf[0](o, tf, pi), self.qf[1](o, tf, pi))).mean()
		self.a_opt.zero_grad(set_to_none=True)
		loss.backward()
		self.a_opt.step()
		if self.cfg.autotune:
			with torch.no_grad():
				_, lp, _ = self.actor.get_action(x)
			al = (-self.log_alpha.exp() * (lp + self.target_entropy)).mean()
			self.al_opt.zero_grad(set_to_none=True)
			al.backward()
			self.al_opt.step()
			self.alpha = float(self.log_alpha.detach().exp())
		return float(loss.detach())

	def _update(self) -> dict:
		c = self.cfg
		ql = self._critic_step(self.rb.sample(c.batch_size))
		if self.updates % int(c.policy_frequency) == 0:
			for _ in range(int(c.policy_frequency)):
				self.last_actor_loss = self._actor_step(self.rb.sample(c.batch_size))
		if self.updates % int(c.target_network_frequency) == 0:
			with torch.no_grad():
				for q, t in zip(self.qf, self.qt):
					for p, tp in zip(q.parameters(), t.parameters()):
						tp.mul_(1 - c.tau).add_(c.tau * p)
		self.updates += 1
		return dict(q_loss=ql, actor_loss=self.last_actor_loss)

	def train(self, total_steps: int, on_checkpoint=None) -> list:
		obs, tf, *_ = self.env.reset()
		n, od = self.env.n_envs, self.env.obs_dim
		obs = obs.reshape(n, od)
		self.actor.dwc.norm.update(self._t(obs))
		step, t0, eps, st = 0, time.time(), [], {}
		next_ckpt = int(self.cfg.ckpt_every)
		while step < int(total_steps):
			a = self._act(obs, step)
			nobs, ntf, r, done, ep_ret, ep_len = self.env.step(a.reshape(-1))
			nobs = nobs.reshape(n, od)
			self.actor.dwc.norm.update(self._t(nobs))
			self.rb.add(obs, tf, a, r, nobs, ntf, done)
			eps += [(float(ep_ret[i]), int(ep_len[i])) for i in np.nonzero(done)[0]]
			obs, tf = nobs, ntf
			step += n
			if step > int(self.cfg.learning_starts):
				for _ in range(n):
					st = self._update()
			if step >= next_ckpt or step >= int(total_steps):
				self._record(step, eps, st, time.time() - t0)
				eps = []
				if on_checkpoint is not None:
					on_checkpoint(step, self.payload(dict(step=step)))
				next_ckpt += int(self.cfg.ckpt_every)
		return self.history

	def _record(self, step: int, eps: list, st: dict, wall: float) -> None:
		row = dict(step=step, updates=self.updates, episodes=len(eps), alpha=self.alpha, wall_s=round(wall, 1),
		           ep_return=float(np.mean([e[0] for e in eps])) if eps else float("nan"),
		           ep_len=float(np.mean([e[1] for e in eps])) if eps else float("nan"), **st)
		self.history.append(row)
		self.log(f"[dwc-sac] step {step} upd {self.updates}: ep return {row['ep_return']:.2f} len {row['ep_len']:.0f} | "
		         f"alpha {self.alpha:.3f} q {st.get('q_loss', float('nan')):.3f} pi {st.get('actor_loss', float('nan')):.3f} | {wall:.0f}s")

	def payload(self, meta: dict | None = None):
		self.actor.eval()
		p = self.actor.dwc.payload("feat", meta)
		self.actor.train()
		return p
