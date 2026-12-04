"""CTRL-110 Step 2: the PPO run's knobs — SimpleFlight's (Chen et al. 2025 RA-L) where the paper states them, the
OmniDrones PPO defaults it is built on where it does not (marked [OmniDrones default, unverified]), and our
light-runner constraints (threads, opportunistic device).

Paper-stated: PPO; 100 Hz decisions; actor and critic three-layer MLPs, ELU + LayerNorm, 256; Gaussian actor over
CTBR; critic input = actor input + the time vector (k = 1); 15,000 epochs ("larger batch sizes" help, values only in
Fig. 5). The REWARD is the authors' code reward, fixed in Rust (controller/ppo_env.rs sf_reward, every constant cited
to thu-uav/SimpleFlight track.py / Track.yaml) — not a knob here. NOT stated (our choices): the batch size, clip,
entropy, learning rate, GAE constants, the action std parameterisation — see each field.

SELECTION (experiment-design ruling 04/12/2026, docs/ctrl110_ppo_selection_ruling.md §3.1): the deployed head is the
FINAL checkpoint at `iterations`, a budget DECLARED in the recipe (mlp_ids arm spec) before the seeds launch.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PpoConfig:
	# --- the network (paper)
	hidden: tuple = (256, 256, 256)
	kind: str = "elu+ln"
	obs: str = "sf"
	# --- the env (ppo_env.rs PpoEnvBatch)
	n_envs: int = 256              # parallel episodes (CPU sim); batch = n_envs x rollout_len
	episode_s: float = 5.0         # RAPTOR 5 s / DATT 10 s (SimpleFlight does not state it)
	tilt_deg: float | None = None  # initial-tilt magnitude (None = the paired config's full tilt)
	crash_m: float = 1.0           # loss of track = SimpleFlight reset_thres (Track.yaml L20) = our D7 rule
	threads: int = 2               # the env's rayon pool (light runner)
	# --- PPO (OmniDrones defaults, unverified, unless noted)
	iterations: int = 0            # the DECLARED budget (one epoch = one collect + update); set by the recipe, > 0
	rollout_len: int = 32          # decisions per env per iteration
	update_epochs: int = 4
	minibatches: int = 16
	gamma: float = 0.99
	gae_lambda: float = 0.95
	clip: float = 0.1
	ent_coef: float = 0.001
	vf_coef: float = 1.0
	lr: float = 5e-4
	max_grad_norm: float = 5.0
	log_std_init: float = -2.3     # sigma ~ 0.1 in raw-decode units (the head's [0, 1] output) [ours]
	# --- device: "auto" = MPS only while the GPU is idle enough (gpu_gate), else CPU — no reservation
	device: str = "auto"
	gpu_util_max: float = 25.0     # percent: above it (the IDS worker is busy) the update runs on the CPU
	torch_threads: int = 2
	seed: int = 0
	ckpt_every: int = 250          # iterations between exported checkpoints (the late-collapse diagnostic; never selected)
