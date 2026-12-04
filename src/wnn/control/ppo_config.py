"""CTRL-110 Step 2: the PPO run's knobs — SimpleFlight's (Chen et al. 2025 RA-L) where the paper states them, the
OmniDrones PPO defaults it is built on where it does not (marked [OmniDrones default, unverified]), and our
light-runner constraints (threads, opportunistic device).

Paper-stated: PPO; 100 Hz decisions; actor and critic three-layer MLPs, ELU + LayerNorm, 256; Gaussian actor over
CTBR; critic input = actor input + the time vector (k = 1); reward r_task + 0.4 r_smooth; 15,000 epochs ("larger
batch sizes" help, values only in Fig. 5). NOT stated (our choices): r_task's form, the batch size, clip, entropy,
learning rate, GAE constants, the action std parameterisation — see each field.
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
	k_task: float = 1.2            # r_task = exp(-k_task * 3-D error) [OmniDrones track reward, unverified]
	lambda_smooth: float = 0.4     # paper
	crash_m: float = 1.0           # the TEST D7 loss-of-track rule
	threads: int = 2               # the env's rayon pool (light runner)
	# --- PPO (OmniDrones defaults, unverified, unless noted)
	iterations: int = 15000        # SimpleFlight's "15,000 epochs" (one epoch = one collect + update)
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
	ckpt_every: int = 250          # iterations between exported checkpoints (VAL-selected at the end)
