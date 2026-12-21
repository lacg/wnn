"""CTRL-168 B2: the SAC knobs — CleanRL sac_continuous_action defaults, which the DWC paper uses unchanged (DWC sac.py Args;
paper Sec. 4: "CleanRL hyperparameters"), plus our env / device constraints (the CTRL-110 light-runner rules)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SacConfig:
	total_steps: int = 1_000_000      # paper: 1M env steps (one step = one 100 Hz decision here)
	buffer_size: int = 1_000_000
	gamma: float = 0.99
	tau: float = 0.005
	batch_size: int = 256
	learning_starts: int = 5000
	policy_lr: float = 3e-4
	q_lr: float = 1e-3
	policy_frequency: int = 2
	target_network_frequency: int = 1
	alpha: float = 0.2
	autotune: bool = True
	critic_hidden: int = 256
	logstd_hidden: int = 64
	# --- env (PpoEnvBatch) and device: ours
	n_envs: int = 1                   # CleanRL / the paper: 1 env; > 1 keeps update-to-data = 1 (n_envs updates per vector step)
	episode_s: float = 5.0
	tilt_deg: float | None = None
	crash_m: float = 1.0
	threads: int = 2
	torch_threads: int = 2
	device: str = "cpu"
	gpu_util_max: float = 25.0
	ckpt_every: int = 100_000
	seed: int = 0
