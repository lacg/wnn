# Xu et al. 2023 — OmniDrones: An Efficient and Flexible Platform for RL in Drone Control

Botian Xu, Feng Gao, Chao Yu, Ruize Zhang, Yi Wu, Yu Wang. arXiv:2309.12825 ("submitted to the IEEE").
PDF: `papers/xu2023_omnidrones.pdf`.

**Relevance.** This GPU-parallel RL drone benchmark (Isaac Sim) is used by SimpleFlight for training. It defines task
CATEGORIES Hover / Track / FlyThrough / Formation across Crazyflie, Hummingbird, Firefly and Omav models.

## Verbatim extraction
- "Hover: The drone(s) need to drive the system to reach and maintain a target state."
- "Track: The drone(s) are required to track a reference trajectory of states."
- "FlyThrough: The drone(s) must fly the system through certain obstacles ... avoiding any critical collision."
- "time step dt = 0.016, i.e., the control policy operates at around 60Hz." Algorithms "PPO [36], SAC [37]" + DQN etc., "150M steps".

## Absent
- Task specs (trajectory shape/size/speed, hover target distribution, thresholds) are NOT in the paper ("please refer
  to" docs). No real-hardware results. Not verified this run.

## Policy selection & result counting (04/12/2026)
Read in this run: local PDF §IV-B and Fig. 3 (p. 5), and code https://github.com/btx0424/OmniDrones (`main`, fetched
04/12/2026, no commit pinned): `omni_drones/envs/single/track.py`, `cfg/task/Track.yaml`, `scripts/train.py`.

- **Checkpoint / final policy.** Paper: not stated. §IV-B: single-agent tasks "We train each algorithm in 4096 parallel
  environments for 125 Million steps" (multi-agent: "150M steps"; the earlier note above conflated these); "All runs
  follow a default set of hyper-parameters without dedicated tuning." Code `scripts/train.py`: periodic
  `checkpoint_{frames}.pt` (if `save_interval > 0`) + `checkpoint_final.pt`; `evaluate()` (deterministic, seed 0)
  only logged. **No best-checkpoint selection in code.**
- **Seeds & reporting.** Number of seeds NOT stated. Fig. 3 learning curves (episode return vs env steps) show a
  mean line with shaded band; what the band is (SD/CI/min-max) is not stated.
- **Track termination (code).** `misbehave = (drone.pos[...,2] < 0.1) | (distance > reset_thres)`; `terminated =
  misbehave | hasnan`; `truncated = progress_buf >= max_episode_length - 1`. Track.yaml: `reset_thres: 0.5`,
  `max_episode_length: 600`, `num_envs: 128`, drone `Hummingbird`, `future_traj_steps: 4`. **No attitude termination.**
- **Track reference.** Lemniscate; `traj_scale` U([1.8,1.8,1.],[3.2,3.2,1.5]), `traj_w` U(0.8,1.1) random sign,
  `traj_c` U(−0.6,0.6), origin [0,0,2].
- **Track reward (code).** `reward_pose = exp(-reward_distance_scale * distance)`; `tiltage = |1 - drone.up[...,2]|`;
  `reward_up = 0.5 / (1 + tiltage²)`; `reward_effort = reward_effort_weight * exp(-effort)`;
  `reward_action_smoothness = w * exp(-throttle_difference)`; `reward_spin = 0.5/(1+spin²)`, spin = (yaw rate)²;
  `reward = reward_pose + reward_pose*(reward_up + reward_spin) + reward_effort + reward_action_smoothness`.
  Track.yaml: `reward_distance_scale: 1.6`, `reward_effort_weight: 0.1`, `reward_action_smoothness_weight: 0.`.
  **Uprightness term present (bonus, pose-gated). No heading term** (docstring mentions r_heading; code does not use it).
- **Metric.** Paper reports only episode return (Fig. 3) and FPS (Table III). Code logs `tracking_error` (mean
  distance over the episode), `tracking_error_ema`, `episode_len`, `return`. Whether terminated episodes enter a reported
  tracking number: not stated (paper reports no tracking error).
