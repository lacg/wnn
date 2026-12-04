# Chen et al. 2025 — What Matters in Learning a Zero-Shot Sim-to-Real RL Policy for Quadrotor Control (SimpleFlight)

Jiayu Chen, Chao Yu, Yuqing Xie, Feng Gao, Yinuo Chen, Shu'ang Yu, Wenhao Tang, Shilong Ji, Mo Mu, Yi Wu,
Huazhong Yang, Yu Wang. IEEE RA-L (accepted May 2025). arXiv:2412.11764. PDF: `papers/chen2025_simpleflight.pdf`.

**Relevance.** This is the closest thing to a published Crazyflie 2.1 trajectory-tracking BENCHMARK SUITE for learned
controllers. It has 4 trajectory families (figure-eight at 3 speeds, random polynomial, pentagram, random zigzag) and
one metric (MED), and it reports re-run baselines (Fly = Eschmann 2024 [33], DATT [11], PAMPC [38]). Regime: real
Crazyflie 2.1 nano-quad, policy trained in OmniDrones at 100 Hz, outputs CTBR.

## Verbatim extraction (Sec. V-A "Benchmark trajectories", "Evaluation Metric", Table III)
- "All trajectories start from the origin (0, 0) with a fixed z-axis height."
- Figure-Eight: "p(t) = [cos(2πt/T ), sin(4πt/T )/2, 1], where T represents the time required to complete one
  figure-eight lap. We test three velocities by varying T : 15.0s (Slow), 5.5s (Normal), and 3.5s (Fast),
  corresponding to maximum velocities of 0.6m/s, 1.6m/s, and 2.5m/s in the reference trajectories".
- Polynomial: "multiple randomly generated 5-degree polynomial segments. The duration of each segment is randomly
  selected between 1.5s and 4s. The velocity of the reference trajectories ranges from 0 to 1m/s." C1-C3 continuity.
- Pentagram: "sequentially visits the five vertices of a pentagram at a constant velocity ... 0.5m/s and 1m/s,
  marked as Slow and Fast".
- Zigzag: "randomly selected waypoints, with x− and y− coordinates distributed between −1m and 1m. Consecutive
  waypoints are connected by straight lines, with time intervals randomly chosen between 1s and 1.5s. The velocity
  of the reference trajectories ranges from 0 to 2m/s."
- Training: "a balanced mixture of smooth randomized polynomial trajectories and infeasible zigzag trajectories ...
  This setup makes figure-eight and pentagram trajectories out-of-distribution (OOD) test cases."
- Metric: "Mean Euclidean Distance (MED) between the quadrotor's actual and target positions in the x- and y-axes,
  averaged over the entire trajectory. For the figure-eight trajectory, MED is averaged over ten repetitions per trial
  across three trials. For the pentagram trajectory, MED is computed over three single-run trials. For polynomial and
  zigzag trajectories, we generate five random trajectories of each type, repeating each twice, resulting in ten
  trials." Units m, reported "mean (standard deviation)".

Table III (real-world MED [m]; ∞ = failure):

| Platform | Method | Fig8 Slow | Fig8 Normal | Fig8 Fast | Polynomial | Pentagram Slow | Pentagram Fast | Zigzag |
|---|---|---|---|---|---|---|---|---|
| Crazyflie | Fly [33] | 0.093(0.001) | 0.181(0.004) | 0.282(0.012) | 0.289(0.042) | 0.104(0.005) | ∞ | ∞ |
| Crazyflie | DATT [11] | 0.050(0.009) | ∞ | ∞ | 0.081(0.019) | 0.055(0.004) | 0.146(0.012) | 0.114(0.019)* |
| Crazyflie | SimpleFlight (50Hz) | 0.035(0.004) | 0.056(0.003) | 0.114(0.006) | 0.042(0.007) | 0.031(0.003) | 0.043(0.000) | 0.053(0.009) |
| Crazyflie | SimpleFlight (100Hz) | 0.016(0.002) | 0.028(0.000) | 0.051(0.002) | 0.032(0.003) | 0.024(0.001) | 0.045(0.002) | 0.052(0.003) |
| Air | PAMPC [38] | 0.011(0.001) | 0.051(0.009) | 0.117(0.001) | 0.028(0.006) | 0.017(0.000) | 0.051(0.002) | 0.064(0.007) |
| Air | SimpleFlight | 0.014(0.001) | 0.036(0.000) | 0.077(0.001) | 0.028(0.007) | 0.019(0.000) | 0.042(0.001) | 0.046(0.007) |

"* ... for DATT in the zigzag trajectory trials, 4 out of 10 attempts failed; the reported MED reflects the 4 successful trials."

**Derived (mine, not printed):** figure-eight extent x∈[−1,1] m, y∈[−0.5,0.5] m (2 m × 1 m). Peak reference speed
= (2π/T)·√2 (at t=T/4) → 0.59 / 1.62 / 2.54 m/s for T = 15 / 5.5 / 3.5 s, matching the printed 0.6/1.6/2.5.

## Absent
- No goal-reaching/waypoint task with an acceptance radius or dwell. Zigzag "waypoints" are TIME-scheduled corners,
  scored by MED, not by reaching.
- MED is xy-only. No z error, no RMSE, no max error. No crash-rate column (failures shown as ∞ only).
- No yaw reference stated.
- No disturbance/wind trials in the benchmark table.

## Policy selection & result counting (04/12/2026)
Read in this run from the local PDF (`papers/chen2025_simpleflight.pdf`, arXiv v4 HTML cross-checked) and the code repo
https://github.com/thu-uav/SimpleFlight (branch `main`, fetched 04/12/2026, no commit pinned).

- **Checkpoint / final policy.** Paper §V-A.2: "The policy is trained for 15,000 epochs, with a single policy derived
  for all trajectories." Paper does not say last vs best. Code `scripts/train.py`: saves `checkpoint_{frames}.pt` every
  `save_interval` (default −1 = off) and `checkpoint_final.pt` after the loop; periodic `evaluate()` only logs
  `eval/stats.*`. **No best-checkpoint selection exists in the code.** README: deployed weights are `models/deploy.pt`.
- **Seeds & reporting.** §V-B: "we deploy a single randomly-selected policy (from three training seeds) due to the
  demonstrated robustness of our training process." So: 3 seeds trained, ONE random seed deployed; "mean (standard
  deviation)" in Tables I–III is over repeated FLIGHT trials of that one policy, not over seeds.
- **Failure definition.** Not defined in the paper. Tables show "∞" for failed configs (meaning of ∞ not defined).
  Fig. 4 (λ study): "For λ = 0.2, not all fast trajectory experiments are successful; only results from successful
  trials are reported." Table III footnote: "for DATT in the zigzag trajectory trials, 4 out of 10 attempts failed; the
  reported MED reflects the 4 successful trials" (verbatim; 4 failed + 4 successful ≠ 10, apparent typo in the paper).
  **No attitude/tilt limit** in paper or code.
- **Training termination (code `omni_drones/envs/single/track.py`).** `done = (progress_buf >= max_episode_length) |
  (drone.pos[...,2] < 0.1) | (distance > reset_thres)`; `cfg/task/Track.yaml`: `reset_thres: 1.`,
  `max_episode_length: 1000`. No attitude termination.
- **Tracking metric.** MED (xy) per §V-A.3 (see above). Crashed trials: EXCLUDED from MED (successful-only), failed
  configurations shown as ∞.
- **Reward.** Paper eq. (4): r = r_task + λ r_smooth, λ = 0.4; r_task formula NOT given in the paper. Code:
  `reward = reward_pos + reward_pos * (reward_up + reward_spin) + reward_action_norm + reward_action_smoothness +
  reward_acc + reward_jerk + reward_snap`, with `reward_pos = reward_distance_scale * exp(-distance)`,
  `tiltage = |1 - drone.up[...,2]|`, `reward_up = reward_up_weight * 0.5 / (1 + tiltage²)`,
  `reward_spin = reward_spin_weight * 0.5 / (1 + spin²)`, spin = (body yaw rate)². Track.yaml:
  `reward_distance_scale: 5.0`, `reward_up_weight: 1.0`, `reward_spin_weight: 1.0`,
  `reward_action_smoothness_weight_init: 2.0`, `reward_smoothness_max: 2.0`, `reward_action_norm_weight_init: 0.0`,
  `reward_norm_max: 0.0`. **An uprightness (tilt) BONUS term exists in the code, gated multiplicatively by position
  reward; it is not mentioned in the paper.** No heading/yaw-angle term.
- **Absent:** seed key in Track.yaml; how ∞ is computed; whether the 3 seeds were evaluated in sim before the random
  pick.
