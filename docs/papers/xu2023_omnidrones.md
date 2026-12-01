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
