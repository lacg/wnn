# Yuan et al. 2022 — safe-control-gym: a Unified Benchmark Suite for Safe Learning-based Control and RL

Zhaocong Yuan, Adam W. Hall, Siqi Zhou, Lukas Brunke, Melissa Greeff, Jacopo Panerati, Angela P. Schoellig.
arXiv:2109.06325 (IEEE letter). PDF: `papers/yuan2022_safe_control_gym.pdf`.

**Relevance.** This is a standard benchmark suite that covers BOTH stabilization (setpoint) and trajectory tracking for a
Crazyflie-modeled quadrotor (plus cart-pole), with a shared RMSE metric. It is the most direct "adopt-a-protocol"
candidate for comparability with control + RL baselines (PID, LQR, GP-MPC, PPO, SAC). Regime: PyBullet sim, 1-D/2-D
quadrotor in the paper's results.

## Verbatim extraction
- "our framework currently supports two control tasks: stabilization and trajectory tracking. For stabilization,
  safe-control-gym provides an equilibrium pair for the system, xref, uref. For trajectory tracking, we include a
  trajectory generation module capable of generating circular, sinusoidal, lemniscate, or square trajectories. The
  module returns references xref_i, uref_i ∀i ∈ {0, . . , L}, where L is the number of control steps in an episode."
- Metric: "Evaluation cost is the RMSE with respect to the target state(s) ... in 2D quadrotor tracking, the RMSE only
  includes the x and z component of the state."

## Absent
- The paper does not print default trajectory sizes, periods or speeds (they live in YAML configs, not read here).
- No waypoint-with-acceptance-radius task. No targets-per-time metric. No real-hardware tracking numbers in this paper.
