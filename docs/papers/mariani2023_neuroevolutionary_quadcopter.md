# Mariani & Fiori 2023 — Neuroevolutionary controller for a quadcopter drone

Mariani, M., Fiori, S. *Design and Simulation of a Neuroevolutionary Controller for a Quadcopter Drone.*
Aerospace 10(5):418, 2023 (MDPI, open access). https://www.mdpi.com/2226-4310/10/5/418. Local PDF:
`papers/mariani2023_neuroevolutionary_quadcopter.pdf`. Read 03/12/2026.

**Relevance.** The closest analogue to our setting: a GA (not RL) evolving an MLP quadcopter controller,
with crash and tilt-limit handled in the fitness. **Regime:** simulation only, target reaching / path
following, MLP weights + normalizer evolved directly.

## Verbatim (§3.4.3, §4)
- Crash handling in simulation: "If an individual reaches a quota z of less then 0 m from the ground ...
  considered as crashed and its state will not be updated any longer ... One such safety measure is
  necessary, otherwise quadcopters will not evolve to avoid crashing to the ground. In addition, such a
  mechanism speeds up the evaluation process".
- Eq. (16) cost C = C_ξ + C_η + C_η̇ + C_κ: C_ξ = Σ‖e_pos(k)‖Δt (target-reaching); C_η = Σ c_η(k)Δt with
  c_η(k) = c_η "if |φ| ≥ η_MAX or |θ| ≥ η_MAX (attitude limits exceeded)", 0 otherwise; C_η̇ = Σ f(η̇)Δt
  with f = sgn(x)log(1+|x|); C_κ = Σ c_κ(k)Δt with κ "if z(k) ≤ 0 (quadcopter has crashed)" — encodes
  "whether a quadcopter has ever crashed and, if it has, how long it had flown safely". "κ is a constant
  taking a large value, since the avoidance of crashing is a crucial requisite and the related cost
  component must stand predominantly when non-zero."
- "The ideal value η_MAX ranges between π/6 rad and π/4 rad."
- Parameters: "p = 150, k_MAX = 10/Δt, ... n_T = 5, n_P = 10, m_r = 0.85, η_MAX = π/3, c_η = 200,
  κ = 200." Selection: tournament-inspired pool n_T, elitism n_P.
- [derived] With κ = 200 per second of post-crash time and C_ξ weight 1 (m·s), an episode of 10 s that
  crashes at t_c adds 200·(10 − t_c) — the crash penalty scales with time-not-survived.

## Absent
- No Deb feasibility rules / hard gate (penalties are additive). No weight sweep reported for c_η or κ.
- No real hardware.
