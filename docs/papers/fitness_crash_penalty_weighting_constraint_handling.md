# SURVEY — crash / loss-of-track penalties, tracking-vs-attitude weights, and feasibility gates (read 03/12/2026)

Asked for: GA fitness design for the WNN quadrotor figure-8 tracker (ZRank aggregate + Deb-style
stable/err gate). Every value below was read in this run from the local PDF (pdftotext or page image)
or from the cited source file. Anything I DERIVED is marked **[derived]** with the formula.

## A+B. Learned quadrotor controllers — objective, crash handling, weights

### Eschmann, Albani, Loianno 2024 — Learning to Fly in Seconds (RA-L 9(7)), arXiv:2311.13081
Local: `papers/eschmann2024_learning_to_fly_in_seconds.pdf`. Regime: SAC/TD3 off-policy, sim → real
Crazyflie 2.1, RPM outputs, position task; figure-8 tracking is done by shifting the setpoint.
- Paper §IV: "We use a negative squared cost with an additive constant incentivizing survival to mitigate
  the 'learning to terminate' problem [34]"
  r = −Crp‖p‖² − Crq(1 − qw²) − Crv‖v‖² − Crω‖ω‖² − Cra‖a − Crab‖² + Crs.
  "a simple curriculum that is transitioning from an initial set of constants Cinit,* to a more restrictive
  Ctarget,* (punishing position errors and particularly control actions more harshly)... Every 100 000
  steps the weights are adjusted by multiplying them by the Cp* factors".
- Constants are NOT in the paper (supplementary). Read from the released code instead
  (github.com/arplaboratory/learning-to-fly @ d07592d5, 2025-05-22;
  `include/learning_to_fly/simulator/parameters/reward_functions/default.h`, selected in
  `src/config/parameters.h`):

  | field | initial (`reward_squared_position_only_torque`) | target (`..._curriculum_target`) |
  |---|---|---|
  | scale | 0.5 | 0.5 |
  | constant (survival) | 2 | 2 |
  | termination penalty | 0 | 0 |
  | position | 5 | 40 |
  | orientation (1 − qw²) | 5 | 5 |
  | linear_velocity | 0.01 | 1.00 |
  | angular_velocity | 0 | 0 |
  | action (‖a − 0.334‖²) | 0.01 | 1.00 |

  Code: if terminated, `reward = termination_penalty` (=0); else `reward = −scale·weighted_cost + constant`.
  Termination (`termination::fast_learning`): position 0.6, linear velocity 1000, angular velocity 1000.
  ENVIRONMENT_STEP_LIMIT = 500.
- [derived] position:orientation weight ratio 5:5 = 1:1 initial → 40:5 = 8:1 target.
- Evaluation: "We believe the episode length is a more understandable measure than the return because if
  the agent crashes or flies away from a tight box around the origin, the episode is terminated."
  Table II reports "# = number of successful flights (without crashing)" SEPARATELY from position error;
  crashed configurations get e = ∞. Table III (real, Lissajous figure-8): Ours e 0.08/0.17/0.24 m
  (T = 15/5.5/3.5 s); "∞" = crashed.

### Eschmann et al. 2025 — RAPTOR foundation policy, arXiv (Science Robotics supp.)
Local: `papers/eschmann2025_raptor_foundation_policy.pdf`. Regime: 1000 SAC teachers in L2F sim, distilled.
- Eq. (1), Materials and Methods: r(st, at, st+1) = −‖p‖ 2 − 0.2·arccos(1 − |qz|) − ‖at − at−1‖ 2 + 1.5
  − 100·1[terminal(st+1)]  (exponent/subscript "2" ambiguous in the extracted layout).
- "D is the termination relation that includes all states outside 20·l_arm m, 2 m/s, 35 rad/s".
- "We tuned the reward function for reliable training, particularly the survival bonus and the
  termination penalty." Changes vs L2F: "Adjusting the reward function, adding a penalty for termination
  and for the action derivative"; "Removing the curriculum".
- Uses episode length as the learning-curve metric ("more robust to the variation in quadrotor dynamics
  than the return").

### Kaufmann et al. 2023 — Swift, champion-level racing (Nature 620), local PDF
Regime: PPO, racing (progress objective, not tracking).
- Eq. (7) r = r_prog + r_perc + r_cmd − r_crash; r_crash = 5.0 "if pz < 0 or in collision with gate",
  else 0; "If r_crash is triggered, the training episode ends."
- Extended Data Table 1a: λ1 1.0, λ2 0.02, λ3 −10.0, λ4 −2e-4, λ5 −1e-4. Episodes of 1,500 steps.
- Evaluation reports lap time + "Completion in %" separately.

### Song, Romero, Müller, Koltun, Scaramuzza 2023 — Reaching the limit (Science Robotics), local PDF
- Eq. (5) r(k) = ‖g_k − p_{k−1}‖ − ‖g_k − p_k‖ − b‖ω_k‖, b = 0.01; "a penalty (r(k) = −10.0) is imposed
  when the vehicle experiences a collision"; "+10.0 upon finishing the race". RL trajectory-tracking
  variant uses "same quadratic cost formulation with the same cost matrix as in MPC".

### Kaufmann et al. 2022 — Benchmark of learned control policies (ICRA), local PDF
Regime: PPO, agile TRAJECTORY TRACKING (closest RL analogue to ours).
- Eq. (5) r_t = −(x − x_ref)ᵀQ(x − x_ref) − (u − u_ref)ᵀR(u − u_ref) − r_crash.
- Q = diag{0.1·1_{3×1}, 0.02·1_{9×1}, 0.002·1_{3×1}, 0.01·1_{3×1}}, R = diag{0.001·1_{4×1}}
  (state = pos, rotation matrix, vel, body rate). "The episode is terminated when the quadrotor crashes
  (i.e. pz ≤ 0.0) with a reward of r_crash = −500." Results tables print "crash" instead of an error.
- [derived] per-element pos:attitude weight 0.1:0.02 = 5:1.

### Hwangbo, Sa, Siegwart, Hutter 2017 — Control of a quadrotor with RL (RA-L), local PDF
- Eq. (9) cost r_t = 4×10⁻³‖p‖ + 2×10⁻⁴‖a‖ + 3×10⁻⁴‖ω‖ + 5×10⁻⁴‖v‖. "Only the position has a high cost
  coefficient since that is what we care about the most. We roughly set the rest of the coefficients such
  that the other cost terms have about one tenth of the magnitude of the position error." γ = 0.99.
- No crash/termination penalty stated in the text read. No attitude term.

### Molchanov et al. 2019 — Sim-to-(Multi)-Real (IROS), local PDF
- Eq. (14) c_t = (‖e_p‖² + α_v‖e_v‖² + α_ω‖e_ω‖² + α_a‖a‖² + α_R cos⁻¹((Tr(R) − 1)/2)) dt.
- Table III SWEEP (hover; RotorS sim and real CF): α_ω 0.00 → "Training failed"; 0.05 → "No Takeoff"
  (sim); 0.10 → e_h 0.05/0.09 m; 0.25 → 0.05/0.21; 0.50 → 0.08/0.30; 1.00 → "Training failed";
  α_R 0.25 / 0.50 rows also tested. Chosen: "α_ω = 0.1, α_a = 0.05 (and α_R = α_v = 0)". Adding α_R
  "improves position and angular errors in simulation, but results in slightly larger position errors on
  the physical quadrotor".
- Seed selection: "the two best seeds according to the average ... sum-over-trajectory Euclidean distance
  cost", then visual inspection for smoothness. Episodes 7 s. NO crash/termination penalty stated.
- Figure-8 eval: 5.5 s, up to 1.6 m/s, 5.4 m/s², 24 deg roll.

### Zhang et al. 2022 — Single near-hover controller (local PDF)
- Reward terms: angular-velocity tracking −‖ω − ω_des‖, thrust tracking −‖c − c_des‖, oscillation
  −‖m_t − m_{t−1}‖, "Survival Reward: δt"; "The scaling factor of each reward term is 0.01, 0.02, 0.0002,
  1 respectively." "Each RL episode lasts for a maximum of 5s ... with early termination if the quadcopter
  height drops below 2cm."

### Chen et al. 2025 — SimpleFlight (local PDF)
- r = r_task + λ r_smooth, both "normalize[d] ... to the range [0, 1], allowing λ to represent the
  relative weight"; λ swept (Fig. 4): "For λ = 0.2, not all fast trajectory experiments are successful";
  "larger λ can degrade tracking performance due to restricted agility, while smaller λ may lead to
  unstable flight ... we set λ = 0.4". Smoothness-term form chosen by grid search.
- No crash penalty / termination term found in text read.

### Huang et al. 2023 — DATT (local PDF)
- Eq. (3b) r = ‖p − p_d‖ + 0.5‖ψ‖ + 0.1‖v‖ (as printed; position weight 1). No crash term in the
  reward; tables print "crash" for failed runs.

### de Eduardo et al. 2022 — robust low-level SAC controller (arXiv:2210.02964), local PDF
- Eq. (10) r = −80 if terminal (crosses environment boundary); else −1.0·√(px²+py²+pz²) − 0.1·√(θ²+φ²)
  − 0.5·√ψ². "The weight factors ... were found by manual tuning, where we did not want the angle terms
  to dominate the final reward too much." Root error chosen over quadratic in preliminary tests.
- EVOLUTIONARY baseline in same paper: PID gains tuned by CMA-ES (1000 iterations, σ 2.0); fitness
  "average sum of position and attitude errors ... If the quadrotor crosses the environment boundary or
  destabilizes, the performance score is 80, instead." Stability judged by RMSE of angles/rates < 0.15
  (rad, rad/s) "defined by manual tuning".

### Mariani & Fiori 2023 — Neuroevolutionary controller for a quadcopter (Aerospace 10, 418)
See `mariani2023_neuroevolutionary_quadcopter.md`. GA cost C = C_ξ + C_η + C_η̇ + C_κ; crash and
tilt-limit are ADDITIVE time-integrated penalties (κ = 200, c_η = 200, η_MAX = π/3), not a gate.

### Kaufmann et al. 2020 — Deep Drone Acrobatics (RSS), arXiv:2006.05768
See `kaufmann2020_deep_drone_acrobatics.md`. Imitation (DAgger) of an MPC expert — NO reward/crash
term; success rate reported as a separate metric.

## C. Constraint handling in EAs

See `runarsson2000_stochastic_ranking.md`, `coellocoello2002_constraint_handling_survey.md`,
`mezuramontes2011_constraint_handling_survey.md`.

## Absent / not verified in this run
- Deb 2000 (CMAME 186:311-338) primary NOT READ (core.ac.uk 403; IAS repository 404; no OA copy via
  Unpaywall). Its three rules are quoted from Coello 2002 and Mezura-Montes 2011.
- Takahama & Sakai ε-constrained primaries NOT READ; described only via Mezura-Montes 2011 §3.3.
- L1Quad (Wu 2023): adaptive control, no learned objective — not applicable to A/B (crashes are marked in
  result tables only).
- OmniDrones, Neuroflight not re-read for this question.
- No controller-evolution paper using Deb's feasibility rules or a HARD stability gate was found (one
  targeted search; the GA/ES controller papers read use additive penalties or a fixed failure score).
- No paper read normalizes/z-scores fitness terms across a population (SimpleFlight normalizes each term
  to [0, 1] per step; nothing rank-based).
