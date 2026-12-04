# Eschmann, Albani, Loianno 2024 — Learning to Fly in Seconds

Eschmann, J., Albani, D., Loianno, G. *Learning to Fly in Seconds.* arXiv:2311.13081v2 (rev. 08 Apr 2024;
"Accepted April, 3, 2024" — IEEE RA-L). https://arxiv.org/abs/2311.13081
Local PDF: `papers/eschmann2024_learning_to_fly_in_seconds.pdf`.

**Relevance.** RL sim-to-real on a 27 g Crazyflie with a deliberately SLOW motor model. **Regime:** an
ASSUMED simulator constant chosen for transfer, not a measurement.

## Verbatim extraction (§IV)
- "Common values for the RC equivalent time constant (1 − e−1 ≈ 63% step response) are between **0.05 s and
  0.25 s**. We empirically find **0.15 s** to be suitable for Sim2Real transfer which is also supported by the
  manufacturers measurements" (footnote → Bitcraze M1 step-response PNG).
- Transfer is "without domain randomization" of the motor constant.

**Derivation (ours):** 0.15 s is τ (63%), so T_ours = 4 × 0.15 = **0.60 s** — beyond our T=0.30 axis.
Note the same group's later flight-data fit gives τ = 0.072 s (eschmann2024_sysid_motor_delays.md).

## Absent
- No citation for the 0.05–0.25 s range; no numbers read from the manufacturer plot; no DR on τ;
  no CF version/brushed label (mass 27 g only).

## Addendum 06/11/2026 — action space, action history, ablation (for the CTBR-vs-motor decision)
- Output level: "RPM setpoints as a = {ωsp1 , ωsp2 , ωsp3 , ωsp4 } which places our policy/controller on
  the lowest order (level 5.1)". Their taxonomy places CTBR at 3.1 with "only one domain parameter (mass)";
  "the reality gap and complexity of the system greatly increases towards the lowest levels like 5.1".
- Motor lag handling: "these delays lead to actions only impacting the state after 5 to 25 control steps.
  To mitigate this large level of partial observability, we add a history of control actions to the
  actor's observation." Actor obs "18+NH ·4 dimensional"; critic (asymmetric) sees true RPMs. NH value
  not found in the main text.
- Transfer claim: "Sim2Real transfer without domain randomization".
- Table II ablation (component REMOVED; real-world # successful / mean xy error e [m]):
  All components 10/10 0.26 (pos @300k), 10/10 0.34 (pos @3M), 10/10 0.27 (traj @3M);
  **Action History 5/10 1.18; 5/10 0.63; 0/10 ∞**; **Rotor Delay 0/10 ∞; 0/10 ∞; 0/10 ∞**.
  Text: "training without simulating the rotor delay leads to no usable policy … not including the action
  history … considerable drop in reliability and positional accuracy".
- Table III (real Lissajous, RMSE e [m], slow/normal/fast): PID 0.23/0.72/0.88; Geometric 0.06/0.16/0.36;
  INDI 0.21/1.13/1.04; Ours 0.08/0.17/0.24.

## Policy selection & result counting (04/12/2026)
Read in this run from the local PDF.
- **Checkpoint.** Fixed step checkpoints: Table II "Checkpoint [steps] 300 000 / 3 000 000"; §VI: "we execute the
  resulting policy after 300 000 and 3 000 000 steps of training". No best-checkpoint selection.
- **Seeds & reporting (no cherry-pick).** §VI: "We train each configuration for up to 3 000 000 steps using 50
  different initial seeds each." Sim metrics (Fig. 3/4, Table II R and N) = µ and σ / mean over 50 seeds, with "a
  moving average over the previous 10 evaluations ... every 1000 steps". Real world: "using the first 10 different
  seeds of each configuration"; Table II caption: "statistics over 10 flights of the real quadrotor with policies from
  different seeds each (no cherry-picking, seeds are the first 10 of the 50 trained in simulation)"; reports mean e,
  median e_med, minimum e_min. BUT Table III (Lissajous vs baselines) uses the configuration chosen because it "gives
  the lowest tracking error among the tested seeds" (§VI end of ablation) — config chosen on the real test, and the
  number of flights/seeds behind the single "Ours" row is NOT stated.
- **Failure.** Training: "if the agent crashes or flies away from a tight box around the origin, the episode is
  terminated" (box size not in main text). Real: "#" column = "successful flights (without crashing)"; tracking: "we
  complete 4 subsequent cycles or report a failed attempt if the quadrotor crashes beforehand". No attitude limit.
- **Crash handling in error.** Table II shows "∞" when 0/10 succeed, and rows with 1/10 success print e = e_med = e_min
  (e.g. Curriculum 1/10: 0.18/0.18/0.18) → errors are over SUCCESSFUL flights only (MY inference from the table; not
  stated). Best values "awarded provided that at least 5/10 of the runs/seeds ... are successful".
- **Tracking metric.** Table III: "e (RMSE including z in meter) and e_xy (RMSE excluding z)"; Table II: e is "position
  error (in the xy-plane)".
- **Reward attitude term.** §IV: r = −C_rp‖p‖² − C_rq(1 − q_w²) − C_rv‖v‖² − C_rω‖ω‖² − C_ra‖a − C_rab‖² + C_rs —
  includes an orientation term (1 − q_w²) (constants in supplementary, not read).
