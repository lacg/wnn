# Paper library index

PDFs live in `papers/` (gitignored, local); extractions live here (committed).
Convention: `<firstauthor><year>_<slug>` for both. Maintained by the paper-scout
agent (.claude/agents/paper-scout.md) and by hand.

- [Molchanov et al. 2019 — Sim-to-(Multi)-Real](https://arxiv.org/abs/1903.04628) —
  PDF: `papers/molchanov2019_sim_to_multi_real.pdf`. Plant-DR Table I; motor lag
  T=0.15s = 2% SETTLING time (eq 7-8; τ=T/4=37.5 ms), DR U(0.1,0.2), nominals from Förster [8]; OU motor noise; 20%-helps/30%-hurts DR finding; NO obs delay/dropout/
  torque bias. Extraction: docs/disturbance_param_sources.md (S1).
- [Panerati et al. 2021 — gym-pybullet-drones](https://arxiv.org/abs/2103.02142) —
  PDF: `papers/panerati2021_gym_pybullet_drones.pdf`. System-identified aero
  (drag/ground effect/downwash); ground-truth obs, NO sensor pathology; motors
  near-instantaneous. Extraction: docs/disturbance_param_sources.md (S3).
- [RotorS ADIS16448 IMU defaults](https://github.com/ethz-asl/rotors_simulator)
  (`component_snippets.xacro`) — gyro density 0.0003394 rad/s/√Hz, turn-on bias
  0.0087 rad/s, accel density 0.004 m/s²/√Hz. Extraction:
  docs/disturbance_param_sources.md (S2). No local PDF (source file).
- [Dryden MIL-F-8785C (MathWorks doc)](https://www.mathworks.com/help/aeroblks/drydenwindturbulencemodelcontinuous.html)
  — σ_w=0.1·W20; light/moderate/severe = 15/30/45 kt at 20 ft. Extraction:
  docs/disturbance_param_sources.md (S4). No local PDF (web doc).
- [arXiv:2603.02114 — thermal-inertial odometry](https://arxiv.org/html/2603.02114v1)
  — NUC outage "250 ms to 1 s"; NUC deferral scheduler >5 m/s. Extraction:
  docs/disturbance_param_sources.md (S5). PDF not stored (HTML read).
- [Förster 2015 — Crazyflie 2.0 system identification (ETH BSc)](forster2015_crazyflie2_sysid.md) —
  load-cell + wind-tube rotor drag: Kaero xy −9.1785e-7 kg/rad × ΣΘ̇ → k_d ≈ 0.25 1/s at 28 g hover (derived).
- [Folk 2026 — wind inference PhD (arXiv 2604.00343)](folk2026_wind_inference_thesis.md) —
  free-flight CF2.1-Brushless 57 g: kd 5.09e-6 N·s²/(m·rad) → k_d ≈ 0.65 1/s (derived).
- [Luis & Le Ny 2016 — nanoquad trajectory controller](luis2016_nanoquad_trajectory_controller.md) —
  CF2.0 hover 16073 rpm at 33 g; NO translational drag term.
- [Faessler et al. 2018 — rotor-drag flatness (RA-L)](faessler2018_rotor_drag_flatness.md) —
  610 g / 6-inch quad: dx 0.43–0.54, dy 0.24–0.39 s⁻¹ (model form reference, not micro).
- [Gräfe et al. 2026 — How to Model Your Crazyflie Brushless (ICRA'26)](grafe2026_model_crazyflie_brushless.md) —
  MEASURED CF Brushless (44 g) motor τ = 50 ms (in-flight IR rpm, first-order on Ω) → T_ours = 0.20 s; DR ±20%.
- [Eschmann et al. 2024 — sysid subject to motor delays (arXiv 2404.07837)](eschmann2024_sysid_motor_delays.md) —
  27 g CF2.1 flight-fit τ = 0.072 s (rpm inferred), 3.35 kg quad τ = 0.065 s → T_ours ≈ 0.29 / 0.26 s.
- [Eschmann et al. 2024 — Learning to Fly in Seconds (arXiv 2311.13081)](eschmann2024_learning_to_fly_in_seconds.md) —
  ASSUMED sim τ = 0.15 s ("common" 0.05–0.25 s, uncited) → T_ours = 0.60 s.
- [Bitcraze 2015 — CF2.0 M1 step response plot](bitcraze2015_m1_step_response.md) —
  brushed 0→100→0% PWM: digitised τ_rise ≈ 0.064 s, τ_fall ≈ 0.23–0.26 s (coast); Greiff 2017 J−/J+ ≈ 4.2.

### Action space / cascade (CTBR vs motor commands) — added 06/11/2026
- [Kaufmann 2022 — Benchmark of learned control policies (ICRA'22)](kaufmann2022_benchmark_learned_control_policies.md) — SRT vs CTBR vs LV; SRT crashes under BEM+20 ms delay, undeployable at 60 ms real latency; CTBR wins.
- [Kaufmann 2023 — Swift champion drone racing (Nature)](kaufmann2023_swift_champion_drone_racing.md) — CTBR → Betaflight PID, 100 Hz policy, previous action in obs.
- [Hwangbo 2017 — Quadrotor control with RL (RA-L)](hwangbo2017_quadrotor_control_rl.md) — state→rotor thrust, NO motor model, 7 µs/step; motor dynamics named as top sim gap.
- [Molchanov 2019 — Sim-to-(Multi)-Real (IROS)](molchanov2019_sim_to_multi_real.md) — direct thrusts, memoryless MLP, T=0.15 s U(0.1,0.2); w/o-delay 0.21 m vs 0.19 m.
- [Eschmann 2024 — Learning to Fly in Seconds (RA-L)](eschmann2024_learning_to_fly_in_seconds.md) — addendum: RPM output + action history; no-history 0/10 traj, no-rotor-delay 0/10.
- [Ferede 2023 — E2E RL vs CTBR→INDI (arXiv 2311.16948)](ferede2023_e2e_time_optimal_quadcopter.md) — motor-level beats INDI by 0.17 s real but with measured RPM in obs; bigger sim-real gap.
- [Zhang 2022 — single near-hover controller, RMA (arXiv 2209.09232)](zhang2022_single_nearhover_controller.md) — classical CTBR outer → learned motor-speed inner + 400-step history adaptation.
- [O'Connell 2022 — Neural-Fly (Sci. Robotics)](oconnell2022_neural_fly.md) — learned outer loop over PX4 attitude PID; −66% vs nonlinear, −35% vs INDI in wind.
- [Shi 2019 — Neural Lander (ICRA'19)](shi2019_neural_lander.md) — SN-DNN residual force in position loop; z err 0.13 m → 0.
- [Koch 2019 — Neuroflight (arXiv 1901.06553)](koch2019_neuroflight.md) — 1344-weight NN rate loop on STM32F722 at 2 kHz; argues RPM input hurts transfer (Δe input: −45.07% error in sim).
- [Kresse 2026 — Differentiable Weightless Controllers (ICML'26)](kresse2026_differentiable_weightless_controllers.md) — LUT/thermometer policies, MuJoCo only, 2–3 cycles, ~2 nJ/action on Artix-7.

### NN drone-controller landscape survey — added 19/11/2026
- [SURVEY — how NN quadrotor controllers treat the classical stack](nn_drone_controller_survey.md) — 20-row table + 4 positioning answers; hybrid is the norm; nobody claims multiplier-free flight control.
- [Song 2023 — RL vs optimal control racing (Sci. Robotics)](song2023_optimal_control_vs_rl_racing.md) — "neural network controller" = 2×256 MLP → CTBR → unnamed low-level loop, Vicon+EKF; 100% vs 20% success (realistic sim).
- [Tagliabue 2022 — tube-MPC imitation (arXiv 2109.09910)](tagliabue2022_tube_mpc_imitation.md) — DAgger/BC of RTMPC, 2×32 MLP → thrust+tilt → classical attitude loop; 1.66 ms on TX2 vs 55.3 ms MPC.
- [Stroobants 2025 — Neuromorphic attitude estimation and control (RA-L)](stroobants2025_neuromorphic_attitude_estimation_control.md) — SNN on Teensy 4.0 at 500 Hz, 3.03° vs PID 2.67°; 7,500 additions vs PID 28 add + 52 mult.
- [TinyMPC (arXiv 2310.16985)](alavilli2024_tinympc.md) — non-NN comparator: MPC at 500 Hz, N=15 on STM32F405 within 2 ms.
- [Paredes-Vallés 2024 — Fully neuromorphic vision and control (Sci. Robotics)](paredesvalles2024_fully_neuromorphic_flight.md) — Loihi 200 Hz, 27 µJ/inference, outputs thrust+attitude to PX4.
- [Ferede 2025 — One Net to Rule Them All (ICRA'25)](ferede2025_one_net_to_rule_them_all.md) — 3×64 MLP → motor commands at 1000 Hz on STM32H743; EKF+mocap.
- [Ferede 2023 — G&CNet end-to-end optimal control (arXiv 2304.13460)](ferede2023_e2e_nn_quadcopter_control_gcnet.md) — "end-to-end" = no inner loop; 3×120 MLP → rpm; onboard moment estimate fed as INPUT.
- [Eschmann 2024 — RLtools (JMLR)](eschmann2024_rltools.md) — 13→64→64→4 MLP: 293 µs (optimized) / 743 µs (generic) on Crazyflie STM32F405.
- [Mysore 2021 — How to Train your Quadrotor / RE+AL](mysore2021_how_to_train_your_quadrotor.md) — real rate-loop MAE 4.20 deg/s vs PID 5.01; 5.86 A vs 8.07 A.
- [Cobo-Briesewitz 2026 — Learned INDI (L4DC'26)](cobobriesewitz2026_learned_indi.md) — 19→24→24→6 MLP = 203 µs on Crazyflie 2.1; hybrid NN+INDI.
- [Survey — rate tracking error / inner-loop integrator as learned-controller input](rate_error_input_survey.md) — rate error fed only by policies that REPLACE the rate loop (GymFC/Neuroflight); none over a firmware PID; Saj 2026 GRU reads inner-loop PWM.

### Robustness / model-mismatch protocols — added 28/11/2026
- [Peng 2018 — Sim-to-Real with Dynamics Randomization](peng2018_sim_to_real_dynamics_randomization.md) — joint per-episode DR (log-uniform mass/damping), sim eval = training dist (100 eps, 4 seeds), OOD = real robot; Table III fixed-param TRAIN ablation.
- [Tobin 2017 — Domain Randomization (visual)](tobin2017_domain_randomization.md) — textures/lighting/camera only; NO dynamics randomized.
- [Wu 2023 — L1Quad](wu2023_l1quad.md) — 11 uncertainty types one at a time on real 0.62 kg quad; 100–500 g weight × speed RMSE sweep in appendix.
- [Eschmann 2025 — RAPTOR foundation policy](eschmann2025_raptor_foundation_policy.md) — 1000 sampled quads (t2w U(1.5,5), T_m↓ U(0.03,0.3)); OOD = t2w≈12, flexible frame, mixed props.
- Zhang 2022 + Molchanov 2019 notes: robustness-protocol addenda appended (Zhang Table I train vs test = endpoints ×0.8/×1.2, joint, 100 eps).
- [Taffanel 2021 — Lighthouse accuracy/precision](taffanel2021_lighthouse_positioning.md) — onboard LH1/LH2 vs Qualisys: Euclid err 2–4 cm (§V) / ~1 cm (§VI, inconsistent); EKF jitter 3.9/0.7 mm; no latency.
- [Preiss 2017 — Crazyswarm](preiss2017_crazyswarm.md) — mocap→radio→CF latency measured (8–23 ms est. +3 ms; 26 ms @49 CFs); 100 Hz broadcast; hover err vs update rate Table II.
- [Zhao 2022 — UTIL UWB TDOA dataset](zhao2022_util_uwb_tdoa_dataset.md) — Crazyflie-Bolt UWB TDoA2/3 vs Vicon, OFFLINE ESKF 3-D RMSE ~0.10–0.15 m LOS, 0.2–0.9 m cluttered.
- [Greiff 2017 — Crazyflie thesis §6.5 flow+laser EKF](greiff2017_crazyflie_modelling_control_thesis.md) — hover √V[z] 1.6 cm (flow+laser) vs 5.2 cm (UWB); xy drift linear but unquantified.
- [Yu 2025 — TinySense](yu2025_tinysense.md) — stock CF2.0 + Flow deck v2 EKF vs OptiTrack: vx RMSE 0.075 m/s, z RMSE 0.021 m; baro (TinySense) z 0.136 m.
- [Brunacci 2026 — Fly, Track, Land](brunacci2026_fly_track_land_magnetic.md) — CF2.1 Flow deck v2 EKF hover 3-D RMSE mean 3.72 cm; 0.6 m out-and-back → >0.5 m error, 0/5.
- [Bitcraze firmware estimator noise defaults](bitcraze_firmware_estimator_noise_defaults.md) — flow std 2.0 px @~100 Hz, ToF 40 Hz exp-std model, extPosStdDev 0.01 m (tuning, not measured).

### Goal-following task benchmarks (trajectory vs waypoint) — added 01/12/2026
- [SURVEY — goal-following tasks in learned quadrotor control](goal_task_benchmark_survey.md) — 19 papers + 3 suites: trajectory tracking primary in 12/19, fig-8 in 11/12; CF lineage = Lissajous [cos 2πt/T, ½ sin 4πt/T], T 15/5.5/3.5 s.
- [Chen 2025 — SimpleFlight (RA-L)](chen2025_simpleflight.md) — CF2.1 benchmark suite: fig-8 ×3 speeds, polynomial, pentagram, zigzag; MED xy; Fly/DATT baselines.
- [Huang 2023 — DATT (CoRL)](huang2023_datt.md) — CF2.1 RL tracking of random polynomial + zigzag (waypoints in ±1 m, 0.5–1.5 s legs); mean err, yaw ref 0.
- [Eduardo & Caarls 2022 — SAC waypoint controller (arXiv 2210.02964)](eduardo2022_robust_lowlevel_controller_sac.md) — sim-only waypoint protocol: start ≤1 m, accept 0.15 m + att RMSE <0.15; settling time / success %.
- [Torrente 2021 — Data-driven GP-MPC (RA-L)](torrente2021_data_driven_mpc.md) — 0.8 kg: random/circle/lemniscate, RMSE vs vpeak 4–12 m/s.
- [Salzmann 2023 — Real-time Neural MPC (RA-L)](salzmann2023_real_time_neural_mpc.md) — circle + lemniscate, mean Euclidean dist, vmax to 18.1 m/s.
- [Bauersfeld 2021 — NeuroBEM (RSS)](bauersfeld2021_neurobem.md) — closed-loop RMSE on lemniscate/slanted circle/random points, racing-class speeds.
- [Yuan 2022 — safe-control-gym](yuan2022_safe_control_gym.md) — suite: stabilization + tracking (circle/sinusoid/lemniscate/square), RMSE; defaults not in paper.
- [Xu 2023 — OmniDrones](xu2023_omnidrones.md) — suite: Hover/Track/FlyThrough/Formation categories; specs only in docs.
- [Bitcraze crazyflie-firmware — stock PID POSITION controller @654832287780 (=2026.08)](crazyflie_position_pid_firmware.md) —
  cf21bl: pos kp 2.0 (z ki 0.5) → vel cap 1.1 m/s; vel kp 25 ki 1 (z ki 15) → ±20° per axis; thrust base 30000/min 20000; 100 Hz; NO vel/acc FF on modeAbs.

### Tracking attitude reference + tilt limit — added 01/12/2026
- [SURVEY — attitude-reference map and tilt limit in quadrotor tracking](tracking_attitude_ref_and_tilt_limit.md) — every geometric/flatness controller (Mellinger 2011, Lee 2010, Faessler 2018, Sun 2022, Crazyswarm, CF fw Mellinger/Lee/Brescianini) uses the EXACT z_B = a/‖a‖ map; NO hardware tracking paper reports attitude error (position RMSE only); NO explicit tilt clamp except CF PID ±20°/axis; CF fig-8 peaks 20° (Crazyswarm), 24° (Molchanov), ~42° DERIVED (Eschmann T=3.5).

### Fitness design: crash penalty, tracking weights, feasibility gates — added 03/12/2026
- [SURVEY — crash/loss-of-track penalties, tracking-vs-attitude weights, constraint handling](fitness_crash_penalty_weighting_constraint_handling.md) — RL: terminate + fixed penalty (Swift −5, Song −10, Kaufmann22 −500, RAPTOR −100, Eduardo −80) usually WITH survival bonus (L2F +2, RAPTOR +1.5, Zhang δt); weights hand-tuned (Hwangbo "one tenth"), one sweep (Molchanov α_ω, SimpleFlight λ).
- [Runarsson & Yao 2000 — Stochastic ranking](runarsson2000_stochastic_ranking.md) — P_f=0 (feasible-first) loses to P_f=0.45 on g03/g04/g05/g11/g12/g13; best 0.4<P_f<0.5.
- [Coello Coello 2002 — constraint-handling survey](coellocoello2002_constraint_handling_survey.md) — Deb rules verbatim; "problems to maintain diversity", needs niching; high penalty can't return to boundary optimum.
- [Mezura-Montes & Coello 2011 — constraint-handling survey](mezuramontes2011_constraint_handling_survey.md) — feasibility rules most popular, "main drawback ... premature convergence"; keep near-feasible infeasibles.
- [Mariani & Fiori 2023 — neuroevolutionary quadcopter controller](mariani2023_neuroevolutionary_quadcopter.md) — GA cost: Σ‖e‖Δt + tilt-limit penalty 200/s (η_MAX π/3) + crash 200/s after crash; additive, no gate.
- [Kaufmann 2020 — Deep Drone Acrobatics](kaufmann2020_deep_drone_acrobatics.md) — DAgger, no crash term; success rate reported separately from error.

### Venue selection, sim-only WNN controller paper (CTRL-167) — added 20/12/2026
- [SURVEY — NN/ML venues for a simulation-only WNN quadrotor-controller paper](ctrl167_nn_ml_venue_survey.md) — sim-only accepted at ICML'26 (DWC, 10 seeds), TNNLS (ILC-SAN, 10 seeds), L4DC'26, ESANN'23; no precedent runs a significance test; ICML'27 22/01/2027, IJCNN'27 31/01/2027, ESANN'27 and L4DC'27 passed. §4 (20/12): drone-control papers at NN/ML venues — nearest is DATT (CoRL'23, planar tracking, force-only DR); no weightless/LUT/quantized drone controller at any NN/ML venue.
- [Souza 2023 — Weightless Q-learning sun tracking (ESANN'23)](souza2023_weightless_qlearning_sun_tracking.md) — Regression-WiSARD Q-learning controller, PVLib sim only, 99.13% of the astro model; no seeds, no stats.
