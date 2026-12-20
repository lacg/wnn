# CTRL-167 — NN/ML venue survey for a simulation-only WNN quadrotor-controller paper

Compiled 20/12/2026 by the paper-scout agent (Plane CTRL-167). Purpose: pick a neural-network / machine-learning venue
for paper 1 (simulation only: WNN attitude+position controller, DAgger-style imitation + GA connectivity, simulated
CF2.1 Brushless, 35 airframe units x 100 episodes, joint perturbations, hold + figure-8, baselines MPC eq-info /
estimator-fed MPC / PID / LQI / MLP 2x555 / PPO-SimpleFlight, 86-92 KB on STM32H743). Real flight = paper 2 at a
robotics venue.

**Verification rule.** Every fact below was read in this run (20/12/2026) at the URL given, unless tagged
*unverified*. "Search snippet only" = I saw it in a search-engine summary but did not open the page myself, so it is
*unverified*. Deadlines go stale: re-check before acting.

## 1. Precedent papers (2021-2026): neural / spiking / LUT / weightless controllers at NN/ML venues

| # | Paper | Venue, year | Controller type | Sim-only? | Plant | Baselines accepted | Seeds / statistics | Source read |
|---|---|---|---|---|---|---|---|---|
| P1 | Kresse & Lampert, *Differentiable Weightless Controllers: Learning Logic Circuits for Continuous Control*, arXiv:2512.01467 | ICML 2026 (poster, Wed 8 Jul 2026) | LUT / thermometer-encoded weightless policy, RL with surrogate gradients | YES (MuJoCo), plus FPGA synthesis numbers | Ant, HalfCheetah, Hopper, Humanoid, Walker2d | FP SAC policy (1x256 hidden, CleanRL); QAT 2-3-bit net (Kresse & Lampert L4DC 2026); FP DDPG/PPO in appendix | "For each configuration, we train 10 models with different random seeds."; Table 1 median with 25%/75% quantiles; Table 3 mean ± std; NO statistical test | https://arxiv.org/html/2512.01467v2 ; https://icml.cc/virtual/2026/poster/62491 |
| P2 | Kresse & Lampert, *Learning Quantized Continuous Controllers for Integer Hardware*, arXiv:2511.07046 | L4DC 2026, PMLR 331:1857-1874 | 2-3-bit quantized MLP policy, FPGA (Artix-7) | YES for control (MuJoCo); FPGA latency/energy measured | 5 MuJoCo tasks | FP32 policies; a quantized reference | not read beyond abstract (*unverified*) | https://proceedings.mlr.press/v331/kresse26a.html ; https://arxiv.org/abs/2511.07046 |
| P3 | Chen, Peng, Huang, Tian, *Fully Spiking Actor Network with Intra-layer Connections for RL* (ILC-SAN), arXiv:2401.05444 | IEEE TNNLS (footnote: "received final approval for publication as a [Regular Paper]"); volume/DOI not read | Fully spiking actor | YES (OpenAI Gym continuous control; energy only estimated) | Ant-v3, HalfCheetah-v3, Hopper-v3, Walker2d-v3, Humanoid-v3, HumanoidStandup-v2, InvertedDoublePendulum-v2, BipedalWalker-v3 | DAN (deep actor), PopSAN, MDC-SAN, Akl et al., AC-BCQ (numbers copied from paper) | "each of our models is trained for ten rounds, corresponding to ten random seeds"; "average reward over 10 episodes"; Table II "Max average rewards over 10 random seeds" (± undefined; best-checkpoint metric); NO statistical test | https://arxiv.org/html/2401.05444v1 |
| P4 | Souza, França, Lima, *Sun Tracking using a Weightless Q-Learning Neural Network* | ESANN 2023, pp. 327-332 | Regression WiSARD (n-tuple) Q-learning — the only WiSARD-family controller found | YES (PVLib) | single-axis PV tracker | astronomical model + static array only | none: best-hyperparameter rows, no repeats, no error bars | ESANN PDF (local: `papers/souza2023_weightless_qlearning_sun_tracking.pdf`); note `souza2023_weightless_qlearning_sun_tracking.md` |
| P5 | Yang, Dai, Shi, Hsieh, Tedrake, Zhang, *Lyapunov-stable Neural Control for State and Output Feedback*, arXiv:2404.07956 | ICML 2024, PMLR 235:56033-56046 (search snippet for PMLR numbers) | MLP controller + observer with verified Lyapunov certificate | YES (no hardware reported) | pendulum, planar path tracking, **2D quadrotor** (state and lidar output feedback) | DITL, NLC, UNL, LQR | none reported: single certified-ROA plots and runtimes (e.g. "8.9hrs" quadrotor output) | https://arxiv.org/html/2404.07956v2 |
| P6 | Levy, *Robustness Through Simplicity: A Minimalist Gateway to Neurorobotic Flight* | Frontiers in Neurorobotics, 16 Mar 2020 (outside 2021-26 window; listed as the only multirotor precedent found at that journal) | Nengo spiking PID, altitude hold | YES (MulticopterSim) | multicopter, takeoff to altitude | ArduPilot-style altitude hold | "trial experiment", one figure; no seeds, no tests | https://www.frontiersin.org/articles/10.3389/fnbot.2020.00016/full |

Related, NOT at an NN/ML venue (context only):
- Kelly et al., *Evolutionary spiking neural controllers for UAV flight*, ACRA 2025 (robotics conference) — evolved
  10-hidden-neuron SNN, simulation, ANN baseline; runs not stated on the abstract page.
  https://ro.ecu.edu.au/ecuworks2022-2026/9625/
- Chen, Li, Lou, Lin, *Aggressive and robust low-level control and trajectory tracking for quadrotors with deep RL*,
  Neural Computing and Applications 37(3), 2025 (online 18/11/2024; Crossref read:
  https://api.crossref.org/works/10.1007/S00521-024-10675-4). Search snippet says "Extensive simulations and
  real-world experiments" — so NOT sim-only (*unverified*, full text not read).
- Huebotter et al., *SNNs for Continuous Control via End-to-End Model-Based Learning*, arXiv:2509.05356 — sim-only
  (planar arm, simulated Franka), no venue on the arXiv page. https://arxiv.org/abs/2509.05356
- Mariani & Fiori 2023, Aerospace (MDPI) — GA-evolved MLP quadcopter controller, sim only (already in library:
  `mariani2023_neuroevolutionary_quadcopter.md`).
- Statistics reference reviewers at ML venues cite: Agarwal et al., *Deep RL at the Edge of the Statistical
  Precipice*, "Outstanding Paper Award at NeurIPS 2021" — advocates "reporting interval estimates of aggregate
  performance" and "interquartile mean scores". https://arxiv.org/abs/2108.13264

### What the precedents tell us (findings, including absences)
- **Sim-only is accepted** at ICML (P1, P5), L4DC (P2), TNNLS (P3), ESANN (P4) and Frontiers in Neurorobotics (P6).
  None of them was asked (visibly) for hardware. P1 is our closest precedent: weightless LUT controller, sim only,
  ICML 2026.
- **Seeds:** the two ML-venue learned-policy papers with repeated training use **10 seeds** (P1 ICML, P3 TNNLS).
  P4, P5, P6 report no repeats. Our n=3 / n=5 training seeds is below the P1/P3 norm; our 35 units x 100 episodes
  per seed is far more evaluation per seed than any precedent (P1: 1,000 rollouts; P3: 10 episodes).
- **Statistical tests: NONE** of P1-P6 runs a significance test. Aggregates seen: median + IQR (P1), mean ± std
  (P1, P3), best-checkpoint max (P3).
- **No precedent at an NN/ML venue found for a 3-D quadrotor controller evaluated sim-only with drone-specific
  perturbations** (motor wear, mass, lag, latency). P5 is 2-D quadrotor; P6 is altitude-only. No WiSARD-family
  controller on any robot found. That absence is a novelty point and a reviewer-education burden.
- **No TNNLS / Neural Networks / Neurocomputing / NCE / Applied Soft Computing drone-controller paper was verified
  in this run** (searches returned none I could open). TNNLS 2018-2020 quadrotor neural-control papers appear in
  search snippets (e.g. doi 10.1109/tnnls.2019.2900510) — *unverified*, outside the window.

## 2. Venues: facts for the 4-6 best fits

| Venue | Next deadline after 20/12/2026 | Length | Review model | Turnaround | Scope fit for WNN / hardware efficiency | Sources |
|---|---|---|---|---|---|---|
| **ICML 2027** | abstract **14/01/2027**, full paper **22/01/2027** 23:59 AoE; "In no circumstances will extensions be given"; fee by 28/01 | "8 pages for the main paper, with unlimited pages for references, the impact statement, and appendices"; +1 page camera-ready | "double-blind"; two-stage (AC first-stage rejections) | first-stage rejections 23/02/2027; final decisions 03/05/2027; conference 2-4 Aug 2027 (Rio de Janeiro per aggregator, *unverified*) | topics list "reinforcement learning (decision and control, planning, hierarchical RL, robotics, etc.)" and "machine learning systems (... hardware ...)"; P1 precedent. New 2027 rules: mandatory AI-disclosure statement; co-author on ≥3 submissions must review | https://icml.cc/Conferences/2027/CallForPapers ; https://icml.cc/Conferences/2027/Dates ; https://blog.icml.cc/2026/11/24/new-peer-review-policies-for-icml-2027/ |
| **IJCNN 2027** | regular papers **31/01/2027** (submissions open 01/12/2026); time zone not stated | "no more than six (6) pages in the IEEE two-column conference proceedings format" | not stated on CFP (*unverified*) | notification 15/03/2027; camera-ready 12/04/2027; conference 14-18 Jun 2027, Cape Town | CFP topics: §5 "Reinforcement learning for control and decision systems"; §7 "Edge and embedded AI", "Quantization and low-precision neural learning"; §12 neuromorphic/spiking; §18-19 "Robotics", "Neural networks for robotics" | https://ijcnn.org/2027/authors/call-for-papers |
| **IEEE TNNLS** | rolling | over-length charge beyond "10 pages for a full paper ... 6 pages for a brief paper", $200/page; max "15 pages for a regular paper ... 9 pages for a brief paper" (excl. supplementary); IEEE two-column | not stated on the author page (*unverified*) | not stated (*unverified*) | scope: "theory, design, and applications of neural networks and related learning systems"; full papers must "not be of incremental nature, but must present a well-founded and conclusive treatment"; hybrid OA, APC "US$2995 for articles submitted in 2027"; P3 precedent | https://cis.ieee.org/publications/t-neural-networks-and-learning-systems/tnnls (read via curl) |
| **Neuromorphic Computing and Engineering (IOP)** | rolling | not stated on journal page | not stated | "Median time is 8 days before peer review and 52 days after peer review" (to first decision); IF 4, CiteScore 10.4; open access | scope "design, development and application of artificial neural networks and systems ... from both a hardware and computational perspective" — WNN-on-MCU fits; no control precedent found | https://iopscience.iop.org/journal/2634-4386 |
| **Frontiers in Neurorobotics** | rolling | Original Research "maximum word count of 12,000" | not stated on page read | not read | P6 precedent (sim-only multirotor, 2020); APC applies ("A-type article"), amount not read | https://www.frontiersin.org/journals/neurorobotics/for-authors/article-types |
| **ESANN** | ESANN 2027 deadline PASSED ("extended to 25 November 2026"; decisions 22/01/2027; conf 21-23 Apr 2027). Next = ESANN 2028, ~Nov 2027 (*unverified*, inferred from the 2026/2027 pattern) | "must not exceed six pages in length, including figures and references" | "The review process is single blind" | ~2 months (2027: 25/11 → 22/01) | WiSARD community home (P4; the UFRJ group); good for a short WNN-method paper, too short for the full protocol | https://esann.org/ ; https://www.esann.org/node/5 |

Also checked, not in the top set:
- **L4DC** — L4DC 2027 deadline PASSED: "Paper submission: Nov 13, 2026 (FIRM!!)", decisions 25/01/2027, Stockholm
  16-18 Jun 2027 (https://l4dc2027.control.ee.ethz.ch/). Strong fit (P2 precedent); next window ~Nov 2027
  (*unverified*).
- **NeurIPS 2027** — no official CFP yet; aggregator projects ~21/05/2027 (*unverified*,
  https://www.opencurious.com/ai-conference-deadlines/neurips-2027). NeurIPS 2026 was 06/05/2026 per search snippet.
- **ICANN 2027** — no official CFP found; aggregator lists 28/08/2027 Paris but the listing looks garbled
  (*unverified*). ICANN 2026 pattern: full papers "up to 12 pages", deadline 16/03 extended to 30/03/2026 (search
  snippet of e-nns.org, *unverified*).
- **ICLR 2027** — not checked (its cycle deadline is normally around Sep/Oct, so presumably passed; *unverified*).
- **Neural Networks (Elsevier), Neurocomputing, Applied Soft Computing, Neural Computing and Applications, IEEE
  TETCI** — rolling journals; Elsevier pages returned HTTP 403, so no page limit or turnaround verified. Aggregator
  snippets put Neural Networks at ~9-10 days to first decision and ~78 days after review (*unverified*).

### Seeds / statistics typically reported (from what was read)
- ICML (P1) and TNNLS (P3): 10 training seeds, mean ± std or median + IQR, no hypothesis tests.
- ESANN (P4), ICML verification paper (P5), Frontiers (P6): no repeats.
- No per-venue author guideline read here mandates seed counts or tests (ICML CFP: "All claims must be clearly
  stated and supported by reproducible experiments"; no error-bar or test requirement stated).
- What reviewers point to: rliable (Agarwal et al. NeurIPS 2021): interval estimates, IQM.
- Implication (our derivation, not a venue rule): at ICML / TNNLS, n=5 training seeds is the minimum to defend;
  report per-seed values + bootstrap CIs over seeds x units, and state that each seed is scored on 3,500 episodes
  (35 x 100).

## 3. Ranked recommendation (as of 20/12/2026)

1. **ICML 2027 (full paper 22/01/2027, abstract 14/01).** Directly precedented by the sim-only weightless-controller
   paper at ICML 2026 (P1). 8 pages plus unlimited appendix holds the 6-baseline, 35-unit protocol. Risks:
   ~33 days to the deadline, double-blind, two-stage desk filter, and a P1-set norm of 10 seeds. ICML and IJCNN
   2027 overlap in review (ICML decides 03/05, IJCNN deadline 31/01), so dual submission is not possible; pick one.
2. **IEEE TNNLS (rolling).** Accepts sim-only neural controllers with 10-seed tables (P3). Its scope ("applications
   of neural networks") fits a WNN controller with a hardware-efficiency angle, and 10-15 pages hold the whole
   protocol. It is also the natural next step if ICML rejects at the first stage (23/02/2027). Turnaround *unverified*.
3. **IJCNN 2027 (31/01/2027, notification 15/03/2027).** Fastest and lowest-risk. The CFP explicitly lists RL for
   control, edge/embedded AI, quantization and robotics. Six IEEE pages will force us to cut the baseline and
   perturbation story to the bone.

Runners-up: Neuromorphic Computing and Engineering (rolling, hardware-perspective scope, 52-day median first decision
after review). L4DC 2028 / ESANN 2028 (~Nov 2027, *unverified*) if paper 1 slips past spring 2027.

## 4. Drone-control papers at NN/ML venues (20/12/2026)

Targeted search, 20/12/2026, Plane CTRL-167. Scope: quadrotor / multirotor CONTROL (attitude, hover, position,
trajectory tracking) by a learned neural, spiking, binarized, quantized, LUT or weightless controller, 2019-2026, at
NN/ML venues. Same verification rule as above. **Read depth** matters here: "full text" = I read the paper's own
pages in this run; "abstract only" = only the abstract was readable (Elsevier, Springer and IEEE full texts were
blocked: HTTP 403 / bot challenge), so every column except the abstract's own claims is *unverified* / n.r.

**How the search was run (so absences mean something).**
- PMLR volume tables of contents, grepped for quadrotor / quadcopter / drone / UAV / aerial / multirotor /
  multicopter / Crazyflie / flight / flying: CoRL 2019-2025 (v100, v155, v164, v205, v229, v270, v305), L4DC
  2020-2026 (v120, v144, v168, v211, v242, v283, v331), ICML 2019-2025 (v97, v119, v139, v162, v202, v235, v267),
  AISTATS 2019-2025 (v89, v108, v130, v151, v206, v238, v258).
- NeurIPS 2019-2024 full title lists (papers.nips.cc), same keywords; the 2025 list was incomplete (64 entries).
- OpenReview search restricted to the ICLR.cc group (terms quadrotor, drone, quadcopter, UAV).
- OpenAlex, title and title+abstract search, restricted to: TNNLS, Neural Networks, Neurocomputing, Neural Computing
  and Applications, Frontiers in Neurorobotics, Neuromorphic Computing and Engineering, IEEE TETCI, Applied Soft
  Computing, IJCNN (OpenAlex only indexes IJCNN 2025-2026), ESANN, TMLR, JMLR. ICANN: no OpenAlex source found.
- DBLP (bot wall) and Semantic Scholar (HTTP 429 throughout) were NOT usable. So the IJCNN 2019-2024 and ICANN
  coverage is weak; treat "none found" there as "not searched well", not as an absence.

### 4.1 Table

Already known, listed without re-verification (per task): Yang et al. ICML 2024 (2-D quadrotor, sim; P5 above);
Levy, Frontiers in Neurorobotics 2020 (spiking altitude PID, sim; P6 above); Kresse & Lampert ICML 2026 (DWC,
MuJoCo, not a drone; P1 above).

| # | Paper | Venue, year | Sim / real | Airframe | Task | Network (type, size) | Training | Baselines | Perturbations / DR | Seeds, statistics | Read depth, source |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 | Huang, Rana, Spitzer, Shi, Boots, *DATT: Deep Adaptive Trajectory Tracking for Quadrotor Control*, arXiv:2310.09053 | CoRL 2023, PMLR 229:326-340 | Sim train; REAL tests | Crazyflie 2.1 with 20 mm motors, "40 g", OptiTrack 50 Hz | xy-planar tracking only ("z was not varied"): random degree-5 polynomials ("smooth") and "infeasible" zigzags between waypoints in [-1, 1] m; yaw fixed 0. No hover, no figure-8 | Policy and value: 3-layer MLP, 64 units, ReLU; feedforward encoder 3 1-D conv (16 filters, kernel 3) → 32-d over 10 future reference points (0.6 s). Output = collective thrust + body rates, tracked by a firmware PI rate loop | PPO (Stable Baselines3 defaults), 20M steps (~3 h, RTX 3080); L1-adaptive disturbance estimate fed to the policy | CLASSICAL: nonlinear PID position + tilt-prioritized attitude; L1 adaptive; MPPI MPC (8192 samples, 40-step horizon); L1-MPC. LEARNED: DATT-RMA; ablation DATT without adaptation | Sim: initial force perturbation magnitude in [-3.5, 3.5] m/s², Brownian-motion force (Σ = 0.01·I). NOT randomised: mass, inertia, motors, wind. Real: drag plate, fans | Table 1: each controller "2 times" on the same 10 zigzag + 10 polynomial trajectories; Table 3: 5 runs per ablation; "±" undefined; no training-seed variance; no tests. Table 1 (real, no disturbance) mean error: DATT 0.049 ± 0.017 m (smooth), 0.083 ± 0.023 m (infeasible) vs L1-MPC 0.088 ± 0.010 / 0.181 ± 0.031 m; nonlinear and L1 crash on infeasible | Full text (HTML): https://arxiv.org/html/2310.09053v3 ; library note `huang2023_datt.md` |
| D2 | Batra, Huang, Petrenko, Kumar, Molchanov, Sukhatme, *Decentralized Control of Quadrotor Swarms with End-to-end Deep RL*, arXiv:2109.07735 | CoRL 2021 (PMLR 164:576-586, dated 2022) | Sim train + REAL zero-shot | Sim modelled on Crazyflie 2.0; real Crazyflie 2.0 (168 MHz, 192 KB RAM), Vicon 100 Hz | 3-D swarm: formations, goal swapping, evader pursuit (3-D Lissajous / Bezier goals), obstacle avoidance; real: station keeping, goal swap, up to 8 drones | Deep-sets / attention encoders, MLPs "with 256 neurons and tanh"; deployed net: "only 16 and 8 neurons in the hidden layers", "~10^3 parameters"; output = 4 normalised motor thrusts; 500 Hz onboard | PPO (SampleFactory), ~1B steps (Fig. 4 axis) | LEARNED: blind agent, plain MLP, deep sets vs attention. CLASSICAL: buffered Voronoi cells + PID, real flights only, qualitative (trajectory shape, max speed 4 m/s vs 1 m/s) | "motor-lag and thrust noise"; noise on position, orientation, velocity estimates, "estimated from data collected on real quadrotors"; randomised collision model; random initial orientation and velocities. No mass/inertia DR stated | Fig. 4: "mean and standard deviation of four independent training runs"; Table 1: "averaged over 20 episodes"; no tests | Full text (PDF pp. 1-8): https://arxiv.org/pdf/2109.07735 ; venue: https://proceedings.mlr.press/v164/batra22a.html ; PDF `papers/batra2021_decentralized_quadrotor_swarms_rl.pdf` |
| D3 | Shi, Azizzadenesheli, O'Connell, Chung, Yue, *Meta-Adaptive Nonlinear Control: Theory and Algorithms* (OMAC), arXiv:2106.06098 | NeurIPS 2021 (listed in papers.nips.cc 2021) | Sim only | 6-DoF quadrotor, 3-D wind force; vehicle parameters not given | Regulation ("only consider the regulation task") under wind switched randomly every 2 s | NOT a neural policy: cascaded PD position controller plus a learned force estimate; deep variant = spectrally-normalised DNN representation (size n.r.), dim(ĉ) = 30 | Online meta-learning (Adam meta-adapter, OGD inner adapter) | no-adapt, baseline adaptive control, omniscient (all classical/adaptive) | Wind conditions, magnitudes n.r. | "10 random seeds", mean ± std. Table 5 drone ACE: no-adapt 0.374±0.044, baseline 0.283±0.043, OMAC (deep) 0.141±0.024, omniscient 0.100±0.018 (ACE units n.r.) | Full text (ar5iv): https://ar5iv.labs.arxiv.org/html/2106.06098 |
| D4 | Wu, Clark, Kantaros, Vorobeychik, *Neural Lyapunov Control for Discrete-Time Systems*, arXiv:2305.06547 | NeurIPS 2023 (listed in papers.nips.cc 2023) | Sim only | Planar VTOL (PVTOL): 6 states, 2 thrusts in [0, 39.2] N, m = 4.0, J = 0.0475 | Stabilisation with certified region of attraction | ReLU MLP controller + Lyapunov net; sizes not given for PVTOL | Certified training (DITL) with MILP verification | LQR, SOS, NLC, UNL (none found a provably stable policy) | None | "seeds 0-9"; PVTOL: 13 ± 6 h to a stable policy, ROA 0.011 ± 0.008 | Full text (ar5iv): https://ar5iv.arxiv.org/html/2305.06547 |
| D5 | Qin, Zhang, Chen, Chen, Fan, *Learning Safe Multi-Agent Control with Decentralized Neural Barrier Certificates*, arXiv:2101.05436 | ICLR 2021 (poster) | Sim only | "3D drones" with a REDUCED kinematic model: 8 states, inputs = 2 angular rates + vertical acceleration; no rotor-level model | Multi-agent reach-target without collision (Maze, Tunnel); 8 agents trained, up to 1024 tested | Permutation-invariant ReLU + max-pool encoder; sizes not given | Joint policy + control-barrier-function learning, on-policy | MAMPS, PIC-Safe, MADDPG-Safe, S2M2 planner | None | "10 independent trials", no variance reported | Full text (ar5iv): https://ar5iv.labs.arxiv.org/html/2101.05436 |
| D6 | Xing, Romero, Bauersfeld, Scaramuzza, *Bootstrapping RL with Imitation for Vision-Based Agile Flight*, arXiv:2403.12203 | CoRL 2024 (PMLR 270:2542-2556) | Sim + hardware-in-the-loop (VICON-rendered perception) | Modified Agilicious quad (mass n.r.), Betaflight | Vision-based gate racing: SplitS, "Figure 8" track, Kidney | Teacher 2×256 MLP; student TCN + 2-layer MLP; ResNet50 encoder. Output = collective thrust + body rates | PPO teacher → BC/DAgger student → adaptive PPO fine-tuning (closest METHOD analogue to our DAgger teacher-student) | LEARNED only: BC, PPO from scratch, DAgger, PIRLNav. No classical / MPC baseline | Perception noise (±10 px, corner dropout, blackouts); no dynamics / mass / latency DR | "5 seeds", 100 rollouts each; means only, no std, no tests | Full text (HTML): https://arxiv.org/html/2403.12203v3 |
| D7 | Shi, Li, Hsieh, Zhang, *Certified Training with Branch-and-Bound for Lyapunov-stable Neural Control* (CT-BaB), arXiv:2411.18235 | L4DC 2026, PMLR 331:788-808 (an earlier version was withdrawn from ICLR 2025, OpenReview 8ctju6iFcn) | Sim only | 2-D quadrotor, output feedback | Certified stabilisation | Neural controller (size not read) | Certified training | CEGIS baseline: "over 11×" lower verification time, "164×" larger ROA | n.r. | not read | Abstract only: https://proceedings.mlr.press/v331/shi26a.html |
| D8 | Cobo-Briesewitz et al., *Learned INDI for Quadrotors with and without Slung Payloads*, arXiv:2503.09441 | L4DC 2026, PMLR 331 | Real (Crazyflie 2.1) | — | Residual learning inside INDI (hybrid, not a pure policy) | 19→24→24→6 MLP | Supervised | — | — | — | Already read in `nn_drone_controller_survey.md` row 17; PMLR title confirmed in the v331 table of contents this run |
| D9 | Yu, Yang, Wang, Li, Zhang, Mu, Pun, *Fault-Tolerant Attitude Tracking Control Driven by Spiking NNs for Unmanned Aerial Vehicles* | IEEE TNNLS 36(2):3773-3785, 2025 (e-pub 2023, doi 10.1109/TNNLS.2023.3342078) | n.r. (abstract does not say sim or real) | quadrotor UAV | Fault-tolerant ATTITUDE tracking | SNN, size n.r. | n.r. | "compared with conventional methods" (unnamed) | actuator / sensor faults (from title/abstract) | n.r. | Abstract only (PubMed 38113157) |
| D10 | Ito, Muff, Eiben, *Reinforcement Learning for Drone Control: Lessons from Hyperparameter Optimization* | IJCNN 2026 (doi 10.1109/IJCNN69854.2026.11729041) | n.r. | quadrotor | Four "navigation tasks: Figure8, Circle, Slalom, and Shuttlerun" | n.r. | PPO tuned with Optuna; finding: discount factor explains "32-38% of performance variance", learning rate "3.9%" | n.r. | n.r. | n.r. (leave-one-out transfer analysis) | Abstract only (OpenAlex); no arXiv version found |
| D11 | Liu, Liu, Li, Wang, *Robust UAV Hovering Control under Aggressive Conditions via Bidirectional Thrust and Deep RL* | IJCNN 2026 (doi 10.1109/IJCNN69854.2026.11729891) | n.r. ("Experimental results") | quadrotor with bidirectional motors | Hover recovery from inverted attitude and large downward velocity | n.r.; "directly outputs motor-thrust commands" | Deep RL with action history | "conventional only positive-thrust control and an idealized bidirectional-thrust control baseline both crash" | "domain randomization over dynamics parameters and initial states"; dead-zone motor model | n.r. | Abstract only (OpenAlex) |
| D12 | Caffyn Yuste, Iglesias, Sanchis, *Simulation-based evaluation of model-free RL algorithms for quadcopter attitude control and trajectory tracking* | Neurocomputing 608, 2024 (doi 10.1016/j.neucom.2024.128362, CC BY-NC-ND) | Sim only (OpenAI Gym + PyBullet) | n.r. | Attitude control and trajectory tracking; "Trained using small displacements, tested on trajectories unknown to the agent" | n.r. | Eight model-free RL algorithms; recommends TD3 | other RL algorithms only (no classical baseline stated in abstract) | n.r. | Seed influence studied: "All algorithms show strong dependence on the random seed selection" | Abstract only (OpenAlex; full text 403) |
| D13 | Xiao, Lu, He, *Flying Through a Narrow Gap Using End-to-End Deep RL Augmented With Curriculum Learning and Sim2Real* (brief) | IEEE TNNLS 2021 (doi 10.1109/TNNLS.2021.3107742; arXiv:2108.12869) | Sim train + REAL quadrotor | n.r. | Tilted narrow-gap traversal | n.r. | Deep RL + curriculum | n.r. | n.r. | n.r. | Abstract only |
| D14 | Lai, Su, Su, Liu, Chen, *RL-based event-triggered control for state-constrained quadrotor system with actuator failures* | Neural Networks 207:110026, 2026 (online 10/12/2026) | "simulation and experiment results" | quadrotor | Trajectory tracking with position/attitude constraints | n.r. (adaptive-dynamic-programming style, Lyapunov-proved) | RL (optimal control) | n.r. | actuator faults | n.r. | Abstract only (PubMed 43186612) |
| D15 | Zhao, Liu, Lewis, *Robust Formation Control for Cooperative Underactuated Quadrotors via RL* | IEEE TNNLS 32(10):4577-4587, 2021 | Sim only | multi-quadrotor | Formation (position + attitude controllers, hierarchical) | n.r. | model-free RL (control-theory style) | n.r. | "unknown nonlinear dynamics and disturbances" | n.r. | Abstract only (PubMed 32970600) |

Seen as titles only (no abstract readable, not tabulated, all *unverified*): Li et al., *Disturbance rejection and
high dynamic quadrotor control based on RL and supervised learning*, Neural Computing and Applications 34(13), 2022;
Chen, Li, Lou, Lin, *Aggressive and robust low-level control and trajectory tracking for quadrotors with deep RL*,
NCA 37(3), 2025 (already listed above as "not sim-only" from a search snippet); Han, Cheng, Xi, Lv, *Symmetric
actor-critic deep RL for cascade quadrotor flight control*, Neurocomputing 559, 2023; Wei et al., *Monte Carlo-based
RL control for UAV systems*, Neurocomputing 507, 2022; Lin et al., *Event-triggered RL control for the quadrotor UAV
with actuator saturation*, Neurocomputing 415, 2020; Jang et al., *Transformer-based dynamics model for sim-to-real
RL control of a quadrotor with limited experimental data*, Applied Soft Computing 186, 2025; Yogi, Tripathi, Behera,
*Adaptive ISMC using fully connected RNN for position and attitude control of quadrotor*, TNNLS 2021 (abstract read:
online-adapted RNN inside sliding-mode control; baselines SMC, RBFN, RNN).

NN/ML-venue drone papers that are NOT learned controllers (model learning, planning, tuning; context only, abstracts
read on PMLR): CoRL 2020 Deng et al. *Soft Multicopter Control Using Neural Dynamics Identification* (neural dynamics
+ LQR, "high-fidelity simulation"); CoRL 2022 Wang et al. *QuaDUE-CCM* (distributional-RL uncertainty estimator inside
a contraction-metric tracker; ">2 m/s^2" aerodynamic forces); CoRL 2022 Jiahao et al. (online KNODE model for MPC, sim
+ real); L4DC 2023 Akella et al. (GP disturbance bound, drone experiment); L4DC 2024 Gu et al. *Proto-MPC* (meta-learned
model in MPC, sim, side winds); L4DC 2024 Holzapfel et al. (safe Bayesian optimisation of quadcopter controller gains,
sim + hardware); L4DC 2025 He et al. *Imperative MPC* (learned inertial odometry + differentiable MPC for UAV
attitude, "strong wind"); CoRL 2025 Zeng et al. (MARL outer loop for cable-suspended load, acceleration + body-rate
actions over "a robust low-level controller", real); ICLR 2025 Oral Jia et al. *Feedback Favors the Generalization of
Neural ODEs* (MPC of a quadrotor with a feedback neural ODE model); ICLR 2025 Spotlight Messikommer et al.
*Student-Informed Teacher Training* ("vision-based quadrotor flight", teacher-student; abstract only).

**Under review at ICLR 2027 (anonymous OpenReview submissions, NOT publications; competitors for the same review
cycle as an ICML 2027 submission):**
- *Differential-Policy Double Deep Q-Network with Decoupled Architecture for Attitude Tracking of Quadrotor UAVs*
  (OpenReview HIDFeV1KtU): value-based RL attitude controller; "Numerical simulations and hardware-in-the-loop (HITL)
  experiments"; "succeeds in all 200 regulation runs and all 40 tilted-gate runs"; random-attitude recovery RMSE
  "from 2.942° to 2.406° relative to the PX4 proportional-integral-derivative controller without missing the 10-ms
  control deadline". This is the closest ML-venue item to a classical-baseline attitude-controller comparison.
- *Relative Flow Matching for Time-Critical Control in Hardware-Limited Flight* (ZA6wFfEwoV): morphing-wing drone
  (not a multirotor), "95.2±1.8% success in simulation", "4.7ms per inference on a Raspberry Pi Zero 2W", "14/15
  successful flights".
- *Future-Query Wind Forecasting for Quadrotor Preview Control* (euvTjBRqAT) and *When Memory Updates Help
  Prediction but Hurt Control: A Flight Dynamics Study* (APRTbT0Hxh): learned wind / dynamics models for MPC, not
  learned policies.

### 4.2 Findings, including absences

- **No weightless, LUT, binarized or quantized drone controller at any NN/ML venue, 2019-2026.** The only
  weightless / LUT controller at an ML venue is DWC (ICML 2026, MuJoCo). The only quantized one is Kresse & Lampert
  L4DC 2026 (MuJoCo). The only spiking drone CONTROLLERS at NN venues are Levy 2020 (Frontiers in Neurorobotics,
  altitude PID, sim; P6) and D9 (TNNLS 2025, attitude, abstract only);
  the TU Delft neuromorphic Crazyflie work (estimation in NCE 2022; estimation + control in RA-L 2025) is estimation
  at the NN venue and control at a robotics venue.
- **ICML 2019-2025 and NeurIPS 2019-2024 have no paper with quadrotor / drone / UAV in a control title.** The drone
  content at these venues sits inside general methods papers: OMAC (D3, NeurIPS 2021, regulation, classical PD +
  learned force), DITL (D4, NeurIPS 2023, planar VTOL), Yang et al. (ICML 2024, 2-D quadrotor). All are sim-only,
  and none tracks a 3-D trajectory.
- **CoRL is where 3-D learned quadrotor controllers appear at an ML venue** (D1 DATT, D2 swarm RL, D6 vision racing).
  All three fly real hardware or HIL; all use MLP / CNN / TCN policies; seeds are 0-5 and statistics are mean ±
  (undefined) or means only.
- **Full domain randomisation is absent.** No NN/ML-venue paper read in full randomises mass + inertia + motor
  parameters + latency + sensor noise jointly. D1 randomises only an external force; D2 models motor lag, thrust
  noise and state-estimate noise; D6 randomises perception only. D11 (IJCNN 2026) claims DR "over dynamics
  parameters and initial states", ranges not readable.
- **Figure-8:** D10 (IJCNN 2026) names a "Figure8" task (PPO, hyperparameter study, abstract only); D6's "Figure 8"
  is a racing gate track, not a reference-tracking figure-8. D1 explicitly has no figure-8 and no hover.
- **Classical + learned baselines together:** D1 only (nonlinear PID, L1, MPPI, L1-MPPI + DATT-RMA). D2 has a
  classical baseline only qualitatively on hardware. The ICLR 2027 submission DP-DDQN compares with PX4 PID only.
- **Seeds:** D3 and D4 use 10 seeds; D6 5; D2 4 training runs; D1 reports no training-seed variance; D5 10 trials.
  Nobody runs a significance test (consistent with §1).
- **Not searched well:** IJCNN 2019-2024 and ICANN (no indexed source), Frontiers in Neurorobotics full text (only
  titles via OpenAlex: route planning, decision SNN, no flight controller), IEEE Xplore / Elsevier / Springer full
  texts (blocked).
