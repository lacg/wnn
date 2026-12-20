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
