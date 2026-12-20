# Kresse & Lampert 2026 — Differentiable Weightless Controllers: Learning Logic Circuits for Continuous Control

Kresse, F., Lampert, C. H. arXiv:2512.01467v2 (8 Jun 2026); PDF footer: "Proceedings of the 43rd
International Conference on Machine Learning" (ICML 2026). Local PDF:
`papers/kresse2026_differentiable_weightless_controllers.pdf`. Read 06/11/2026.

**Relevance.** The closest prior art to our WNN controller: LUT-based (DWN-derived) policies with
thermometer-encoded inputs, trained by gradient surrogates (SAC/PPO), synthesized to FPGA.
**Regime:** MuJoCo SIMULATION ONLY (Ant, HalfCheetah, Hopper, Humanoid, Walker2d); no robot hardware.

## Verbatim extraction
- "compile directly into FPGA-compatible circuits with few- or even single-clock-cycle latency and
  nanojoule-level energy cost per action. Across five MuJoCo benchmarks … DWCs achieve returns competitive
  with standard deep policies".
- Encoding: "quantizing them using quantile binning and thermometer encoding"; "two layers of k=6 input
  LUTs"; default 1024 LUTs per layer.
- Table 2 (Artix-7 XC7A15T−1 @ 100 MHz, one model, median reward of 10): Dℓ=1024 e.g. Hopper 3.1k reward,
  3.2k LUTs, 2.0k FFs, 0 BRAM, 0 DSP, Lat 0.03 µs, 0.228 W, 1.0×10^8 actions/s, 2.3×10^−9 J/action;
  Dℓ=256 Hopper 3.3k, 0.9k LUTs, Lat 0.01 µs, 1.2×10^−9 J. Quantized-NN baseline (Kresse & Lampert 2026)
  Hopper 1.9k reward, 45 DSP, 0.21 µs, 6.5×10^−8 J.
- "For our standard Dℓ = 1024 setup, latency is only 2 or 3 clock cycles … energy usage is in the range of
  2 nanojoule per action." HalfCheetah noted as an exception in training.

## Absent
- No physical robot, no drone, no sim-to-real, no actuator lag, no cascade/inner-loop discussion.
- Training is RL with surrogate gradients — not RAM-write/one-shot, not imitation (DAgger).

## Full read 20/12/2026 (CTRL-167, NN/ML venue choice), all 19 pages

**Method.** DWN (Bacellar et al., ICML 2024, the UFRJ França/Lima group) extended to continuous control.
- Input: running mean/std normalisation, clip to ±10, then thermometer code with B=63 thresholds per dimension at
  stretched-Gaussian quantiles (one extra threshold at 0); same thresholds for every dimension (Sec. 3.1, Eq. 4).
- Body: 2 layers of k=6-input, 1-bit LUTs, 1024 LUTs per layer by default; interconnect learnable in BOTH layers
  (straight-through), LUT entries trained with Bacellar's EFD surrogate gradient.
- Head: final bits split into one group per action, popcount, normalise to [-1/2, 1/2], learnable affine
  (alpha = e^alpha_p, beta), tanh for SAC; at deployment one SRAM lookup per action (Sec. 3.2).
- Training: SAC, 1M env steps, CleanRL hyperparameters unchanged; critics and the SAC sigma head stay floating
  point (only the policy is a DWC). DDPG and PPO in App. A (PPO needed its own Optuna search: 100 trials, 25 days
  of compute on 10 GPUs, App. D).

**Evaluation protocol (what an ICML reviewer accepted).**
- 10 seeds (trained models) per configuration; each scored on 1000 rollouts from random starts, deterministic
  policy; reported as median [q25, q75] (Table 1), mean ± sd in App. A Table 3.
- Robustness = observation noise only (Gaussian sigma 0.1-0.5 on normalised observations, Fig. 4).
  No dynamics randomisation, no actuator lag, no latency, no sim-to-real.
- Baselines: full-precision SAC MLP (1 hidden layer, 256) and their own 2-3-bit QAT nets (Kresse & Lampert,
  L4DC 2026). No classical controller.
- Results (SAC, median): Ant 5.7k vs FP 5.6k; Hopper 3.1k vs 2.8k; Humanoid 6.1k vs 6.2k; Walker2d 5.0k vs 5.0k;
  HalfCheetah 7.5k vs 11.5k (capacity limited; a 16,384-LUT, 255-level model reaches 10.3k, Sec. 5.1).
- Efficiency (Table 2): Artix-7 XC7A15T, 100 MHz, out-of-context synthesis: D=1024 = 2.8-3.2k LUTs, 0 BRAM,
  0 DSP, 0.02-0.03 µs (2-3 cycles), ~2 nJ/action; D=256 = 1 cycle, ~1 nJ. End-to-end with 12/16-bit sensor
  inputs (normalisation folded into integer thresholds, Eq. 8; App. B Table 4) stays ~1.3 nJ.
- Interpretability (Sec. 5.2): connection counts per input dimension (Humanoid: 275 of 376 dims used) and per
  threshold bit (bimodal around 0).
- Ablations: width 128-4096 (>=256 matches FP except HalfCheetah), k=2..6 (k=2 already fine), B=5..255 (63
  saturates), layers 1-3 (1 layer enough at D=1024).
- Stated limitation: training cost (surrogate relaxations) "only feasible in simulated environments, not
  interactively on-device"; training 1-3x FP wall time, Humanoid 7.7x (App. C).
- Code public: https://github.com/FKresse/differentiable_weightless_controllers

**Where we differ (our paper's novelty against this precedent).**
1. Learning rule: they backpropagate surrogate gradients through 1-bit LUTs with floating-point critics; we
   train natively weightless: QUAD_WEIGHTED RAM writes (vote-tally nudging) from DAgger imitation of a teacher
   law, plus GA connectivity search. No gradients, no float networks at any point.
2. Task realism: one quadrotor, but with every perturbation at once (motor wear, mass ±38%, inertia ±20%, lag,
   noise ×1.2, 8-12 ms latency) over 35 airframe units × 100 episodes, hold + figure-8 tracking. They test
   observation noise only on default MuJoCo bodies.
3. Comparators: they compare to NNs only; we compare to classical control (equal-information MPC, est-fed MPC,
   PID, LQI) and to learned NNs (MLP, PPO).
4. Deployment target: they synthesise to an FPGA; we fit an MCU (STM32H743 2 MB flash, ~86-92 KB).

**What a reviewer will ask us for (gaps to close for an NN/ML venue).**
- A DWC baseline on our task. Their code is public; the fair version is DWC trained by the SAME DAgger teacher
  (isolates "RAM-write learning vs gradient LUT learning"), optionally also DWC + PPO/SAC like the paper.
- An efficiency figure per action (latency, lookups, energy estimate) on the target chip, not only flash size.
- Their statistics: 10 seeds, median [IQR]. Our n=5 per arm is below it; n>=10 matches the precedent.
- An interpretability panel (connection counts per input / threshold); our CTRL-45 receptive-field work is the
  starting point.
