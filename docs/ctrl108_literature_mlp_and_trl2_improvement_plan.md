# CTRL-108: what the published learned trackers did, why our MLP is weak, and how to improve TRL2

Research and design only (04/12/2026). No code was changed, no run was launched and no wheel was built. Plane:
CTRL-108 (the MLP rival), CTRL-107 (TRL2, adopted 04/12), CTRL-104 (tracking fitness).

Labels used below:
- **[paper p.X / §Y]** means verbatim from the PDF in `papers/`.
- **[repo]** means read from the authors' public code.
- **[derived]** means our arithmetic from cited numbers.
- **[hypothesis]** means not measured.

Our numbers are TEST (35 CF2.1 units × 100 episodes) unless marked VAL. Our sim numbers and the papers' real-flight
numbers are not the same experiment, so they appear side by side only as orientation (section 2.3).

---

## 1. The literature, paper by paper

### 1.1 L2F: Eschmann, Albani, Loianno 2024, *Learning to Fly in Seconds* (RA-L; `papers/eschmann2024_learning_to_fly_in_seconds.pdf`)

| axis | value | source |
|---|---|---|
| network (actor) | 3 dense layers, 64 hidden, `FAST_TANH`; critic the same shape (asymmetric inputs) | [repo `arplaboratory/learning-to-fly` `src/config/actor_and_critic.h`: `HIDDEN_DIM = 64`, `ACTIVATION_FUNCTION = FAST_TANH`, `Module<LAYER_1, Module<LAYER_2, Module<LAYER_3>>>`] |
| params | 146·64+64 + 64·64+64 + 64·4+4 = **13,828** | [derived; obs dim 18 + 32·4 = 146] |
| observation | o_a = {p, R, v, ω, H}: position, rotation matrix (to avoid the quaternion double cover), linear and angular velocity, and the action history H; dimension 18 + N_H·4 | [paper §IV p.4] |
| action history | **N_H = 32** past RPM actions (0.32 s at the 100 Hz sim step) | [repo `src/config/parameters.h`: `ACTION_HISTORY_LENGTH = 32`] |
| why the history | motor τ 0.15 s, so "actions only impacting the state after 5 to 25 control steps … we add a history of control actions to the actor's observation" | [paper §IV p.4] |
| critic (privileged) | 28-dim {p, R, v, ω, ω_m, f_r, τ_r}: true RPMs plus the episode's random force and torque | [paper §IV p.4] |
| obs noise | pos 0.001, orientation 0.001, lin vel 0.002, ang vel 0.002 | [repo `parameters.h`] |
| output level | RPM setpoints (taxonomy level 5.1, the lowest) | [paper §IV p.4] |
| rate | sim dt 0.01 s (100 Hz) | [repo `parameters.h` "integration dt"]; [paper §V p.5 "At a simulation frequency of 100 Hz"]. Fig. 1 labels the deployment "500 Hz" (see §6) |
| algorithm | TD3 (off-policy) via RLtools | [paper §III–IV p.4] |
| steps / wall time | **300 k env steps = 18 s** on a 2020 MacBook Pro flies reliably; runs go to 3 M steps; 50 seeds per ablation config | [paper §V p.5] |
| DR | **none** ("Sim2Real transfer without domain randomization"). There is a random force/torque disturbance per episode: force 0.027·9.81/20 N, torque 0.027·9.81/10000 N·m | [paper §VII p.7]; [repo `parameters.h`] |
| reward | r = −C_rp‖p‖² − C_rq(1−q_w²) − C_rv‖v‖² − C_rω‖ω‖² − C_ra‖a − C_rab‖² + C_rs (survival constant) | [paper §IV p.4] |
| curriculum | reward weights move from C_init to C_target (harsher on position and action), multiplied every 100 k steps; the exploration noise decays on the same schedule | [paper §IV p.4] |
| reference design | trains a **position controller** to the origin. Tracking feeds an offset (shift p and v by the setpoint). **No preview, no feed-forward.** | [paper §IV p.4, §VI p.7] |
| sim-to-real tricks | 0.15 s motor-lag model; action history; asymmetric actor-critic; observation noise; reward curriculum | [paper §IV] |
| ablation (real) | removing the action history gives **0/10 on the trajectory** (5/10 and 5/10 on position). Removing the rotor delay gives 0/10 everywhere. | [paper Table II p.6] |
| result (real, Lissajous, Vicon, 4 cycles) | RMSE incl. z **0.08 / 0.17 / 0.24 m**; xy only **0.08 / 0.15 / 0.22 m** at T = 15 / 5.5 / 3.5 s | [paper Table III p.7] |

Correction to our digest (`docs/papers/eschmann2024_learning_to_fly_in_seconds.md`): the 0.08/0.17/0.24 row is e,
which **includes z**. The xy column is 0.08/0.15/0.22.

### 1.2 SimpleFlight: Chen et al. 2025 (RA-L; `papers/chen2025_simpleflight.pdf`)

| axis | value | source |
|---|---|---|
| network | actor and critic are "three-layer MLPs, with an ELU activation function and a LayerNorm layer inserted between the two MLP layers … The output dimension of the MLP layer is 256"; the actor head is a Gaussian over CTBR | [paper §IV-B p.4] (exact widths per layer and the param count are not stated) |
| observation (actor) | **relative positions to the next N = 10 reference points, spaced 0.05 s (0.5 s preview), WORLD frame**, plus v and the rotation matrix R | [paper §IV-B p.3–4] |
| what helped | R beats q (−63.6 % training performance with q); dropping v "significantly degrades"; **adding u_{t−1} gives "a slight performance drop"** | [paper §V-B.1 p.5] |
| critic | the actor inputs plus a time vector (k = 1). Putting t in the actor hurts on long flights (OOD time). | [paper §IV-B, Fig. 3 p.5] |
| output level | CTBR (collective thrust + body rates) | [paper §IV, Fig. 1] |
| rate | sim 100 Hz (dt 0.01). Real: OptiTrack at 100 Hz, offboard policy, CTBR over radio at 100 Hz. 50 Hz is a little worse (Table III). | [paper §V-A.2, §V-B p.5] |
| algorithm | PPO in OmniDrones, **15,000 epochs**; one policy for all trajectories; deployed policy picked at random from 3 seeds | [paper §V-A.2 p.5] |
| reward | r = r_task + λ·r_smooth, both normalised to [0, 1]; **r_smooth from ‖u_t − u_{t−1}‖**, **λ = 0.4**. Action clipping and an LPF do worse (an LPF gives ∞ on all fig-8 speeds). | [paper §IV-C, §V-B.2, Table I p.6] |
| SysID / DR | calibrate m, I, T_m, k_f. DR is selective: it helps only for k_f under a +30 % offset and hurts for well-measured m and I (ranges studied ±10 %, ±30 %). | [paper §IV-D, Table II p.7] |
| batch | "larger batch sizes" improve real-world results (Factor 5; the values are only in Fig. 5) | [paper §V-B.4 p.6] |
| training references | a 50/50 mix of random degree-5 polynomials (segments 1.5–4 s, 0–1 m/s) and infeasible zigzags (waypoints in ±1 m, 1–1.5 s, 0–2 m/s). **The figure-8 is OUT of distribution.** | [paper §V-A p.4–5] |
| result (real CF2.1, MED = mean xy Euclidean) | fig-8 **0.016 / 0.028 / 0.051 m** (100 Hz), 0.035 / 0.056 / 0.114 m (50 Hz). L2F ("Fly") re-run: 0.093 / 0.181 / 0.282. DATT: 0.050 / ∞ / ∞. | [paper Table III p.7] |

### 1.3 RAPTOR: Eschmann, Albani, Loianno 2025, foundation policy (`papers/eschmann2025_raptor_foundation_policy.pdf`, v2)

| axis | value | source |
|---|---|---|
| student network | Dense(22→16) → **GRU(16)** → Dense(16→4) = **2,084 params** | [paper suppl. eqs. S33–S37] |
| teachers | 1000 teachers (one per sampled quadrotor), "fully-connected three-layer neural networks with a hidden dimensionality of 64". SAC, **1 M steps each, 31 min on a single core**. The teachers see the true state, incl. motor RPM and the external force. | [paper Materials and Methods, "Pre-Training"] |
| student observation | o = {p, R(q), v, ω, **a_{t−1}**} (22-dim). Motor states and the disturbance are occluded. The GRU carries the history. | [paper M&M, BAPOMDP definition] |
| output level | individual motor RPM setpoints | [paper M&M] |
| rate | 100 Hz (Fig. 3 axis "Time Step (@ 100 Hz)") | [paper Fig. 3] |
| distillation | "Meta-Imitation Learning": **on-policy imitation**, the student's own rollouts, teacher labels, MSE; **no teacher actions in the rollout (β = 0) and no dataset aggregation**. 1000 epochs after a 10-epoch teacher-rollout warm-up. The authors say aggregation (DAgger) was infeasible for memory and that on-policy imitation learned "faster and better". | [paper M&M, "Meta-Imitation Learning"] |
| episodes | training sequences of 500 steps (5 s). Tested to 50 s (5 laps of a 10 s figure) with no degradation. | [paper Results, "trajectory length generalization"] |
| reward (teachers) | r = −‖p‖² − 0.2·arccos(1 − \|q_z\|) − **‖a_t − a_{t−1}‖²** + 1.5 − 100·1[terminal]; γ = 0.99. The reward changes replaced the L2F curriculum. | [paper M&M eq. 1] |
| init / termination | p up to 10·l_arm, 90°, 1 m/s, 1 rad/s; 10 % start at the target. Terminate beyond 20·l_arm, 2 m/s, 35 rad/s. | [paper M&M] |
| DR | m ∈ [0.02, 5] kg, T/W ∈ [1.5, 5], torque-to-inertia ∈ [40, 1200], motor T↑ ∈ [0.03, 0.1] s, T↓ ∈ [0.03, 0.3] s, … | [our digest of suppl. S5–S26; not re-verified against the PDF here] |
| reference design | 50 % hold (null trajectory), 50 % random **second-order Langevin** trajectories, fed as p − p_target, v − v_target. **No preview.** The authors **hypothesise that the lack of lookahead is the bottleneck for agile tracking.** | [paper suppl. "Sampling Trajectories"; Results p.13] |
| result (real) | fig-8 RMSE 10 s: 0.07–0.19 m (mean 0.11); 5.5 s: 0.17–0.29 m (mean 0.20), across the real quads. Crazyflie at 5.5 s: **0.19 / 0.19 m** (with / without z) vs L2F 0.17 / 0.15. | [paper Results, "Trajectory Tracking"] |

### 1.4 DATT: Huang et al. 2023, CoRL (`papers/huang2023_datt.pdf`)

| axis | value | source |
|---|---|---|
| network | policy: 3-layer MLP, 64 neurons, ReLU. Feed-forward encoder: 3 × Conv1d (16 filters, kernel 3, ReLU) → 32-dim embedding. Stable-Baselines3 PPO, defaults. | [paper App. B] |
| observation | body-frame state; **10 future reference positions evenly spaced over H = 0.6 s, in the BODY frame**; the feedback term R^T(p − p_d); the L1-adaptive disturbance estimate d̂ | [paper §3.2, §3.3, §4.1] |
| output / rate | CTBR; sim effectively 50 Hz (dt 0.02) | [paper §4.1] |
| training | PPO **20 M steps, ~3 h on an RTX 3080**; 500-step (10 s) episodes; force perturbation ±3.5 m/s² + Brownian random walk (Σ = 0.01 I) | [paper §4.1] |
| curriculum | **a fixed reference for the first 2.5 M steps**, then randomised. Without it the sim error is 0.437 vs 0.046. | [paper §4.1, App. A Table 3] |
| preview ablation (sim, zigzag) | H = 0.02 s (1 point): **failed**; 0.3 s (5): 0.240; **0.6 s (10): 0.055**; 0.9 s (15): 0.073; 1.2 s (20): 0.101 m | [paper App. A Table 3] |
| frame ablation | world-frame inputs instead of body frame: **failed** | [paper App. A Table 3] |
| result | real CF2.1 (heavier 20 mm motors): smooth 0.049 m, infeasible 0.083 m mean error. In SimpleFlight's re-run, fig-8 Normal/Fast are ∞. | [paper Table 1]; [SimpleFlight Table III] |

### 1.5 What the four agree on

1. **Networks are tiny**: 2 k (RAPTOR), ~14 k (L2F), a 3×64 MLP plus a small conv encoder (DATT). SimpleFlight's
   widths are not stated exactly but are of order 256. Our MLP rival is **327 k params**, sized to equal WNN memory.
2. **The reference enters as relative position / velocity error** (L2F, RAPTOR). The agile ones add a **future
   window** (SimpleFlight 10 × 0.05 s; DATT 10 over 0.6 s). RAPTOR names the missing lookahead as its agile
   bottleneck. DATT's ablation shows a single point fails and 0.6 s is best.
3. **Proprioceptive action memory matters at the RPM level** (L2F history of 32, ablation 0/10; RAPTOR a_{t−1} +
   GRU). **It does not help at the CTBR level** (SimpleFlight: u_{t−1} slightly hurts; DATT uses none).
4. **Action-rate smoothness** (‖u_t − u_{t−1}‖) is in both later reward designs (SimpleFlight λ = 0.4, RAPTOR). The
   alternatives (clipping, LPF) do worse.
5. **Episodes of 5–10 s** (RAPTOR 5 s, DATT 10 s). RAPTOR generalises to 50 s.
6. Every result is real flight with **no injected latency / noise / mass / inertia stress**, except DATT's
   force perturbation and RAPTOR's cross-airframe spread.

---

## 2. Side by side: literature vs OUR MLP vs OUR WNN (TRL2)

### 2.1 Design axes

| axis | L2F | SimpleFlight | RAPTOR (student) | **our MLP (CTRL-108 c5)** | **our WNN (TRL2)** |
|---|---|---|---|---|---|
| model | MLP 3×64 tanh | MLP 3-layer, 256, ELU + LayerNorm | Dense16–GRU16–Dense4 | MLP **2×555 ReLU**, linear out | RAM, BINARY, grid 24 b × 256 out, GA connectivity |
| size | ~13.8 k params [derived] | not stated | 2,084 | **326,899 params** (= TR compact pef64 mean, s1–s5) | TR s1–s5 mean 1,306,401 B pef64 (the MLP's sizing basis) |
| inputs | p, R, v, ω, 32 past RPMs | 10 future rel. positions (0.5 s), v, R | p, R, v, ω, a_{t−1} (+ GRU memory) | the WNN's 28 features (below), robust-standardised (median / IQR) | the same 28, thermometer ladders (8 cuts/feature); ev/ar on the physical-range ladder |
| attitude in | rotation matrix | rotation matrix | rotation matrix | errors vs a tilt reference (roll_err, pitch_err, yaw_err), gyro, specific force | same |
| action memory | 32 steps | none (hurt) | a_{t−1} + recurrence | coll_cmd only (no rate-setpoint / delta-accumulator state) | same |
| reference | offset (shift) | **0.5 s preview** | offset | e_p, ev = v_ref − v, **a_ref(t + 0.15 s)** (`--track-lead-s 0.15`), WORLD | same |
| output | RPM | CTBR | RPM | CTBR (delta law, leak 0.7, max 0.6, the paired spec's bank and clamp) | CTBR (same) |
| rate | 100 Hz sim | 100 Hz | 100 Hz | 100 Hz decisions (`--action-repeat 10`, 1 kHz physics) | same |
| learning | TD3 (RL) | PPO (RL) | on-policy imitation of RL teachers | **DAgger imitation** of the privileged MPCOF cascade (tilt curriculum 8→30°) | DAgger + phased GA (grid → neurons → memory), Lamarckian |
| data budget | 3e5–3e6 steps | 15 k PPO epochs | 1000 epochs on-policy | **5 folds × 8 rounds × 24 eps × 2 s, aggregated → ~99.8 k records** (`mlptrc5_s1__val.json`) | the same DAgger per genome, plus GA fitness rollouts (5 CRN folds × 100/200 eps) |
| episode | position task; RLtools `EPISODE_STEP_LIMIT = 500` [repo, current SAC recipe, not necessarily the paper's] | not stated | 5 s | **2 s** | **2 s** (`--steps 2000`) |
| DR | none | selective (k_f) | very wide | **none** (the TR argv sets no `--train-*` range) | **none** |
| smoothness | action-magnitude term + curriculum | ‖u_t − u_{t−1}‖, λ 0.4 | ‖a_t − a_{t−1}‖² | none (MSE to the teacher) | none in the fitness (err_sq .256 / stable .205 / steady .358 / pos .182); the delta law smooths structurally |
| train refs | none (position task) | polynomial + zigzag; fig-8 OOD | hold + Langevin | **the fig-8 itself** (T log-uniform; TRL2: 30 % in [3.5, 4.5]), 25 % hold | same |
| sensor | Vicon | OptiTrack 100 Hz | mocap / estimators | mocap model: 1 mm noise, 10 ms delay, 100 Hz, 7 % drop | same |

The 28 features (TRL2 s1 winner): gyro_x/y/z, acc_x/y/z, tgt_r/p/y, roll_err, pitch_err, roll_i, pitch_i, yaw_err,
yaw_err_i, coll_cmd, alt_err, vz, e_x, e_y, v_x, v_y, abp_r, abp_p, ev_x, ev_y, ar_x, ar_y.

### 2.2 Results

Our numbers are TEST, sim, all-in unless marked "nom".

| | T = 15 | T = 5.5 | T = 3.5 | hold all-in 10 s |
|---|---|---|---|---|
| **MLP c5** all-in, RMSExy (fails /3500) s1 · s2 · s3 | 0.221 (782) · 0.225 (1575) · 0.269 (1917) | 0.224 (1100) · 0.205 (1752) · 0.211 (1596) | 0.257 (2149) · 0.265 (2149) · 0.269 (1722) | stable 40.1 · 26.7 · 11.2 % |
| **TRL2** all-in, RMSExy μ (Σ fails, s1–s5) | 0.113 (1267) | 0.161 (1792) | 0.435 (11431) | 2/17500 fails, pos μ 0.251 m |
| **TRL2** nom, RMSE3 / RMSExy μ (Σ fails) | 0.161 / 0.113 (259) | 0.210 / 0.160 (394) | 0.452 / 0.430 (8575) | — |
| L2F real, RMSE / RMSExy | 0.08 / 0.08 | 0.17 / 0.15 | 0.24 / 0.22 | — |
| RAPTOR real CF, RMSE / xy | — | 0.19 / 0.19 | — | — |
| SimpleFlight real, MED xy | 0.016 | 0.028 | 0.051 | — |

TRL2 nominal (from the C107Q TRACK nom lines in `runs.log`), per seed:
- RMSE3 at T = 15: 0.175 / 0.163 / 0.163 / 0.130 / 0.174;
- RMSExy at T = 5.5: 0.191 / 0.164 / 0.153 / 0.145 / 0.147;
- fails at T = 3.5: 3079 / 1834 / 1333 / 1163 / 1166.

MED is a mean and RMSE is a root mean square, so MED ≤ RMSE on the same flight.

### 2.3 What explains our MLP's weak hold and slow-speed tracking

**Evidence (measured):**
- **E1. It flies its own training conditions fine and breaks under the all-in perturbations.** On the 20 VAL units
  (the run's own config, no all-in perturbations) every selected head is **100.00 % stable with 0 fails** (s1–s4). On
  TEST all-in hold it reaches 11–40 %. Capacity and the imitation itself are not the problem on the training
  distribution.
- **E2. The hover version of the same recipe has a known cause (CTRL-96/97).**
  - The plain ReLU MLP has a latency cliff: 0/500 fails at ≤ 8 ms, 500/500 at 12 ms (VAL, n = 1). The WNN has 0 fails
    at 12 ms.
  - The CTRL-97 TEST fixes worked on hover all-in 10 s:
    - DR-trained MLPs: 82–94 % stable (`mlp*dr`);
    - capped-activation MLP (b): 72 / 96 / 98 % (`mlpbcap`);
    - plain MLP base: ~47 % (n = 1 VAL).
  - The CTRL-108 head is the plain recipe again (ReLU, no DR), now paired with TR.
- **E3. At T = 3.5 the MLP fails fewer episodes than TRL2 on the same seeds**: 2149 / 2149 / 1722 vs 3312 / 2849 /
  1857 (s1–s3; Σ 6020 vs 8018). The MLP reads ar and ev as continuous values with no ladder. TRL2's ar ladder still
  saturates: ar_y is 75.4 % past ±2.42 m/s² at T = 3.5 (C107Q SAT).
- **E4. Its DAgger rounds are noisy.** In-training round evals on the 2 s fig-8 are stable 0.55–0.95 per round (e.g.
  s1 fold 1: 0.00 … 0.90, then 0.55 in the last round). "Best round" checkpoints are 1–6 of 8.

**Hypotheses (not measured), ranked:**
1. **H-M1 (most likely): the latency and perturbation cliff again (E1 + E2).** The unbounded ReLU learns a high-gain
   policy with no delay margin. The 8–12 ms latency on every all-in episode then crashes hold and slow tracking.
   The fast figure leaves less time for that gain to bite. **The nominal-cell scoring now running (`C108 MLP NOM`)
   is the direct test**: if the nominal fig-8 and hold fail counts collapse versus all-in, H-M1 holds. A cap or DR
   variant on the tracking pair (the CTRL-97 levers) is the confirming intervention.
2. **H-M2: no DR.** L2F also trained without DR, but its sim had no unmodelled latency stress. SimpleFlight showed DR
   helps exactly where the model is wrong (k_f). Our all-in TEST is built on ranges the training never saw.
3. **H-M3: the activation.** L2F uses tanh and SimpleFlight ELU + LayerNorm. Our ReLU head is unbounded and was 2×
   worse than capped on hover (E2).
4. **H-M4: the data budget and the 2 s horizon.** ~1e5 aggregated records against 3e5–2e7 steps in the literature.
   No record is ever beyond 2 s, but the hold read is 10 s and the figure read is 4 laps.
5. **H-M5: size.** 327 k params against 2–14 k in the literature. Over-parameterised regression onto bank labels may
   be why the survivors' RMSExy is 0.22 m at T = 15 (vs TRL2 0.11) when the teacher is precise.
6. **Not the explanation:**
   - Missing action history at the CTBR level: SimpleFlight measured u_{t−1} as slightly harmful at CTBR. The L2F
     history ablation is at the RPM level with τ 0.15 s.
   - The teacher: it flies 100 % at T = 5.5 and 99.9 % at T = 3.5 (CTRL-107 H2).

---

## 3. A literature-faithful MLP rival: replication spec

### 3.1 Which paper first: **SimpleFlight**, imitation-trained, then (optional) its RL

**Why SimpleFlight first:**
- It matches our pipeline on every axis except the learner. Same airframe (CF2.1), output level (CTBR), decision
  rate (100 Hz), sensor class (mocap at 100 Hz), and benchmark (the figure-8 at T = 15 / 5.5 / 3.5 that our TEST
  already flies).
- It holds the best published Crazyflie numbers.
- L2F needs the RPM output level (taxonomy 5.1), and its key trick (the 32-step action history) exists for that
  level. Replicating it means changing the output level, so the comparison to the CTBR WNN would no longer be paired.
- RAPTOR's student is the closest method to ours (imitation of a privileged teacher). But its value is
  cross-airframe adaptation through a GRU, which needs a new recurrent forward plus BPTT, and its distribution is
  much wider than our 35 units. It is a good second replication; section 3.4 gives the cheap subset.

**The split we can do honestly:**
- **R1, SF-arch by DAgger (the replication now):** SimpleFlight's inputs, architecture and smoothness term, trained
  by our existing DAgger on the privileged MPCOF teacher. It isolates *inputs + architecture*. It is disclosed as
  "SimpleFlight inputs/architecture, imitation-trained".
- **R2, SF-RL (later, priced, Luiz decides):** PPO with SimpleFlight's reward on our Rust sim. It isolates *RL vs
  imitation*. This is the only arm that can beat its teacher.

### 3.2 R1 spec (minimal changes, TEST protocol unchanged)

- **Inputs (SF):**
  - Δp_k = p_ref(t + 0.05·k) − p for k = 1..10, WORLD frame (30 values);
  - v;
  - R as 9 values from the sensed attitude (our sensed quaternion → matrix).
  
  The equal-information note: the WNN does not see a 0.5 s preview today. R1 must be read as "MLP + preview vs WNN
  without", **or** paired with the WNN preview lever (§4, lever 3) so that both see it. I recommend running R1 twice
  at n = 3:
  - **R1-sf**: the exact SimpleFlight inputs;
  - **R1-sf28**: our 28 features + the same 30 preview values.
  
  This tells us whether the preview or the representation carries any gain.
- **Architecture:** SimpleFlight states "three-layer MLP, ELU, LayerNorm, 256". R1 = Dense(in→256) → LayerNorm → ELU
  → Dense(256→256) → ELU → Dense(256→4) linear. The exact layer split is our reading (§6). Params ≈ 78 k [derived:
  in = 42: 42·256+256 + 2·256 (LayerNorm) + 256·256+256 + 256·4+4 = 78,340]. Also run one **equal-memory** width (327 k) so the CTRL-108 sizing rule still holds.
- **Output:** the paired spec's CTBR delta law (unchanged), as CTRL-108.
- **Training:**
  - the same DAgger driver (`ctrl84/mlp_baseline.py --pair`), the same CRN folds, HP grid and VAL rule;
  - plus the SF smoothness term as a fitter regulariser: L = MSE + λ_s·‖ŷ_t − ŷ_{t−1}‖² over consecutive records of
    a rollout, λ_s ∈ {0, 0.4 in normalised units} added to the pre-declared grid;
  - the records must keep their per-episode order, which they do today;
  - **no DR** (SimpleFlight's DR is SysID-plus-selective and our plant is the model).
- **TEST:** unchanged. `ctrl83/allin.py` all-in 10 s mocap plus `ctrl101/track.py` T = 15 / 5.5 / 3.5, cells `all`
  and `nom`, the same 35 units × 100 eps.

**Code needed (Rule 6b: priced, not fenced):**
- (a) Rust `MlpAct::Elu` plus an optional LayerNorm in `mlp_head.rs`, with CPU / Metal parity tests in `cargo test`.
- (b) A preview feature block: N future reference offsets on `TrackObs` (the reference table is already precomputed
  and indexed by physical step, `ctrl101_trajectory_tracking_design.md` §1), behind a flag, flag-off byte-identical,
  an ABI bump, `feature_layout.py` names, and the Metal live fill. Lever 3 needs the same block, so it is built once.
- (c) The fitter smoothness term (Python / torch).
- This is all controller-wheel work (`ram_controller`, swap-free).

**Cost** (agent time for the code; worker time measured from the CTRL-108 campaign, light, CPU scorer):
- Code: (a) ~0.5 day, (b) ~1–1.5 days (shared with lever 3), (c) ~0.5 day, plus review.
- Per seed per arm: train ~35–40 min; all-in ~14 min; track ~2.3 h (T = 15 takes 5,100–5,200 s on the light CPU
  scorer); nominal ~1.5 h. That is **~4.5 h light wall per seed-arm**.
- R1-sf + R1-sf28 at n = 3 is **~27 h light wall**. It co-runs with the IDS worker and one phased_ga like CTRL-108
  does, so it is never a heavy runner.

### 3.3 R2 spec (RL; priced only)

- PPO, CTBR, 100 Hz.
- Inputs as R1-sf.
- Reward: r_task (normalised tracking) + 0.4·r_smooth(‖u_t − u_{t−1}‖).
- Train on SimpleFlight's polynomial + zigzag mix so that the fig-8 stays OOD as in the paper.
- 15 k epochs.

**Needs** a vectorised step / reset API around the Rust rollout (today the rollouts are whole-episode calls), plus a
PPO loop in torch. Code ~4–6 days. Compute: 15 k epochs × a batch we choose (Fig. 5 shows only "larger is better"),
order 10–30 GPU-hours on the M4 Max. **That GPU belongs to the IDS worker**, so R2 waits for an IDS gap. It is the
right experiment for the paper's "WNN vs RL-MLP" claim, and the wrong one to run first.

### 3.4 Cheap RAPTOR / L2F subset (any time, mostly flags)

On the existing 2×555 head, run the two CTRL-97 levers on the tracking pair:
- `mlptrc5dr`: DR over the all-in ranges (the ABI-70 training-only flags);
- `mlptrc5cap`: activations capped at the in-range p99.5.

Plus RAPTOR's "on-policy, no aggregation" as a DAgger variant (fit each round only on that round's records). The
first two need no new Rust: the CTRL-97 scripts exist; the pairing change is in `mlp_ids.PAIRS`. ~4.5 h light per
seed-arm. **This is the test of H-M1/H-M2, and the fairness row the paper must carry anyway** (memory
`project_wnn_mlp_gap_is_latency`: never claim WNN ≫ MLP without the DR and capped baselines).

---

## 4. TRL2 (WNN) improvement levers, ranked

### 4.1 The T = 3.5 failure anatomy (C107Q PROBE / SAT, TEST all-in, s1–s5)

- **T = 15 and T = 5.5: the crashes are altitude runaways.** Every classified crash is z-dominated: T = 15 300/300,
  300/300, 339/339, 32/32, 205/205; T = 5.5 366/366, 422/423, 459/459, 197/197, 205/205. Crashed z RMS is 0.65–0.80 m
  against xy 0.15–0.25 m.
  - Most crashes come after 2 s (drift ≥ 2 s): T = 15 277/309, 224/364, 309/344, 22/39, 196/211.
  - Crash median 2.7–16.5 s.
  - Strong airframes (asym ≥ 1.05) take ~50 % of the crashes (162/300, 139/300, 169/339, 27/32, 119/205) but are ~23 %
    of survivors' episodes (e.g. s1: 730 of 3191).
  - The ABI-79 trace showed that every crash is a **climb**.
- **Nominal slow-speed precision is z-limited too.** At nom T = 15, RMSE3 0.161 vs RMSExy 0.113 implies **~0.115 m RMS
  altitude error** [derived], about as large as the whole xy error. L2F's slow e equals its exy (0.08 / 0.08), and
  RAPTOR reports its error as "mostly in the x-y plane".
- **T = 3.5: the crashes are lateral and compounding.** z-dominated crashes are only 492/3281, 653/2817, 637/1845,
  305/1672, 238/1681.
  - Crashes spread over laps 1–4 (s4: 516 / 493 / 377 / 288).
  - 87–95 % come after 2 s.
  - Survivors' xy RMS is 0.35–0.48 m.
  - **ar_y is 75.4 % and ar_x 45.9 % past ±2.42 m/s²**, and ev_y is 11–48 % past ±0.53 m/s (SAT).
  - The teacher flies 99.9 % here (CTRL-107 H2): the gap is the student.

### 4.2 The levers

| # | lever | hypothesis (one clause) | evidence | expected effect | cost | Rust / ABI |
|---|---|---|---|---|---|---|
| **1** | **CTRL-104 + a longer training horizon**: the a2 time-weighted loss-of-track term (weight 0.20, confirmed) **with 4–5 s folds AND 4–5 s DAgger rollouts** (`--steps 4000–5000` moves both, plus VAL and calibration) | does training and selecting on the horizon where the crashes happen cut the post-2 s crashes | 85–95 % of crashes at every T come after 2 s; crash medians 2.7–16.5 s; the 2 s pos term is blind to them (CTRL-107 H5). DAgger only corrects states the student visits, and at 2 s it never visits lap 2. RAPTOR 5 s, DATT 10 s. | fewer drift climbs at 15 / 5.5 (the z runaways are slow, 0.07–0.14 m/s) and fewer lap 2–4 lateral losses at 3.5 | a2 term in GA scoring (flag-off identity) plus prereg; runs ~2–2.5× (h10 cost 298 vs 57 min, so h4–5 ≈ 2–2.5 h/run). n = 3 ≈ 7 h, n = 5 ≈ 12 h heavy | **yes** for a2 (the scorer needs the per-episode loss time; the track sink has it); the horizon itself is a flag |
| **2** | **Ladder resolution for the tracking rows**: push ar past 2.42 (e.g. `ar=0.1:17` → cuts 0.10 / 0.36 / 1.30 / 4.71, prereg table) and/or more cuts for ar/ev only | does resolving the fast-demand band let the student scale tilt with the demand | 75 % of ar_y past the outer cut; the MLP (continuous ar) fails fewer at 3.5 on s1–s3 (Σ 6020 vs 8018). CTRL-107: the ladder alone did not pass (TRL), but with fastmix (TRL2) it gave Σ 11431 vs 15228. | fewer lateral fails at 3.5; neutral at 15 / hold if the inner cuts stay (0.10 kept) | **flag-only** for the range (`--track-input-range` exists); more cuts per group may need code (bpf is global). ~1 h/run, n = 3 ≈ 3.5 h | range: no; per-group cut count: probably Python calibration only |
| **3** | **Reference preview rows**: K future offsets p_ref(t + τ_k) − p (or a_ref at 2–3 leads) over ~0.3–0.6 s | does lookahead cut the compounding lateral lag at 3.5 | DATT: 1 point fails, 0.6 s best (0.055 vs 0.240 at 0.3 s); SimpleFlight 10 × 0.05 s; RAPTOR names the missing lookahead as its agile bottleneck. Ours has a single a_ref(t + 0.15). | the largest on lateral 3.5 if the student uses it. **Caveat:** under imitation the student mainly copies a teacher whose law uses a_ref(t + 0.15) and current errors, so preview gains come from the GA fitness, not the labels [hypothesis]. Lower expected value than in RL. | the shared preview block (§3.2 b) plus ladders for the new rows. ~1–1.5 days code; n = 3 ≈ 3.5 h | **yes** (TrackObs rows, Metal fill, ABI) |
| **4** | **Altitude channel**: fly the never-flown **TRPL2** = TRL2 + `--alt-integral pi` | does the slow altitude integrator plus fast coverage remove TRL2's z-dominated slow-speed crashes | TRPL vs TRL survivors z RMS 0.055 vs 0.139 (s4, T = 15) and 0.054 vs 0.118 (s5), so PI removes the offset. It did not cut fails (TRPL 302 vs TRL 276 at s4, T = 15; 156 vs 115 at s5) and moved them to launch (s4: 147 launch / 155 drift). CTRL-106 decision pending. | lower nominal RMSE3 at 15 / 5.5 (the 0.115 m z term); fails uncertain | **flag-only**, ~1 h/run, n = 3 ≈ 3.5 h | no |
| 5 | **Fast-T coverage, next step**: fastmix share 0.3 → 0.5, or band [3.5, 5] | does more fast data fill the cells levers 2 / 3 open | TRL2's fastmix was the effective half of CTRL-107 (TRL alone failed P1) | more 3.5 gain; watch T = 15 and hold (TRL2 already cost hold pos 0.251 vs 0.226) | flag-only, ~1 h/run | no |
| 6 | **Smoothness / action-rate term in the fitness** (‖Δu‖, as SimpleFlight λ 0.4 / RAPTOR) | does penalising action jumps reduce the launch climbs and the lap-1 lobe exits | literature only (SimpleFlight Table I: the best of 7 smoothness forms). We have no measurement of the WNN's action roughness at the crashes. | uncertain; may cost agility at 3.5 | GA fitness term (Rust scorer metric) plus prereg; discuss first (fitness change) | yes |
| 7 | **Delta-accumulator state as input** (`--obs-rate-err`, existing flag, CTRL-69 a4) | does exposing the hidden rate-setpoint state help under the delta law | L2F's history argument applies to hidden actuator state; but SimpleFlight says not needed at CTBR, the delta leak 0.7 gives only ~28 ms memory, and CTRL-69 on hover was not adopted | small | flag-only, ~1 h/run | no |
| 8 | **Training-reference diversity** (polynomial / Langevin refs instead of fig-8 only) | is the WNN's fig-8 result in-distribution memorisation | SimpleFlight and RAPTOR keep the fig-8 OOD; we train on it | **a paper-validity lever, not a score lever**: expect slightly worse fig-8, but an honest OOD claim | Rust `TrackSpec` kinds plus ABI | yes |

**Top 3 by expected gain per worker-hour:**

1. **Lever 2.** The cheapest; flag-only.
2. **Lever 1.** The biggest evidence base (85–95 % of crashes are post-horizon at every T). It is the next scheduled
   item anyway: CTRL-104 is unblocked on TRL2.
3. **Lever 4.** Flag-only; aimed at the z error that dominates slow-speed precision. Its fail effect is uncertain.

**Lever 3** is the best literature-backed lever for 3.5. It is a rebuild, and should go with R1 (§3) so the preview
block is built once and both learners get the same information.

Suggested order (one controller run at a time):
1. Lever 2 + lever 4 as one small two-arm queue (TRL2 + ar=0.1:17; TRPL2), n = 3 (~7 h).
2. The CTRL-104 prereg (a2 + 4–5 s horizon) on the winner.
3. Then the preview block (lever 3 + R1).

**Each of these is a separate decision for Luiz.** Levers 1 and 6 change the fitness, so they need discussion
first.

---

## 5. Already running (do not duplicate)

- `C108 MLP NOM` (the nominal fig-8 of mlptrc5 s1–s5) is the direct test of H-M1.
- The CTRL-108 campaign s4–s5 (all-in plus track) is still in progress.

## 6. Claims I could not verify

- **L2F deployment rate.** Fig. 1 labels the deployment "500 Hz", but the sim step is 0.01 s (100 Hz). How the
  100 Hz-trained policy ran at 500 Hz on the firmware is not stated in the main text.
- **L2F episode length, batch size and learning rate** as used in the paper (TD3). The only numbers found are in the
  CURRENT RLtools SAC recipe (`STEP_LIMIT 200000`, `EPISODE_STEP_LIMIT 500`, hidden 32, batch 64, lr 1e-3), which is a
  later recipe, not the paper's. The 64-hidden / tanh / N_H = 32 values are from the original `learning-to-fly`
  repo's `master`, which may have moved since publication.
- **L2F curriculum constants** (C_init, C_target, the multipliers) are in the supplementary material, which I did not
  read.
- **SimpleFlight:**
  - the exact per-layer widths (only "three-layer … output dimension 256"), so the R1 architecture is our reading;
  - the batch-size values (Fig. 5 only);
  - which DR setting the final policy used;
  - the reward r_task form.
- **RAPTOR:**
  - the DR ranges are from our earlier digest, not re-read in this pass;
  - the dense input-layer activation is not stated in the text I read.
- **DATT:** the exact observation vector beyond the ablation descriptions (body-frame p, v, R; the reference window;
  the feedback term; d̂).
- **Cost and expectation figures:** the code-time estimates and the R2 GPU-hour range are estimates, not
  measurements. The T = 3.5 "MLP fails fewer" comparison is n = 3 and crosses learners, so it is direction only.
- **Not checked:** whether the MPCOF teacher's TT-0 law itself uses a_ref(t + 0.15) or a_ref(t). It matters for
  lever 3's imitation caveat.
