# CTRL-147 — Teacher-free WNN controller: design (4 arms)

Status: DESIGN ONLY (11/12/2026). No code, runs or wheel builds yet. Everything here goes to Luiz for discussion before
implementation (CLAUDE.md: a new training paradigm is designed and discussed first).

Goal (Luiz 11/12): a WNN controller trained from **reward only**, with no MPCOF/PID/LQI anywhere: not as cell labels,
not as the universe recorder's driver, not as the calibration driver. The paper gets a "WNN, no teacher" row next to the
teacher-trained WNN and the SimpleFlight PPO MLP (CTRL-110).

## 0. Where a teacher enters today (all of these have to go)

| # | Site | Today | Teacher-free replacement |
|---|------|-------|--------------------------|
| T1 | Cell writes | `dagger_train.rs`: privileged MPCOF labels, `--write-rule vote:0.1`, inside every NEURONS-stage genome eval (Lamarckian) | Arm G (GA-Memory v2) or arm R (reward-modulated writes) |
| T2 | Address universe | `record_address_universe`: `reference_cfg` = the teacher flying the plant (CTRL-92 note in `ga_memory.py`) | Recorded from the **student's own** closed-loop rollouts (`student_records.rs` capture path) |
| T3 | Thermometer thresholds | `fit_calibration`, regime `flown`: samples from the reference driver | New regime `self`: the EMPTY student flies the training draws, plus the fixed ladders that already exist (`--input-outer-range`, `--track-input-range`, dense gyro/tilt/yaw ladders), **frozen** after init |
| T4 | Search fitness and stage-select | err/stable/steady are measured against `AttErrRef` = the classical position loop's tilt with yaw 0, i.e. **the teacher's attitude law** (ruling `docs/ctrl110_ppo_selection_ruling.md` §2) | SimpleFlight code reward `sf_reward` (`ppo_env.rs`), the same reward the PPO rival trains on. Selection = final checkpoint at a declared budget, the CTRL-110 rule |
| T5 | NEURONS-stage arch fitness | each arch genome is DAgger-trained before it is scored | v1: arch **frozen** (base shape, fresh seeded connectivity). Arch search only for the winning arm, later (D3) |

Not a teacher, but needs a ruling (D1): `--obs-tilt-ref-err` / `--att-err-ref tilt` give the student an input that is
the classical position loop's commanded tilt. It is a hand-built **feature**, not a label. `--teacher-hover derived` is
airframe physics (m·g/k), which PPO's thrust mapping also uses, so it is allowed.

**Guarantee by construction:** `--teacher none` adds a `Teacher::None` variant in Rust. Any `label()` or `drive()` on it
returns `Err` (loud, never a silent default). One integration test runs the full arm pipeline (T1 to T5) with
`teacher=none` and asserts a teacher-call counter of 0.

## 1. Substrate facts that shape the design (from the code)

- **Base shape** (TRPL2H5OTB10, `logs/controller/ctrl48/…trpl2h5otb10_full_s1.out`): CTBR output (banks T,p,q,r),
  levels_per_motor 64, so 256 output neurons. 24 bits/neuron, **state_neurons = 0**, delta law (leak 0.7, max 0.6),
  memory_mode BINARY, write=vote:0.1. The DAgger winner holds **236 998** written output cells (~925 per neuron).
- **There are no recurrent state bits in the base.** GA-Memory v1's diagnosis ("universe recorded under EMPTY cells,
  so state bits are constant and the policy is near-feedforward") came from the 2-layer attitude substrate of 05/2026.
  Today the recurrence sits in the delta accumulator, the integral features (alt PI, per-axis I, yaw-err I) and
  collective_cmd. Those are deterministic functions of the policy's **own** trajectory. The v1 failure carries over in
  that form: the universe was the teacher's visit distribution, so the cells the evolving policy actually reaches read
  EMPTY and evolution cannot shape them. Growth from the policy's own rollouts is still the fix. "Recurrent state bits
  vary" becomes "the integral, accumulator and error features cover the policy's distribution".
- **v1 result** (25/05): 10.50°/5 % stable vs PID 2.49°/100 %, untrained 22.62°/0 %, pop 50 × 50 gens in 38 s. Three
  things went wrong at once: a teacher-recorded universe, a tiny budget, and a pre-CTBR substrate. It is not a ceiling.
- **GA-Memory throughput today:** a stage-4 MEMORY run on the base shape logged **117 s/gen** (pop 50, 200 eps,
  2000 steps, GPU, `…trl2_full_s5.out`). That run was warm-started on DAgger cells, and every offspring was worse than
  its parent for 6 gens: random mutation of a trained memory is destructive. Arm G starts from EMPTY, so that
  failure does not apply, but it is a warning about mutation scale.
- **BINARY in the controller is ONE thing, not two.** `cell_mode.rs` defines BINARY as the ram_core `CellMode` BINARY
  (classical WiSARD **1-bit cells**, TRUE→1 else 0, the same cell as IDS memory_mode 3). The antagonist E/I decode
  is **forced** by it: `validate_output_decode` refuses cumulative+BINARY, because an untrained 1-bit bank decodes to
  the floor. The memory note "controller BINARY = antagonist decode" describes the consequence, not a separate
  meaning. The free axis is the **decode topology of QUAD**: `--output-decode antagonist` exists (03/08) so that QUAD
  can drop its 0.75 neutral and 3:1 authority asymmetry.
  **Recommendation:** BINARY arms = controller BINARY (1-bit cells + antagonist, the production mode, matching the
  teacher row). QUAD arms = QUAD_WEIGHTED **+ `--output-decode antagonist`**. The QUAD vs BINARY contrast is then
  purely cell granularity (2-bit nudging vs 1-bit overwrite), which is the teacher-free question. The current
  ablation confounds three things (cell width, decode, neutral); this design does not.

## 2. Shared prerequisites (phase 0, both arms)

1. `sf_reward` moves from `ppo_env.rs` into a shared `controller/sf_reward.rs`. It is accumulated per episode in the
   GPU scorer (`controller_rollout.metal`) and its CPU twin (`cpu_score.rs`) as one extra output buffer. Three-way
   parity test: Metal sum == cpu_score sum == ppo_env per-decision sum (QUAD and BINARY, with crash termination
   d > 1 m).
2. `Teacher::None` + the `--teacher none` guard (§0).
3. Calibration regime `self` (T3) and a **student-driven** universe recorder (the `student_records.rs` capture with
   the WNN itself flying, rayon over episodes).
4. Controller wheel only (ABI 89 → 90). No ram_core change: the weighted vote tally (`VoteShare::delta(toward, w)`)
   and the QUAD nudge are already shared primitives, so **no worker swap** is needed.

## 3. Arm G — GA-Memory v2 (arms **G-Q**, **G-B**)

**Algorithm.**
1. Fixed arch (base shape, connections from the RF sampler with the run seed; the teacher-trained winner's
   connections are never reused). Thresholds from regime `self`, frozen.
2. U₀ = addresses visited by the EMPTY controller plus 8 random-cell controllers on TRAIN draws. Population: 1 all-EMPTY
   genome plus 49 sparse random perturbations of it (one EMPTY seed, not a single-genome seed).
3. Evolve **R = 20 gens** on fitness = mean `sf_reward` return over the CRN pool (5 eval folds, accumulate). Elitism,
   uniform keyed crossover (`memory_crossover_keyed`, Python export removed CTRL-171 / controller ABI 107), mutation as below.
4. **Grow:** fly the top 5 elites on fresh TRAIN draws with address capture. Union the new (neuron, addr) into U.
   New cells enter every genome as the unwritten value. **Growth is behaviour-neutral by construction**, because an
   absent cell and an unwritten cell read the same (QUAD EMPTY 0.75, BINARY FALSE). The parity test pins it: same
   genome scored over U_k and over U_{k+1} gives bit-identical results, CPU and GPU.
5. Repeat 3–4. Cap |U| at `--max-cells` with pruning of cells that are still unwritten and that no elite visited in
   the last 3 rounds.

**Genome size:** expect 0.25–2 M cells (the DAgger winner writes 237 k; an exploring population visits more).
Genomes live in `GenomeCells` (Rust); the Python `list(...)` values in `MemoryGenome` do not scale to 10⁶ cells and
must go.

**Mutation per mode.** It is **visit-weighted**: a fixed count k (start 64, adapted with the 1/5 success rule) of
cells, drawn in proportion to the elite visit counts from the last growth capture. Mutating unvisited cells is
neutral drift across 10⁶ dims, and that drift is the main reason v1-style rates waste the budget.
- QUAD: ±1 nudge step (`memory_mutate_values` quad path; Python export removed CTRL-171 / ABI 107, core `mutate_values` stays), clamped to 0..3.
- BINARY: bit flip. An E/I pair operator (flip E at level l and I at level l together) is an option, off by default.
- Counter-RNG keyed on (seed, gen, genome, cell), so the result is reproducible whatever the order or thread count.

**Budget** (measured anchor 117 s/gen at 200 eps × 2000 steps; scaled to 32 eps × 5000 steps): ~50 s/gen.
400 gens + 20 growth rounds ≈ **6 h per seed per mode**. Feasibility gate: 60 gens ≈ **1 h**. Full n=3 × 2 modes ≈
36 h.

**Lives in:** Python `ga_memory.py` (v2 path) + a new `universe_grower.py` (one class). Rust: scorer reward buffer,
student recorder, visit-weighted mutation in `memory_ops.rs`.

## 4. Arm R — reward-modulated writes (arms **R-Q**, **R-B**)

The rule is associative reward–penalty (A_R-P, Barto & Anandan 1985) on stochastic binary units, which is exactly
what a RAM output cell is under a coin read. QUAD + coin = a 2-bit probabilistic RAM (pRAM; pRAM reward-penalty
training, Gorse & Taylor, **citation to be verified by paper-scout before it goes anywhere**).

**Exploration (stochastic decode).**
- QUAD: the existing QSR coin (`DIST_CH_MEM_COIN`, CPU/GPU-mirrored). Level l fires with p = weight ∈
  {0, .25, .75, 1}, with an ε-floor `p ∈ [ε, 1−ε]` so that saturated cells keep exploring. An untrained antagonist
  bank gives σ ≈ 0.054 raw-decode units (64 levels × 0.75 coins), close to PPO's initial σ ≈ 0.1.
- BINARY: a deterministic cell, so exploration is an ε-flip on read (a **new** coin channel id; the registry says
  never renumber). ε₀ = 0.25 gives the same σ as QUAD at init. Anneal to 0.05.
- Greedy decode (evaluation, TEST) = the normal deterministic read. For QUAD that is E[coin decode], so the
  deployed policy is the mean action.

**Algorithm (one iteration).**
1. Fly **32 ICs × 2 coin seeds** (antithetic CRN twins: same IC, reference, weather and plant draw) on TRAIN with
   the stochastic decode, on CPU rayon. Reuse the `dagger_train` episode/plant/sensor/reference loop with the teacher
   removed. Record per decision t: the 256 addresses, the 256 fired bits b, and r_t = `sf_reward`.
2. Returns G_t = Σ γᵏ r_{t+k}, γ = 0.99 (PPO's). A crash stops the sum. Truncation at T is not bootstrapped (a
   stated bias; the time-aware variant is D5).
3. Advantage A_t = G_t − G_t(twin), normalised by the batch SD. The twin is the baseline, with no critic. A RAM
   value critic would be a new neuron use and needs discussion (D5).
4. Tally, order-independent: for every visited (j, addr_jt), vote += w(A_t) toward b_jt if A_t > 0 and toward ¬b_jt
   if A_t < 0. w = clamp(round(4|A|), 0, 8) is an integer weight, so the ram_core `VoteShare` tally applies as is.
5. Commit once per iteration, only where |net| ≥ κ (hysteresis):
   - QUAD: one nudge step in the sign of net. The 4-state lattice gives inertia.
   - BINARY: set the cell to sign(net). This is the 1-bit overwrite, and κ is its only damper.
6. Every 25 iterations: greedy GPU score on the TRAIN pool to keep a logged learning curve, and anneal ε. The
   final memory at the declared budget is the result. No checkpoint picking, as for PPO.

**Credit assignment.** Output layer only, and that is **exact** for the base: sn = 0 means there is no hidden RAM
layer to credit. Temporal credit flows through the discounted return, and the recurrence (accumulator, integrals) is
deterministic plant-side state. With sn > 0, state cells are stochastic units too and the same team-A_R-P rule applies
to them. That is out of scope for v1: it needs a state-bit coin on GPU and adds variance.

**Risks.**
- One scalar advantage is shared by 256 units, so the gradient is high-variance. Twins and many visits per cell
  mitigate it. A per-bank reward split is a v2 option.
- BINARY oscillation: a cell flips every iteration when the evidence is near zero. κ plus the ε anneal handle it, and
  this is exactly the granularity effect the Q/B contrast measures.
- Premature determinism in QUAD: strong cells stop exploring. The ε-floor handles it.
- Non-stationarity: changing cells moves the visited addresses. That is on-policy and expected.

**Budget** (estimate, to be measured in the smoke): 64 episodes × 5 s per iteration ≈ 2–4 s at 8 threads.
2000 iterations ≈ **1.5–2.5 h per seed per mode** (×4 at the light-runner 2 threads). Feasibility gate:
300 iterations ≈ **20 min**. Full n=3 × 2 modes ≈ 12 h. Decisions consumed (64 M) are reported next to PPO's
(256 × 32 × iterations) and arm G's (~320 M).

**Lives in:** a new Rust `controller/reward_writes.rs` (trace rollouts, tally, commit; PyO3 in `controller/lib.rs`).
Python `wnn/control/reward_write_trainer.py` (one class + a typed config dataclass) orchestrates only.

## 5. Common to all 4 arms

- **CLI** (phased_ga): `--teacher none --cell-trainer {ga_memory_v2|reward_writes} --fitness sf_reward
  --calib-regime self --skip-stages neurons,connections,bits` (frozen arch), `--memory-mode {QUAD_WEIGHTED
  --output-decode antagonist | BINARY}`, `--num-eval-folds 5`. Every new key goes into `KNOWN_PARAMS`.
- **Flag-off identity:** without the new flags, phased_ga at ABI 90/91 reproduces ABI 89 byte-for-byte. The proof is
  the experiment driver's `--gate` determinism on s1 plus all cargo tests (the 14 parity sweeps included).
- **Determinism/parity tests (cargo, `--no-default-features`):** sf_reward three-way parity; growth neutrality (CPU
  + GPU); counter-RNG mutation order and thread invariance; ε-flip coin CPU == Metal; tally invariance (RAYON 1 vs 16
  gives identical committed cells); zero-advantage gives an unchanged memory; a toy bandit (1 neuron, 1 address,
  reward iff fire) converges to TRUE in QUAD and BINARY; the teacher-call counter is 0.
- **Evaluation:** identical to every arm. The same all-in 10 s + mocap scorer on the **35 CF2.1 TEST units ×
  100 eps**, the track read (periods 15/5.5/3.5), every column plus **track-fail %**. Per the CTRL-110 ruling, pos +
  track-fail is the like-for-like read against PPO and the literature, and stable/err/steady are reported **labelled
  teacher-referenced**. n=3 (s1–s3) first, n=5 if ambiguous, mean±SD over all seeds.
- **Smoke vs gate.** The smoke is plumbing only (tiny budget). The feasibility gate is s1 at the gate budget, read on
  **VAL**, and it **stops the arm** unless both hold:
  (a) VAL mean sf_return > the EMPTY-memory controller + 3 SD (EMPTY scored on 5 coin/IC seeds);
  (b) VAL track-fail ≤ X % (proposal X = 50) **and** VAL house stable ≥ Y % (proposal Y = 20, reported only as a
  sanity floor).
  A gate failure is a result: it is logged on the story, and the arm is not re-tuned on VAL.

## 6. Recommendation (order)

1. **Phase 0** prerequisites (§2) + the plumbing smoke. ~1 agent-day of code, controller wheel only.
2. **Arm R first, R-Q then R-B gates** (~20 min each). R reuses the DAgger trace loop and the vote tally, gives every
   visited cell direct credit, and is ~3× cheaper than G. R-Q (pRAM with built-in exploration and lattice inertia)
   is the likeliest to learn. R-B is the paper's like-for-like row against the BINARY teacher row.
3. Full n=3 for every R mode that passes its gate.
4. **Arm G gates (G-B, G-Q)**, then n=3 for whichever passes. G is the high-risk arm: 10⁶-dim blind search, and the
   v1 history.
5. Later: a hybrid (R writes as the Lamarckian inner loop of G), arch search for the winner (D3).

One controller run at a time. IDS keeps priority.

## 7. Open decisions for Luiz

- **D1** Inputs: keep the house features, including `tilt_ref_err` (a classical position-loop tilt as an *input*,
  not a label)? Or use SimpleFlight-like inputs for the no-teacher row? Recommendation: keep them, state it in the
  caption, and add an sf-obs variant only if a reviewer would see it as a teacher.
- **D2** Thresholds: regime `self` frozen at init (recommended), or fixed physical ladders only.
- **D3** Arch: frozen base shape for v1 (recommended), or a GA arch search with R as the inner trainer (each arch
  genome trained for ~100 iterations, about 10× the cost).
- **D4** Gate numbers X (track-fail) and Y (stable), and the declared budgets (G: 400 gens, R: 2000 iterations), all
  fixed before s1 launches.
- **D5** Baseline: CRN twins (recommended) vs a RAM value critic (a new neuron use, needs design); truncation
  bootstrap.
- **D6** Reward: SimpleFlight `sf_reward` for both arms (recommended: it is teacher-free and is exactly what PPO
  optimises) vs the house composite fitness, which is teacher-referenced (T4) and therefore excluded unless D1/T4 are
  re-ruled.
- **D7** Arm count: run all 4 regardless, or skip G when R-B passes well.

## Rulings (Luiz 11/12/2026 ~21:15 EST: "go with your picks")

- **D1** keep the house inputs incl. `tilt_ref_err` (an input, not a label; the teacher-trained arms get the same inputs, so the comparison isolates the training signal; stated in the paper).
- **D2** thresholds calibrated on the untrained WNN's own flights, then frozen.
- **D3** architecture frozen for v1; architecture search with R inside only if an R arm passes.
- **D4** gates accepted: VAL track-fail <= 50 % and stable >= 20 %; budgets G 400 generations, R 2000 iterations (declared before launch).
- **D5** twin-flight baseline; a RAM value critic is a separate future design story.
- **D6** SimpleFlight's code reward (teacher-free; identical to the SF-PPO rival, CTRL-110).
- **D7** fly G (GA-Memory v2) even if R-B passes.
- **D8 (pre-approved overnight 12/12, Luiz may overrule): write cap 1 % of visited cells per iteration.** Arm R's
  commit changes at most floor(0.01 × cells visited in the iteration) cells (QUAD: one-step nudges counted; BINARY:
  overwrites counted); kappa stays 8. When the cap binds, the largest |tally| win, ties by (neuron, address) ascending
  (a pure function of the integer tally: thread count and pair order cannot move it). Flag `--write-cap`, default
  0.01. Why: at kappa = 8 one iteration changed ~19k cells of a winner-grade memory.

Order: shared groundwork (built after the CTRL-146 GPU mission path lands, since both touch the GPU scorer) -> R-Q / R-B VAL gates -> n=3 for each passing arm -> G-B, G-Q. Behind C145Q and CTRL-146; IDS keeps priority.
