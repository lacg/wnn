# CTRL-169: RAM WNN learner on the Kresse & Lampert MuJoCo bodies (design)

Status: DESIGN ONLY (20/12/2026). No code, no wheel builds. Items marked **[LUIZ]** need a ruling before
implementation (CLAUDE.md architecture integrity: no new RAM objects or paradigms without discussion).

Goal: run our natively weightless learner (QUAD RAM writes from DAgger imitation, plus GA connectivity search) on
Ant-v4, HalfCheetah-v4, Hopper-v4, Humanoid-v4 and Walker2d-v4, with the protocol of Kresse & Lampert 2026 (ICML,
`docs/papers/kresse2026_differentiable_weightless_controllers.md`): 1M-step SAC experts, 10 trained models x 1000
deterministic rollouts from random starts, median [q25, q75], plus mean ± sd.

## 0. What the survey found (read from the code, not assumed)

**The drone learner cannot be generalised in place.** `WnnController` (`controller/controller.rs`, 12.4k lines) and
`dagger_train.rs` (6.8k lines) are quadrotor code all the way down: `[f32; 4]` banks, `gyro/accel/target` streams in
`TrajWindow`, the delta law, CTBR alphabet, mixer, inner firmware rate loop, airframe draw, position sensor, teacher
laws (MPCOF/PID/LQI) and drone fitness terms (err², stable, steady, alt, pos). `phased_ga.py` (6.0k lines) and
`evaluator.py` (4.0k lines) are glued to that. Making them generic would touch every drone path the queues pin.

**The shared substrate already is generic, and is exactly the right shape.** In `ram_core`:

| Piece | File | What it gives MuJoCo |
|---|---|---|
| `SparseLayerMemory` | `core/sparse_memory.rs` | the RAM layer (the Rust counterpart of `RAMLayer`/`Memory`; IDS and drone both use it) |
| `ClusterLayout` + `Forward` (`CpuForward`, `MetalForward`) | `core/forward.rs` | per-cluster **mean cell weight** in [0, 1], batched, CPU/GPU parity-tested. With cluster = action dimension and neurons = thermometer levels, that mean IS the drone's Strategy-5 cumulative decode |
| `SparseTrainer` | `core/train.rs` | mode-aware, **order-independent** accumulation (QUAD: OI counter vote; `export_accum`/`import_accum`). An accumulator that persists across DAgger iterations IS DAgger's dataset aggregation, without storing the dataset |
| `cell_write`, `CellMode`, `neuron_memory` | `core/` | QUAD_WEIGHTED cells, `cell_to_weight`, one write semantics |
| `neighbor_search`, `neuron_budget`, `connection_prior`, `receptive_fields`, `feature_specialisation` | `core/` | GA/TS operators over flat cluster genomes, per-bit sampling priors, family constraints, unit quanta |
| `fitness` | `core/fitness.rs` | domain-blind rank/z combines |
| `counter_rng` | `core/counter_rng.rs` | order-free draws for episode seeds and operators |
| `learn::{CellStore, RewardEnv, FitnessEnv, MemoryGa, reward_write_iteration, evidence_write_iteration}` | `core/learn/` | WNN-15 substrate-neutral learning plugs: the teacher-free arms (CTRL-170) plug in here |

On the Python side `ClusterGenome` (`ram/genome.py`) and `ArchitectureGAStrategy` / `GenericGAStrategy`
(`ram/strategies/connectivity/`) are the IDS-generic GA stack.

**MuJoCo locomotion is the simple case of our controller:** the observation is Markov (qpos, qvel), the SAC actor is
feed-forward, and actions are absolute. So the policy needs no recurrent state layer (the drone base already flies
`state_neurons = 0`), no K-window, no delta accumulator, no inner loop: **one RAM layer, D clusters (one per action
dimension) x L neurons (thermometer levels)**. That is the IDS cluster layout with a regression head.

## 1. Reuse / generalise / new

### 1.1 Reuse as is
- `SparseLayerMemory`, `Forward` (CPU + Metal), `CellMode`/`cell_write`, `neuron_memory::cell_to_weight`: the layer,
  its read and its cells. QUAD_WEIGHTED via `EvalSettings::default()`.
- `ClusterGenome` + `ArchitectureGAStrategy` + `ram_core::neighbor_search` operators: connectivity and per-cluster
  neuron-count search (clusters = action dims).
- `ram_core::fitness`, `counter_rng`, `connection_prior`, `receptive_fields` (optional per-joint families, ablation).
- `representations/thermometer.py` (DISTRIBUTIVE = empirical-quantile thresholds, `informative_thresholds` dedupe drops
  constant/duplicate cuts): the one-time threshold fit, as IDS does it. Fitting is a one-shot numpy fit, not a loop.
- `ram_core::learn` plugs for CTRL-170 (section 6).

### 1.2 Generalise (promote to ram_core as the ONLY implementation; drone keeps identical behaviour)
| Item | From | To | Why |
|---|---|---|---|
| Per-neuron target-bit accumulation | `SparseTrainer::accumulate` takes one-hot class labels only | `core/train.rs`: `accumulate_targets(input, connections, targets: &PackedBits /*rows x num_neurons*/, weights)`; `accumulate(labels)` becomes the one-hot special case over the same `touch` loop | a thermometer action head needs each level neuron's own target bit; one accumulator, two entry points |
| Thermometer target | `controller/cell_mode.rs::output_target_bit` (+ `antagonist_target`, target-levels map) | `core/thermometer.rs::target_bit(d, level, levels, decode)` | the drone and MuJoCo must label levels identically; the controller re-exports it |
| Thermometer encode | the 6-line loop in `WnnController::step_decide` | `core/thermometer.rs::encode_row(values, thresholds, bpf, out_words)` | same; controller calls it (bit-identity pinned) |
| Dense MLP forward (f32 fma, ReLU, ascending-i order) | `controller/mlp_head.rs` | `core/dense_mlp.rs::DenseMlp::forward` | the SAC teacher actor is a 256x256 ReLU MLP; one MLP forward, not two. `mlp_head` keeps its blob format and calls it |

Promotions that touch `ram_controller` move its wheel, so they fly only behind the lineage `--gate`
(flag-off determinism, controller re-score bit-identical) and only when no controller chain is armed.

### 1.3 New
1. **`ram_locomotion`, a 4th cdylib crate** (`accelerator/locomotion/`, Python module `ram_locomotion`, facade
   `src/wnn/locomotion/_accel.py` asserting `ABI_VERSION`). **[LUIZ: new crate]** Reason: it links the MuJoCo C
   library. Keeping that native dependency out of `ram_controller` means a MuJoCo link or dyld problem (we have had
   ld-27106 trouble before) can never break the drone wheel. The worker never imports it, so no worker swap is needed.
   The alternative (a `locomotion/` module inside `ram_controller`) is cheaper by about 0.25 day but couples the
   drone wheel to libmujoco.
2. **MuJoCo env ports in Rust** (`envs/`, one file per body): reset noise, `frame_skip`, obs, reward and termination
   of the gymnasium **v4** envs, on MuJoCo through FFI. gymnasium is a test-time oracle only (parity tests, teacher
   re-scoring).
3. **`RamPolicy`** (`ram_policy.rs`): thresholds + `ClusterLayout` + connections + `SparseLayerMemory` + action affine.
   `act(obs) = low + Forward(encode(obs)) * (high - low)` per cluster. **[LUIZ: composition, not a new neuron]** It
   holds no new cell type, write rule or decode (antagonist = two clusters per dimension, combined as
   0.5 + (mean_E - mean_I)/2, see 3.1). It is to `SparseLayerMemory` what `RAMLayer` is to `Memory`. It still needs
   approval because it is a new network object next to `WnnController`. Long term, the drone's sn=0 output layer
   could sit on it too. That is not part of this story.
4. **`SacTeacher` + `TeacherSource`** (`sac_teacher.rs`): `DenseMlp` hidden layers + mean head + `tanh * scale + bias`
   (the CleanRL deterministic action). `TeacherSource::{Sac(..), None}`. `None.label()` returns `Err`, the CTRL-147 guard.
5. **Locomotion DAgger** (`dagger.rs`), **batched hybrid rollouts** (`rollout_batch.rs`), **test scorer** (`scorer.rs`).
6. **Python package `src/wnn/locomotion/`** (outside `wnn.control`, per WNN-7, so it never moves the drone lineage
   tree): typed config, teacher import, threshold fit, `LocomotionEvaluator`, runner CLI, YAML results.

### 1.4 Not reused (quadrotor-specific, stays in ram_controller)
Plant (`AttitudeSim`, airframes, translation, weather, sensors), mixer/decouple/CTBR, delta law, inner rate loop,
teacher laws (MPCOF/PID/LQI/track law), drone feature layout and twins, drone fitness terms, `phased_ga.py`'s stage
logic, the `control_bench` drone scoring stages.

## 2. Teacher and DAgger loop

### 2.1 Teacher: public CleanRL SAC checkpoints (verified 20/12/2026 on the HF hub)
`sdpkjc/<Env>-v4-sac_continuous_action-seed{1..5}` exists for **all five** bodies (5 seeds each). These are the Open RL
Benchmark CleanRL runs: `sac_continuous_action.py`, 1M steps, CleanRL default hyperparameters. That is **exactly
Kresse's FP training recipe** ("SAC, 1M env steps, CleanRL hyperparameters unchanged"). Model-card mean returns of
seed 1: Hopper 2712.6 ± 884.4, HalfCheetah 11368.3 ± 151.8, Walker2d 5192.6 ± 72.9, Ant 5701.5 ± 75.2,
Humanoid 5264.7 ± 40.9 (Kresse FP medians: 2.8k / 11.5k / 5.0k / 5.6k / 6.2k). Actor: obs -> 256 -> 256 (ReLU) ->
mean/logstd, no observation normalisation; deterministic action `tanh(mean) * scale + bias`. File
`sac_continuous_action.cleanrl_model` = `torch.save((actor, qf1, qf2) state_dicts)`.

Rejected teachers:
- SB3 zoo `sb3/sac-*-v3`: v3 envs (mujoco-py), not v4.
- Minari `mujoco/*/expert-v0`: static offline data (no interactive expert, so no DAgger), recorded on **-v5**
  (`Hopper-v5`, SB3/SAC per its metadata). Usable later as a BC-only comparison row.
- Training our own: 25 CleanRL runs cost days of machine time competing with IDS, for a recipe that is already
  published. Optional only if Luiz wants 10 distinct teachers (see 2.3).

Import (`wnn/locomotion/teacher_import.py`, once per checkpoint): download into its own empty directory, run with
`python -I`, `torch.load(..., weights_only=True)` (the file is a pickle: untrusted), keep the actor only, write
float32 weights as `.npz` (exact binary) + a `.yaml` sidecar (repo, revision sha, sha256, obs/act dims, action
scale/bias, re-scored return). **[LUIZ]** `.npz` is binary, not JSON, but the YAML-only rule talks about "every
research file". 170k floats as YAML is either lossy or huge, so I propose npz for the weight tensor + YAML for
everything else.

### 2.2 MuJoCo stepping: Rust FFI, gymnasium only as the oracle
| Option | Throughput | Verdict |
|---|---|---|
| gymnasium in Python (vector env), WNN + teacher called per step | Python step overhead (~20-40 µs) + a PyO3 crossing + an unbatched teacher per step. This is the GIL-crossing pattern `dagger_train.rs` was written to remove (60M crossings per pop-build) | rejected for production; kept as the **parity oracle** |
| MJX / MuJoCo Warp on GPU | JAX-Metal immature, Warp is CUDA-only | rejected |
| **MuJoCo C through Rust FFI**, whole rollout in Rust, rayon over episodes, teacher in Rust | physics-bound; one `MjData` per thread, deterministic | **chosen** |

FFI: use bindgen against the headers of the **exact pinned** MuJoCo version (struct layouts are version-specific),
linking the `libmujoco` shipped in the pip `mujoco` wheel (one artifact for oracle and Rust). Use the `mujoco-rs`
crate only if the spike shows it links that same library cleanly. Env XMLs are copied from gymnasium's assets with
their sha in the env registry. Python 3.13 venv: needs mujoco 3.x + gymnasium 1.x (v4 envs still ship, deprecated).
CleanRL trained on mujoco <= 2.3.3, so **re-score all teachers on our pinned version** (10 x 1000 protocol where
there are 10, otherwise 5 x 1000) and report those numbers, not the model cards.

**GPU+CPU hybrid (required, not future work).** `rollout_batch.rs` steps B envs in lockstep: CPU rayon runs physics
and the teacher MLP, GPU `MetalForward` runs the policy forward for the whole batch. Two half-batches are
double-buffered so the GPU forwards half A while the CPU steps half B. Rough sizing: Humanoid, B = 1024, 1088 neurons
gives ~1.1M lookups per step, which favours the GPU. Hopper (3 x 64 = 192 neurons) may favour CPU. So the backend is
picked per shape by `default_backend()` + a measured threshold, as IDS does. Writes stay CPU (DashMap / accumulator),
which is the existing architecture.

### 2.3 DAgger with 5 accumulated folds (controller semantics, CLAUDE.md)
Folds are episode-seed pools drawn from an infinite IID stream (the env's reset noise), not dataset partitions, so they
**accumulate**:
```
trainer = SparseTrainer(QUAD_WEIGHTED, layout)           # one accumulator for the whole genome
for fold k in 0..5:                                      # pool seeds counter_rng(seed, fold=k)
  for it in 0..iters_per_fold:
    driver = teacher if (k == 0 and it == 0) else student   # BC first, then on-policy
    rollouts (rayon / lockstep batch): label every visited obs with teacher.label(obs)
    trainer.accumulate_targets(encode(obs), conns, target_bits(teacher_action))
    trainer.commit(policy.memory)                        # next iteration flies the new memory
```
This is DAgger with beta = 1 then 0. It is order-independent (integer OI tallies): shuffle rows, get the same memory.
One memory compounds through all 5 folds, exactly like `_train_genome_accumulate`. Termination (fall) ends an episode
early. That is fine: the student's own failure states are exactly the states DAgger must label.

Teacher pairing for 10 student models: student seed s imitates teacher `((s - 1) mod 5) + 1`, so teacher variance
lands in the reported spread, as Kresse's 10 SAC seeds do. **[LUIZ]** Alternatively one fixed teacher (seed 1) for all
10, which is cleaner but understates the spread.

## 3. Encodings

### 3.1 Action (3-17 dims; ours today: 4)
- Cluster d = action dim d, `L_d` level neurons (grid default L = 64, the drone's value). Decode = per-cluster mean
  weight in [0, 1] (`Forward`), action `a_d = low_d + dec_d * (high_d - low_d)`. Humanoid-v4 is [-0.4, 0.4], the
  rest [-1, 1].
- Label: `d* = (a_teacher - low)/(high - low)`, level target `target_bit(d*, j, L)` (cumulative thermometer, promoted
  from the drone). Variable `L_d` per cluster (GA neurons) works unchanged: the mean decode accepts any L, and the
  target-levels map handles redundancy.
- Absolute action, no delta law: SAC outputs absolute torques, and the body is not an integrator that needs one.
- **Memory mode [LUIZ]:** CLAUDE.md says QUAD_WEIGHTED always, but the drone base flies BINARY + vote:0.1 +
  antagonist (Luiz-approved there). Proposal: **QUAD_WEIGHTED cumulative is primary** (OI vote = order-free, matches
  CLAUDE.md) and BINARY + `WriteRule::Vote` antagonist is an ablation, realised as 2 clusters (E, I) per dim through
  the same `Forward`. `SparseTrainer`'s BINARY `Set` accumulator ("any TRUE visit sets") is wrong for regression
  targets, so the ablation needs `Votes` selectable for BINARY. That is a one-line accumulator choice, not a new rule.
- Size: Humanoid 17 x 64 = 1088 neurons in one layer, against Kresse's 1024 LUTs per layer x 2 layers.

### 3.2 Observation (11-376 dims)
| Body | obs | act | notes |
|---|---|---|---|
| Hopper-v4 | 11 | 3 | |
| Walker2d-v4 | 17 | 6 | |
| HalfCheetah-v4 | 17 | 6 | no termination; Kresse's capacity-limited case |
| Ant-v4 | 27 | 8 | v4 default `use_contact_forces=False`; confirm from the checkpoint's `fc1` shape in step 0 |
| Humanoid-v4 | 376 | 17 | cinert/cvel/qfrc/cfrc blocks; many near-constant dims (Kresse: 275/376 used) |

- Per-dimension empirical-quantile thermometer (DISTRIBUTIVE), B bits per dim (grid {8, 16, 32}; Kresse uses 63
  shared stretched-Gaussian cuts after running-norm). Fit once on the fold-0 teacher rollouts (regime `teacher`), then
  **frozen**. `informative_thresholds` drops constant/duplicate cuts, so dead Humanoid dims cost zero bits.
- Input width: Humanoid 376 x 16 = 6016 bits before dedupe. 1088 neurons x 24 bits = 26k connections, about 4x
  coverage. Hopper 11 x 16 = 176 bits.
- **Connectivity is the generalisation mechanism here too.** A neuron sees about 24 cuts of a few dims; nearby states
  share addresses. Scaling: the GA search space grows with input bits x connections, but the operators are per
  connection, so cost per generation does not grow, only the convergence horizon. Levers that exist already, in
  order: (1) dedupe cuts; (2) `connection_prior` weights fresh draws (e.g. by per-bit flip rate on teacher data, so a
  bit that never flips is never drawn); (3) `receptive_fields` families per joint (obs dims of a limb -> that limb's
  action clusters), an ablation; (4) `feature_specialisation` quanta (a neuron touching a dim holds >= q of its cuts,
  so it resolves it).

## 4. Fitness and stages

- **Search fitness = mean env return** of the DAgger-trained genome on a **VAL** pool (fixed CRN seeds, disjoint from
  the train folds and from TEST), the drone precedent (task metric, not imitation loss). Imitation MSE (student vs
  teacher action on the student's own VAL states) is computed in the same pass and **logged** as a column at weight 0.
  Return is what is reported, and MSE is teacher-relative. An MSE-weighted `zrank_combine` is an ablation if return
  proves too noisy (Hopper falls). Combine runs in `ram_core::fitness`.
- No drone terms. A smoothness/jerk term is not needed: the MuJoCo reward already carries `ctrl_cost`.
- **Stages** (mirrors the drone base, which skips connections/bits/memory): grid over (L, bits/neuron, B) ->
  GA neurons (per-cluster `L_d` + connectivity, Rust `neighbor_search`) -> optional GA connections. v1 trains each
  genome **from empty** (a pure function of genome + seeds). Lamarckian warm start (carry the accumulator via
  `export_accum` for unmutated neurons) is a v2 option.
- **Selection / report:** VAL picks the published genome. TEST = 10 models x 1000 rollouts on held-out reset seeds,
  touched once, median [q25, q75] + mean ± sd, from `scorer.rs`.

## 5. Interfaces, config, full-stack path

Rust (`ram_locomotion`), signatures:
```rust
pub trait LocoEnv { fn reset(&mut self, seed: u64) -> &[f64]; fn step(&mut self, a: &[f64]) -> StepOut;
                    fn obs_dim(&self) -> usize; fn act_bounds(&self) -> (&[f64], &[f64]); }   // envs/mod.rs + EnvId factory
pub struct RamPolicy { thresholds: Vec<f32>, bpf: usize, layout: ClusterLayout, connections: Vec<i64>,
                       memory: SparseLayerMemory, mode: CellMode, act_low: Vec<f32>, act_high: Vec<f32> }
impl RamPolicy { pub fn act(&self, obs: &[f32], out: &mut [f32]);
                 pub fn act_batch(&self, obs: &[f32], rows: usize, fwd: &dyn Forward, out: &mut [f32]); }
pub enum TeacherSource { Sac(SacTeacher), None }        // label() -> Result<(), String>, Err on None
pub fn dagger_train(p: &mut RamPolicy, env: EnvId, t: &TeacherSource, cfg: &DaggerCfg, run_seed: u64) -> DaggerStats;
pub fn score_policy(p: &RamPolicy, env: EnvId, seeds: &[u64], b: &Backend) -> Vec<f64>;     // returns per rollout
// pyapi: evaluate_genomes_dagger(flat_genomes, LocoRunCfg) -> Vec<LocoMetrics>; score_test(...); record_obs(...)
```
Python config (frozen dataclasses, one per file, no kwargs):
```python
LocomotionConfig(env: MujocoEnvId, teacher: TeacherConfig, encoding: EncodingConfig, shape: PolicyShape,
                 dagger: DaggerConfig, eval: EvalConfig, ga: GAConfig, backend: HybridConfig)
TeacherConfig(source: TeacherSource, checkpoint: Path, teacher_seed: int)
EncodingConfig(bits_per_feature: int, method: ThermometerType, fit_regime: FitRegime)   # TEACHER | SELF
PolicyShape(levels_per_action: int, bits_per_neuron: int, memory_mode: MemoryMode, output_decode: OutputDecode)
DaggerConfig(num_folds: int = 5, iters_per_fold: int, episodes_per_iter: int, max_steps: int = 1000)
EvalConfig(val_episodes: int, test_models: int = 10, test_rollouts: int = 1000)
```
Param path: CLI flag (`python -m wnn.locomotion`) -> `LocomotionConfig` -> `LocoRunCfg` pyclass (typed fields,
mirrors the dataclass 1:1, validated in Rust) -> `DaggerCfg` / `RamPolicy` / `EnvId`. Results: multi-document
`.yaml` per run (per-gen fitness, VAL, TEST returns + summary) under the logs volume (`logs/locomotion/`), plus a run
registry line.
**Svelte / KNOWN_PARAMS: not touched in v1** (these are CLI runs, not dashboard flows; the worker and IDS queue are
untouched). If Luiz wants them as flows later, each `LocomotionConfig` field becomes a `KNOWN_PARAMS` entry plus a
flow type. That is a separate story.

Deploy / ABI: ram_core changes are **additive** (new fns/modules), so the worker wheel needs no rebuild or swap. The
`ram_controller` promotions (target_bit, encode_row, dense MLP) are a behaviour-identical refactor: bump its ABI, fly
it behind `--gate`, deploy only with no controller chain armed. `ram_locomotion` starts at ABI 1, installs anytime
(`maturin develop --release -m locomotion/Cargo.toml`).

## 6. Teacher-free arm (CTRL-170) on the same path
Same crate, same `RamPolicy`, same envs, same scorer. `TeacherSource::None` (any label call is an `Err`, plus a
teacher-call counter asserted 0 in an integration test, as CTRL-147 designed it). Learning comes from `ram_core::learn`:
`impl CellStore for RamPolicy` (one layer, by (unit, addr)), `impl RewardEnv` (one explored episode from a seed and an
`ExploreRead`, reward = the env's own reward) for arm R / R2 (`reward_write_iteration`, `evidence_write_iteration`),
and `impl FitnessEnv` (score = greedy return on a CRN pool, capture = the elites' own visits) for arm G (`MemoryGa`).
Thresholds use fit regime `SELF` (the empty policy, plus random actions, flies the train draws; frozen). The GA stack,
fitness, VAL/TEST protocol and output YAML are shared verbatim, so CTRL-169 and CTRL-170 differ only in the
`TeacherSource` and the learning plug.

## 7. Build plan (agent-days; machine time separate)

| # | Step | Days | Tests / gate |
|---|---|---|---|
| 0 | Spike: gymnasium 1.x + mujoco 3.x in the venv; import 5x5 teachers (weights_only, npz + yaml); confirm obs/act dims; re-score teachers in gymnasium (oracle numbers); MuJoCo FFI link check from a cargo test | 0.5 | teacher return within model-card noise |
| 1 | ram_core: `accumulate_targets`, `thermometer.rs` (target_bit, encode_row), `dense_mlp.rs` | 1.0 | `accumulate(labels)` == `accumulate_targets(one-hot)` bit-identical; order-independence (shuffled rows); thread-invariance |
| 2 | Controller switches to the promoted fns (ABI bump) | 0.5 | ctrl84/ctrl97 MLP pins, controller flag-off pins, `cargo test -p ram_controller --lib --no-default-features`, lineage `--gate` re-score bit-identical |
| 3 | `ram_locomotion` crate: FFI wrappers, 5 env ports, EnvId registry | 2.0 | **env parity** vs gymnasium v4: obs/reward/terminated over 10k random-action steps per body, same seeds, exact or <= 1e-9 (float64, same libmujoco) |
| 4 | `RamPolicy`, `SacTeacher`, `dagger_train`, `score_policy` (CPU rayon) | 1.5 | teacher parity (Rust vs torch deterministic action <= 1e-5); DAgger determinism (same seed -> same cells, 1 vs 16 threads); per-genome peak memory measured on Humanoid |
| 5 | Lockstep hybrid batch with `MetalForward`, backend threshold | 1.0 | CPU/GPU parity of returns (bit-identical decodes, extends the existing `Forward` parity test with D x L shapes); measured steps/s per body |
| 6 | Python `wnn/locomotion`: configs, threshold fit, `LocomotionEvaluator` on the `ArchitectureGAStrategy` cached-evaluator contract (`evaluate_offspring_batch`, `search_offspring`, `begin_generation_folds`, `total_input_bits`), grid + GA, runner, YAML | 1.5 | evaluator contract test with a fake env; YAML round-trip; tabs |
| 7 | Smoke (plumbing only) Hopper + Ant, tiny budget; then the prereg for the 5 x 10 production runs | 0.5 | END rc=0, TEST summary emitted |

**Total ~8.5 agent-days** (range 7-10; step 3 FFI/parity is the variance). Production compute after that:
5 bodies x 10 models. Rough budget per run: pop 50 x 30 gens x ~100k env steps per genome = 150M steps. That is
minutes-scale on Hopper and roughly an hour on Humanoid at the step-5 throughput. **Measure before promising.** The
runs share the box with IDS, which keeps priority (max 2 heavy runners).

If Luiz prefers the cheaper crate choice (module in `ram_controller`), step 3 is 0.25 day shorter.

## 8. Risks (top first)
1. **Memory per genome.** Locomotion states are diverse, so with 24-bit addresses almost every sample is a new
   (neuron, address). Humanoid: 1088 neurons x ~100k samples could reach ~10^8 accumulator entries, i.e. several GB
   per genome in DashMap. Mitigations: fewer bits/neuron (also more generalisation), samples per genome during search
   capped below the final train, waves sized by `calculate_adaptive_pool_size`, a sort-reduce accumulator (16 B/entry)
   if DashMap overhead dominates. Measured in step 4 before any GA run.
2. **Capacity/generalisation on Humanoid and HalfCheetah.** One GA-searched layer vs a gradient-learned 2-layer
   interconnect. HalfCheetah was capacity-limited even for DWC (7.5k vs 11.5k). A shortfall there is a result, not a
   bug, but the prereg must say so in advance.
3. **MuJoCo FFI/link fragility** (layouts per version, rpath to the pip dylib, `cargo test` linking, the past ld-27106
   history). The separate crate contains the blast radius; the spike de-risks it on day 0.
4. **Teacher drift across MuJoCo versions** (trained <= 2.3.3, flown on 3.x). Re-score and report our numbers;
   imitation targets our-version teachers either way.
5. **Fairness framing.** We use a teacher that itself cost 1M RL steps, plus 10^8 GA env steps; Kresse learns from
   reward. Report env steps honestly, position this as "weightless learning rule, same expert budget". CTRL-170 is the
   reward-only row.
6. **Deploy footprint.** Written cells can reach MBs; DWC is ~3k FPGA LUTs. Report written cells / bytes per policy
   next to their LUT counts. Do not claim parity on size without measuring it.
7. **Return noise as fitness** (Hopper falls). CRN pools + 5 folds + VAL size from experiment-design. MSE combine is
   the fallback ablation.

## 9. Rejected alternatives (one line each)
- Generalise `WnnController` / `dagger_train.rs` / `phased_ga.py`: drone-coupled throughout, would move every pinned
  drone path.
- gymnasium stepping from Python in production: per-step GIL crossings and an unbatched teacher, the exact pattern the
  Rust DAgger port removed.
- MJX / MuJoCo Warp: no usable Metal backend.
- SB3 zoo / Minari teachers: v3 envs / static v5 data, no interactive v4 expert.
- A recurrent state layer: v4 observations are Markov and the teacher is feed-forward. Add one only if an obs-noise
  robustness study asks for it.
- Python threshold encode per step / Python teacher: hot loop, so Rust (`encode_row`, `DenseMlp`).
- Storing the DAgger dataset: the persistent order-free accumulator is the aggregation.

## 10. Decisions needed from Luiz
1. `RamPolicy` as a composition over `SparseLayerMemory` (no new neuron/cell/rule): approve?
2. New `ram_locomotion` crate vs a module in `ram_controller`.
3. Memory mode: QUAD_WEIGHTED cumulative primary, BINARY + vote antagonist as ablation?
4. Teacher pairing: 5 published teachers cycled over 10 students, one teacher, or train 5 more (machine days).
5. Teacher weights as `.npz` + YAML sidecar (YAML-only rule).
6. Promotions into ram_core of `output_target_bit`, the thermometer encode and the MLP forward: these require a
   controller ABI bump behind `--gate`.
