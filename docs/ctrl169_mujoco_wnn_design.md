# CTRL-169: RAM WNN learner on the Kresse & Lampert MuJoCo bodies (design)

Status: DESIGN ONLY (rev. 20/12/2026). No code, no wheel builds. Items marked **[LUIZ]** need a ruling before
implementation (CLAUDE.md architecture integrity).

Goal: run our natively weightless learner (RAM writes from DAgger imitation, plus GA connectivity search) on
Ant-v4, HalfCheetah-v4, Hopper-v4, Humanoid-v4 and Walker2d-v4, with the protocol of Kresse & Lampert 2026 (ICML,
`docs/papers/kresse2026_differentiable_weightless_controllers.md`): 1M-step SAC experts, 10 trained models x 1000
deterministic rollouts from random starts, median [q25, q75], plus mean ± sd.

## Revision 20/12 (Luiz feedback)

Luiz: "design in a way to be reusable and that fits on our architecture class, not creating a parallel class design
disassociated with our current design, reusing what we have as well, please avoid copy and paste". Rulings the same
day: placement inside `ram_controller` (his lean), teacher weights `.npz` + YAML sidecar approved, 5 CleanRL seeds
cycled over 10 students approved, the ram_core promotions (old point 6) agreed.

What changed against 35be4e702:
1. **No parallel classes.** `RamPolicy`, `LocoEnv` and the separate DAgger/GA stacks are gone. The locomotion student
   is the drone's own single-layer output path, extracted into ram_core as `ThermometerEncoder` + `BankLayer`, which
   `WnnController` then holds itself (section 3.1). The GA is the drone's `RecurrentArchGenome` stack at `sn = 0`,
   lifted onto a shared base that both domains subclass (3.4).
2. **Placement: a feature-gated module inside `ram_controller`**, not a 4th wheel (section 2). MuJoCo is loaded at
   runtime (dlopen), so no build links it, and the feature build deploys to its own unpacked site dir, so a
   locomotion iteration never touches the installed drone wheel.
3. **The DAgger rule becomes a WNN-15 learn plug** (`ram_core::learn::ImitationEnv` + `imitation_write_iteration`),
   the third plug next to `RewardEnv` and `FitnessEnv`. Its tally is the ONE rule-aware accumulator (`SparseTrainer`).
   The drone's `VoteTally` storage folds into it (3.2).
4. **Every new piece is classified** (a) instance of an existing abstraction, (b) generalised drone class that both
   use, or (c) genuinely new, with the reason (section 1). Pre-existing duplications found during the survey are
   listed in section 10, to be raised.
5. **Corrections to the old doc.** The antagonist decode is the existing E/I split *inside one bank*, not two
   clusters. Levels per bank are uniform (the `RecurrentArchGenome` quantum and `Forward`'s uniform layout), not
   per-action-dimension. The workspace already has 3 cdylibs (`ram_accelerator`, `ram_controller`, the public
   `weightless`), and the run registry is already YAML (WNN-12). The `runs.jsonl` wording in CLAUDE.md is stale.
6. Teacher import reuses the drone's `MlpPayload` (already `.npz` since CTRL-84). Teacher pairing and the npz
   exception are now decided.
7. Honest cost: **~12 agent-days** (was 8.5). The extra ~3.5 days pay for moving the drone onto the shared base. That
   work lands in ONE gated drone landing (G1, section 8).

## 0. The existing class architecture (read from the code)

### 0.1 Rust, `ram_core` (shared substrate rlib, linked into every wheel)
| Layer | Types / modules | Role |
|---|---|---|
| Cells | `CellMode`, `WriteRule {Set, Lattice, Nudge, Vote(share), LastWrite}`, `CounterBin {Oi, Vote{tie}}`, `cell_write` (nudge/plant/fire_bit), `neuron_memory::cell_to_weight` | what a cell is, how one visit writes it, how a counter bins at commit |
| Layer storage | `SparseLayerMemory` (DashMap per neuron, `export_for_gpu`) | the Rust `RAMLayer` |
| Read | `ClusterLayout` (uniform clusters x neurons x bits), `Forward` trait (`CpuForward`, `MetalForward`, `default_backend()`), `ReadParams` | per-cluster mean weight, CPU/GPU parity-tested |
| Write | `SparseTrainer` (order-free: Set / Votes(i64) / Oi(u32) per neuron, `export_accum`/`import_accum`) | IDS/public batch training; chooses accumulator by MODE only |
| GA operators | `neighbor_search`, `neuron_budget`, `connection_prior`, `receptive_fields`, `feature_specialisation`, `counter_rng` | IDS offspring, priors, families, order-free draws |
| Fitness | `fitness` | rank/z combines |
| Learning plugs (WNN-15) | `learn::{CellStore, RewardEnv, FitnessEnv}` + `reward_write_iteration`, `evidence_write_iteration`, `MemoryGa`, `VisitBatch`, `EpisodeOutcome`, `ExploreRead` | substrate-neutral rules; the drone implements all three traits (`output_cell_store.rs`, `student_reward_env.rs`, `memory_ga_env.rs`) |
| Plumbing | `cancel` (pyfunctions registered by each wheel), `mtl`, `metal_sparse`, `shaders/common.metal` | per-cdylib cancel flag, Metal, shared shader helpers |

### 0.2 Rust, `ram_controller` (the drone wheel, ABI 102)
`WnnController` (controller.rs, 12.4k lines) holds as plain fields: the thermometer (`thresholds`, `bits_per_feature`,
`num_features`); a state layer (`state_memory`/`state_connections`); the output layer (`output_memory`,
`output_connections`, `output_widths`, `output_bits_per_neuron`, `num_motors x levels_per_motor`, `memory_mode`,
`output_decode`, `target_levels`); and the quadrotor wrapping (K-window ring, delta law, CTBR, mixer, DOB, MLP head).
`step_decide` = encode (`v >= t` loop) -> ring -> state layer -> output lookup -> `decode_outputs`.
Domain-blind code that lives here today: `cell_mode.rs` decode topology (`DECODE_CUMULATIVE/ANTAGONIST`,
`output_target_bit`, `antagonist_target`, `map_target_level`, `decode_motor_cells`, `neutral_decode_for`), plus its
**per-shader Metal copy** in `controller_rollout.metal` (`ctrl_output_target_bit`, `ctrl_map_target_level`);
`mlp_head.rs` (dense f32 MLP, CPU/GPU bit parity); `arch_ops.rs` (genome operators on counter_rng); `vote_tally.rs`
(per-round i64 vote tally, a second tally storage next to `SparseTrainer`'s); `teacher_guard.rs` (CTRL-147).
Quadrotor-only: `AttitudeSim`, airframes, `optimal::Teacher {Pid, Lqr, Mpc, Lqi, MpcOf}` + `TeacherBank`,
`dagger_train.rs` (round loop: teacher-labelled rollouts, gate, BPTT/split/vote walk, eval, best checkpoint, fold
chain in `dagger_train_batch_inplace`), `metal_controller.rs` (GPU physics rollouts). **There is no step-level plant
trait:** `AttitudeSim` is concrete. The only cross-domain env abstractions are the episode-level learn plugs.

### 0.3 Python shared layer (`wnn/ram/...`), used by IDS and the drone
`OptimizationTemplate` -> `GenericGAStrategy` / `GenericTSStrategy` (loop, elitism, early stop, checkpoint/resume,
counter RNG, cooperative cancel). `GenericGridSearch`. `PhasedOrchestrator` + `CarryState` + `PhaseSpec` +
`GenomeCodec` + phased checkpoints + `packing`. `FitnessCalculator*` (+ `FitnessCalculatorController`, which needs
only a `reward` field). `Metrics` -> `IDSMetrics`, `ControllerMetrics`. `representations/thermometer.py`
(`ThermometerEncoder`, DISTRIBUTIVE). Facades `wnn.accel` (worker) and `wnn.control._accel` (controller).

### 0.4 Python drone layer (`wnn/control`, the pinned training-lineage tree)
`ControllerSpec`; `RecurrentArchGenome` / `RecurrentArchShape` / `RecurrentArchConfig` (its docstring already says
"a drone adapter fills these from a ControllerSpec; another domain would fill them differently");
`ControllerArchGAStrategy(RefineFitnessMixin, ControllerCancelMixin, GenericGAStrategy)` + TS + Memory/Mixed
variants (the spec is used only for seed dims, `arch_shape_from_spec` and `default_controller_arch_config`);
`ControllerGridSearch(GenericGridSearch)`; `ControllerOrchestrator(PhasedOrchestrator)` (stage table
neurons/bits/connections/memory); `ControllerEvaluator` (4k lines: fold-accumulate train in ONE Rust call, CRN
score, FFD memory batching, cancel guard with retries; `fold_pool_seed`); `phased_ga.py` (6k lines, an argparse
script: thresholds, stage helpers, holdout, stage select); `MlpPayload` (npz).

### 0.5 Bench tooling (`wnn/control_bench`, outside the lineage tree, WNN-7)
`ExperimentSpec` (TOML arms = flag deltas vs a flown parent), `ExperimentDriver` (stop files, host guard, ABI/.so
sha, lineage gate, registry append, fly `wnn.control.phased_ga`, END line, per-run scoring), `RunRegistry` (YAML
records, flock), `scoring/*` (drone scorers), `tables/*` (renderers).

## 1. Reuse decisions, piece by piece

(a) = an instance/implementation of an existing trait or base class. (b) = an existing drone class generalised into a
shared base that both use (drone flag-off identical, proven by the gate). (c) = genuinely new, with the reason.

| New need | Decision | Lands as |
|---|---|---|
| Student policy (old `RamPolicy`) | **(b)** | `ram_core::thermometer::ThermometerEncoder` + `ram_core::bank_layer::BankLayer`, extracted from `WnnController`'s fields; `WnnController` holds them (3.1). Locomotion: encoder + BankLayer + an action affine, no policy class |
| Bank decode / target bits | **(b)** (agreed promotion) | `ram_core::bank_decode`, moved verbatim from `controller/cell_mode.rs`. Metal twins move to `core/shaders/common.metal`, which removes the per-shader copy |
| Thermometer encode | **(b)** (agreed) | `ThermometerEncoder::encode_row`, the `step_decide` loop (`v >= t`) |
| Dense MLP forward | **(b)** (agreed) | `ram_core::dense_mlp::DenseMlp`; `mlp_head` keeps its blob/obs spec and calls it |
| DAgger rule (labels -> tally -> commit) | **(a)+(c)** | new learn plug `ImitationEnv` + `imitation_write_iteration`, same shape as `RewardEnv`/`reward_write_iteration` (3.2). (c) because no imitation plug exists. It IS the WNN-15 pattern, not a new paradigm |
| Tally / accumulator | **(b)** | `SparseTrainer` becomes rule-aware (`CounterBin::for_training(rule, mode)`) and gains a visit API. The drone's `VoteTally` storage becomes two `SparseTrainer`s (out/state). One tally implementation |
| Commit target | **(a)** | `impl CellStore for SparseLayerMemory` (additive) |
| Teacher abstraction | **(a)** | owned by the env, as the reward is owned by `RewardEnv`. No cross-domain Teacher trait (the drone's `optimal::Teacher` is quadrotor-typed). SAC actor = `DenseMlp` + tanh squash, ~40 lines in the locomotion module, (c): no squashed-Gaussian actor exists |
| Teacher-free guard | **(a)** | `controller::teacher_guard` reused in-crate (`TeacherSource::None` calls `on_build(TEACHER_NONE)` -> loud panic; test build counter) |
| Fold accumulation | **(a)** | controller semantics, unchanged: one memory, 5 folds, warm-start in place, pool seeds from `fold_pool_seed` (moved to the shared layer, 3.5). The Rust chain is the 5-iteration loop over `imitation_write_iteration` on one store |
| MuJoCo env | **(a)+(c)** | implements the episode-level plugs `ImitationEnv`, `RewardEnv`, `FitnessEnv` (a). The physics is new (c), one `MujocoEnv` + `BodyId` enum (self-contained factory). No step-level plant trait: the drone has none to share, and inventing one for a single consumer is the parallel design Luiz rejected |
| Batched hybrid rollouts | **(a)+(c)** | GPU side = `Forward` (`MetalForward`/`CpuForward`, `default_backend()`), plus one additive `ReadParams.reduce = Sum` so bank decode is bit-identical CPU/GPU (3.3). The lockstep MuJoCo stepper is new (c): the drone's GPU rollouts run quadrotor physics in Metal, MuJoCo is CPU-only |
| Scorer (VAL / TEST) | **(a)** | the same lockstep engine; `FitnessEnv::score` and the TEST scorer are two callers of it |
| Genome + GA (connectivity, neurons) | **(b)** | `RecurrentArchGenome` at `sn = 0` (the drone's single-layer recipe, `--max-state-neurons 0`); `ControllerArchGAStrategy` splits into a shared `BankArchGAStrategy` (typed on a `RamArchSpec` protocol) + the drone subclass that keeps the drone mixins (3.4) |
| GA memory stage (v2) | **(b)** | `ControllerMemoryGAStrategy` (arch_strategy.py) rides the same base; v2 only |
| Grid search | **(a)** | `LocomotionGridSearch(GenericGridSearch)` |
| Stage machine | **(a)+(b)** | `LocomotionOrchestrator(PhasedOrchestrator)`; the stage table `_STAGES` + `phase_specs` promoted to `wnn/ram/strategies/phased/stages.py` |
| Metrics / fitness | **(b)+(a)** | `ClosedLoopMetrics(Metrics)` holds `reward`; `ControllerMetrics` and `LocomotionMetrics` subclass it; `FitnessCalculatorController` reused as is |
| Evaluator | **(a)+(b)** | `LocomotionEvaluator` on the existing `batch_evaluate_fn` contract (a). The domain-blind pieces of `ControllerEvaluator` are promoted: `CancelGuard`, the FFD memory packer, `fold_pool_seed` (b) |
| Thresholds | **(a)** | `representations/thermometer.py` DISTRIBUTIVE fit, once, frozen; dead dims dropped from the feature list so live dims keep uniform B (the drone encoder's shape) |
| Teacher weights on disk | **(a)** | `MlpPayload` (npz + YAML meta), promoted to the shared layer. **Approved exception** (Luiz 20/12): npz + YAML sidecar |
| Experiment driver | **(b)** | `ExperimentDriver` takes a `BenchDomain` adapter (train module, wheel site, scoring plan, END row). Drone domain = today's behaviour |
| Registry, tables | **(a)** | `RunRegistry` with the locomotion path; `control_bench/tables` renderers |
| Python package | **(c)** | `src/wnn/locomotion/` holds only domain glue (configs, `LocomotionSpec`, evaluator, grid/orchestrator subclasses, runner, bench domain, scorer table) |

## 2. Placement: a module inside `ram_controller` (Luiz's lean, adopted)

`controller/locomotion/` (`envs/`, `mujoco_ffi.rs`, `student.rs`, `sac_actor.rs`, `imitation_env.rs`,
`rollout_engine.rs`, `pyapi.rs`), compiled only under cargo feature **`locomotion`** (default OFF). Python reaches it
through the existing facade `wnn.control._accel`. The locomotion pyclasses carry their own `LOCOMOTION_ABI` constant,
asserted by `wnn/locomotion/_wheel.py`, so a locomotion-only change does not move the drone `ABI_VERSION`.

Inside the crate, the in-crate pieces (`arch_ops`, `teacher_guard`, `mlp_head`, `VoteTally`/write rules, the cell
writers) are shared by construction. Nothing extra needs promoting beyond the agreed three and the learn plug.

Two blockers checked, each with evidence and a mitigation:
1. **Native link endangering the drone wheel** (evidence: the ld-27106 / Rust 1.93 dyld incident, WNN-9). Mitigation:
   MuJoCo is **dlopened at runtime** (`libloading`) from the pip `mujoco` wheel's dylib. Struct layouts come from
   bindgen against vendored headers of the pinned version, and `mj_version()` is checked at load (mismatch = clean
   `Err`). No build, drone or locomotion, links libmujoco, and with the feature off the module is not even compiled.
2. **Deploy coupling** (evidence: "never deploy while a chain is armed", and the driver aborts when "the
   ram_controller .so changed under the queue"). Mitigation: the feature-on wheel is built with
   `maturin build --release -m controller/Cargo.toml --features locomotion` and **unpacked into its own site dir**
   (`<WD>/src/ctrl/locomotion_site/<sha>/`). Locomotion processes put it first on `PYTHONPATH`. The lineage gate's
   `ref_site`/`new_site` unpacked-wheel dirs are the precedent. The installed drone wheel is never touched by a
   locomotion iteration.

Residual coupling: a change to *shared* code (G0/G1 in section 8) is a drone change and flies behind `--gate`. That
cost is real and deliberate.

## 3. The shared pieces

### 3.1 `ThermometerEncoder` + `BankLayer` (ram_core), held by `WnnController`
```rust
pub struct ThermometerEncoder { thresholds: Vec<f32>, bits_per_feature: usize, num_features: usize }
impl ThermometerEncoder { pub fn encode_row(&self, values: &[f32], out: &mut [bool]); }   // v >= t, the step_decide loop

pub struct BankLayout { pub banks: usize, pub levels: usize }                             // neuron n = (n / levels, n % levels)
pub struct BankLayer { layout: BankLayout, bits_per_neuron: usize, connections: Vec<i64>, widths: Vec<u16>,
                       memory: SparseLayerMemory, mode: CellMode, decode: BankDecode, target_levels: usize }
impl BankLayer {
  pub fn read_cells(&self, input: &[bool], out_cells: &mut [u8]);            // address + read per neuron
  pub fn decode(&self, cells: &[u8], out_raw: &mut [f32]);                   // per bank, via bank_decode::from_sums
  pub fn target_bits(&self, raw_target: &[f32], out: &mut [bool]);           // map_target_level + output_target_bit
  pub fn visit_addresses(&self, input: &[bool], out_addrs: &mut [u64]);      // what a VisitBatch row records
  pub fn forward_request(&self, ...) -> ForwardRequest;                      // GPU export for batched reads
}
```
`bank_decode`: `BankDecode {Cumulative, Antagonist}`, `from_sums(sum_e, sum_i, levels)`, `target_bit`,
`map_target_level`, `neutral`, `default_for(mode)`, `validate(mode)`. These are verbatim moves of the `cell_mode.rs`
functions. The drone computes the sums from its cells in today's order, so it stays bit-identical. WNN-11 variable
widths stay supported through `widths`.

Drone adoption (G1): `WnnController.output: BankLayer` and `WnnController.encoder: ThermometerEncoder` replace 9
fields (about 75 call sites in 3-4 files, plus `levels_per_motor` reads). The state layer and every quadrotor stage
stay put. `controller_rollout.metal` calls `wnn_bank_target_bit` / `wnn_map_target_level` from `common.metal`
instead of its own copies. Watch the CTRL-38 note on codegen sensitivity: the CPU/GPU parity sweeps and the lineage
gate decide.

Locomotion student = `encoder` + `BankLayer` (D banks = action dims, L uniform levels) + affine
`a_d = low_d + raw_d * (high_d - low_d)`. That is the drone `sn = 0` output path with an absolute action instead of
the delta law.

### 3.2 Imitation plug + the one accumulator (ram_core::learn)
```rust
pub enum Driver { Teacher, Student }
pub trait ImitationEnv: Sync {
  fn units(&self) -> usize;
  /// One episode from `episode_seed` with the FROZEN memory, flown by `driver`; per decision row every unit's
  /// address and the TEACHER's target bit (VisitBatch: `fired` documented as "the bit the write moves toward").
  fn rollout_labelled(&self, episode_seed: u64, driver: Driver) -> Result<(EpisodeOutcome, VisitBatch), String>;
}
pub struct ImitationParams { episodes: u32, threads: usize, driver: Driver, rule: WriteRule, scope: TallyScope }
pub enum TallyScope { Round, Run }   // Round = the drone's VoteTally scope; Run = DAgger dataset aggregation
pub fn imitation_write_iteration(env: &impl ImitationEnv, acc: &SparseTrainer, store: &mut impl CellStore,
                                 p: &ImitationParams) -> Result<ImitationStats, String>;
```
`SparseTrainer` generalisation: `new(mode, rule, layout)` picks its accumulator through `CounterBin::for_training`,
the gate every IDS trainer already uses. `Vote(share)` uses i64 tallies (the drone's choice) with
`vote_net_to_cell`. QUAD `Nudge` uses OI counters. Order-dependent rules (`LastWrite`, clamped nudge) are refused
loudly because the iteration is order-free by contract. Additions: `record(unit, addr, toward_true, w)` (the visit
API both the drone walk and the imitation iteration call), `accumulate_targets` (per-neuron target rows),
`commit(&mut impl CellStore)`. The old `accumulate(labels)` becomes the one-hot case over the same `touch`
(bit-identity pinned). The drone's `VoteTally` keeps its walk bookkeeping and delegates storage and commit (G1,
pinned by the CTRL-46 vote tests).

Can the drone's DAgger loop itself run on `imitation_write_iteration`? Partly. Its round loop carries quadrotor-only
machinery (gate, tilt curriculum, teacher bank/blend, BPTT/split walks over the state layer, best checkpoint), and
porting that moves every pinned drone path for no locomotion gain. What is shared now: the label function
(`bank_decode::target_bit`), the tally and the commit. The drone `sn = 0` vote path could adopt the whole iteration
later (decision 3, priced).

### 3.3 Batched read: `Forward` + `ReadParams.reduce`
`ReadParams` gains `reduce: Reduce {Mean, Sum}`. `Mean` is the default, so the IDS path is unchanged. Construction
sites get updated mechanically, and the worker wheel is rebuilt only at its next natural swap. Locomotion maps
segments (cumulative: one per bank; antagonist: E and I halves, the drone's `output_quantum` layout) to `Forward`
clusters, reads per-segment sums and decodes with the same `bank_decode::from_sums`. The CPU sum order equals the
drone's cell loop. Metal parity is a new `cargo test` sweep (D x L shapes). A mismatch is fixed at once (IDS-93
rule), never accepted.

### 3.4 GA: shared `BankArchGAStrategy` over `RecurrentArchGenome`
- `RamArchSpec` (typing `Protocol`, `wnn/ram/strategies/connectivity/ram_arch_spec.py`) holds the shape fields only,
  named by semantics: `num_banks`, `levels_per_bank`, `state_neurons`, `state_bits_per_neuron`,
  `output_bits_per_neuron`, `bits_per_feature`, `input_window_k`, `output_full_window`, `num_features()`,
  `resolved_output_decode()`, and the arch knobs (`feature_balance_ratio`, `conn_policy*`, `conn_mutation_scope`,
  receptive fields). `ControllerSpec` gains `num_banks` / `levels_per_bank` properties (additive aliases).
  `LocomotionSpec` implements the protocol.
- `RecurrentArchGenome/Shape/Config`, `arch_shape_from_spec` and `default_controller_arch_config` (as
  `default_arch_config`) move to `wnn/ram/strategies/connectivity/recurrent_arch_genome.py`, typed on the protocol.
  They keep calling `wnn.control._accel` (the facade of the wheel both domains live in).
- `BankArchGAStrategy(GenericGAStrategy)` holds today's `ControllerArchGAStrategy` body (seed dims, RNG hooks, the
  four operators, Lamarckian evaluate) plus the generic gen digest. `ControllerArchGAStrategy(RefineFitnessMixin,
  ControllerCancelMixin, BankArchGAStrategy)` keeps the drone checkpoint payload and CTRL-58. TS and Memory/Mixed
  variants are rebased the same way.
- Locomotion uses `BankArchGAStrategy` directly, with the base checkpoint/resume and cooperative cancel from
  `GenericGAStrategy`.

### 3.5 Python shared helpers promoted out of the drone layer
`wnn/ram/strategies/closed_loop/`: `cancel_guard.py` (the proper/spurious retry loop of `evaluate_batch` /
`score_genomes`, parameterised by the facade's `is_cancelled`/`reset_cancel_flag`), `batch_packing.py` (FFD groups
under a byte budget), `fold_seeds.py` (`fold_pool_seed`, the ONE derivation, per its own docstring warning).
`wnn/ram/metrics.py`: `ClosedLoopMetrics`. `wnn/ram/strategies/phased/stages.py`: the stage table +
`phase_specs(budgets: StageBudgets)`. `wnn/ram/dense_mlp/mlp_payload.py`: `MlpPayload`. `ControllerEvaluator`,
`ControllerOrchestrator` and the MLP rivals import from there (G1). Importers are updated; no re-export shims.

### 3.6 Bench: `BenchDomain`
`ExperimentDriver(spec, domain: BenchDomain)`. The protocol covers: `train_module`, `site_dir` (None = the installed
wheel), `abi_probe`, `scoring_steps(...)`, `summary_patterns`, `end_row(out)`, `lineage_tree`. `DroneDomain` is
today's code moved behind the protocol. `LocomotionDomain` lives in `wnn/locomotion/bench_domain.py`. This is tooling
outside the lineage tree: no ABI gate. Gate = golden `--dry-run` output, byte-identical, for every
`experiments/controller/*.toml`.

## 4. Teacher and DAgger

### 4.1 Teacher: public CleanRL SAC checkpoints (verified 20/12/2026 on the HF hub)
`sdpkjc/<Env>-v4-sac_continuous_action-seed{1..5}` exists for all five bodies. These are the Open RL Benchmark runs
(`sac_continuous_action.py`, 1M steps, CleanRL defaults), which is exactly Kresse's FP recipe. Model-card seed-1
returns: Hopper 2712.6 ± 884.4, HalfCheetah 11368.3 ± 151.8, Walker2d 5192.6 ± 72.9, Ant 5701.5 ± 75.2,
Humanoid 5264.7 ± 40.9 (Kresse FP medians 2.8k / 11.5k / 5.0k / 5.6k / 6.2k). Actor: obs -> 256 -> 256 ReLU ->
mean/logstd, no obs normalisation; deterministic action `tanh(mean) * scale + bias`.

Import (`wnn/locomotion/teacher_import.py`, once per checkpoint): download into its own empty directory, run with
`python -I`, `torch.load(weights_only=True)` (untrusted pickle), keep the actor only, write an **`MlpPayload`** `.npz`
(in_dim = obs, hidden = (256, 256), relu, out_dim = act, shift 0, scale 1) plus a YAML sidecar (repo, revision sha,
sha256, act scale/bias, our re-scored return). **Approved exception (Luiz 20/12).** Rust: `SacActor { mlp: DenseMlp,
scale, bias }`.

**Pairing (approved 20/12):** student seed s imitates teacher `((s - 1) mod 5) + 1`, so each of the 5 published seeds
teaches 2 of the 10 students and teacher variance lands in the reported spread.

Rejected teachers: SB3 zoo (v3 envs), Minari expert-v0 (static, -v5, no interactive expert; possible BC-only row),
training our own (days of machine time against IDS for an already-published recipe).

### 4.2 MuJoCo stepping
Rust, dlopened MuJoCo C (section 2), one `MjData` per thread, deterministic. gymnasium 1.x v4 is the test-time oracle
only. CleanRL trained on mujoco <= 2.3.3, so all teachers are re-scored on our pinned 3.x and we report our numbers.

### 4.3 DAgger, 5 accumulated folds (controller semantics)
```
acc = SparseTrainer(mode, rule, layout); store = student.layer.memory          # one memory per genome
for fold k in 0..5:                                     # env pool = fold_pool_seed(seed, k), IID reset noise
  for it in 0..iters_per_fold:
    p.driver = Teacher if (k == 0 and it == 0) else Student                    # beta = 1, then 0
    imitation_write_iteration(env_k, acc, store, p)     # Round scope: acc cleared per iteration; Run: kept
```
Order-free (integer tallies): shuffle episodes or change the thread count and you get the same cells. Terminated
episodes end early; the student's failure states are what DAgger must label.

### 4.4 Hybrid GPU+CPU (required)
The lockstep engine steps B envs. CPU rayon runs MuJoCo + `SacActor` + encode. The GPU reads all B rows through
`MetalForward` (Reduce::Sum). Two half-batches are double-buffered. The backend is chosen per shape with
`default_backend()` + a measured row x neuron threshold (Hopper 192 neurons may stay on CPU, Humanoid 1088 on GPU).
Writes stay CPU (accumulator), which is the existing architecture.

## 5. Encodings
- **Action:** bank d = action dim d, L uniform levels (grid default 64). Decode `bank_decode` per bank; label
  `d* = (a_teacher - low)/(high - low)` -> `target_bits`. Absolute action, no delta law.
- **Memory mode [LUIZ]:** QUAD_WEIGHTED + cumulative + `Nudge` (OI) primary, per CLAUDE.md; BINARY + antagonist +
  `Vote(0.1)` (the drone base) as the ablation. Both go through the same accumulator and decode, selected by
  config.
- **Observation:** per-dim DISTRIBUTIVE quantile cuts, B in {8, 16, 32}, fitted once on fold-0 teacher rollouts,
  frozen. Dims with no informative cut (constant on teacher data, e.g. many Humanoid cfrc/cinert entries) are dropped
  from the feature list. Live dims keep exactly B cuts (DISTRIBUTIVE's epsilon spread), so the encoder and every
  `RecurrentArchGenome` operator (`feature_of`, feature balance, receptive fields) see the drone's uniform shape.
- Connectivity remains the generalisation mechanism. The levers are the existing ones: `connection_prior`, receptive
  fields per limb (ablation), feature balance, fewer bits/neuron.

| Body | obs | act |
|---|---|---|
| Hopper-v4 | 11 | 3 |
| Walker2d-v4 | 17 | 6 |
| HalfCheetah-v4 | 17 | 6 (no termination) |
| Ant-v4 | 27 | 8 (confirm `use_contact_forces=False` from the checkpoint `fc1` shape) |
| Humanoid-v4 | 376 | 17 (range [-0.4, 0.4]) |

## 6. Fitness, stages, selection
- Search fitness = mean env return on a VAL pool (fixed CRN seeds, disjoint from train folds and TEST) via
  `LocomotionMetrics.reward` + `FitnessCalculatorController`. Imitation MSE is logged at weight 0; an MSE `zrank`
  combine (ram_core `fitness`) is the fallback ablation.
- Stages via `phase_specs`: grid (L, bits/neuron, B) -> GA NEURONS (`BankArchGAStrategy`, sn pinned 0) -> optional
  CONNECTIONS. MEMORY stage and Lamarckian warm start are v2. v1 trains each genome from empty.
- VAL picks the published genome. TEST = 10 models x 1000 rollouts on held-out reset seeds, touched once, median
  [q25, q75] + mean ± sd. The selection rule is a short new function: the drone's stage select is tail-rank/drone
  shaped, so nothing is copied.

## 7. Interfaces, config, full-stack path
Rust pyapi (feature `locomotion`, `LOCOMOTION_ABI = 1`):
```rust
#[pyclass] pub struct LocoRunCfg { env: String, teacher_npz: String, folds: u32, iters_per_fold: u32,
  episodes_per_iter: u32, max_steps: u32, memory_mode: u8, output_decode: u8, write_rule: u8, vote_share: u8,
  tally_scope: u8, val_seeds: Vec<u64>, threads: usize, backend: u8 }            // validated in Rust
fn train_and_score_batch(flat_genomes, thresholds: Vec<f32>, cfg: &LocoRunCfg, run_seed: u64) -> Vec<LocoMetricsRow>;
fn score_test(genome, cells, thresholds, cfg, seeds: Vec<u64>) -> Vec<f64>;      // per rollout
fn record_teacher_obs(env, teacher_npz, seeds, max_steps) -> Vec<f32>;           // threshold fit samples
```
Python (frozen dataclasses, one per file, no kwargs): `LocomotionConfig(env, teacher: TeacherConfig, encoding:
EncodingConfig, shape: LocomotionSpec, dagger: DaggerConfig, eval: EvalConfig, stages: StageBudgets, backend:
HybridConfig)`. Path: CLI `python -m wnn.locomotion` -> `LocomotionConfig` -> `LocoRunCfg` (1:1) -> Rust. Results are
multi-document YAML under `logs/locomotion/` plus a `RunRegistry` record. **Svelte / KNOWN_PARAMS: untouched** (CLI
runs; flows would be a separate story).

## 8. Gates, landing order, build plan (agent-days; machine time separate)

| # | Step | Days | Gate |
|---|---|---|---|
| 0 | Spike: gymnasium 1.x + mujoco 3.x in venv; import 5x5 teachers to MlpPayload; dims; re-score in gymnasium; dlopen + version check from a `cargo test` | 0.5 | teacher return within model-card noise |
| **G0** | ram_core, additive: `thermometer`, `bank_decode` (+ `common.metal` helpers), `bank_layer`, `dense_mlp`, rule-aware `SparseTrainer` + `record`/`accumulate_targets`/`commit(CellStore)`, `impl CellStore for SparseLayerMemory`, `ReadParams.reduce`, `learn::ImitationEnv` + `imitation_write_iteration` | 2.0 | ram_core tests: `accumulate(labels)` == one-hot targets bit-identical; order/thread invariance; imitation determinism with a fake env; Forward Sum parity. No wheel deployed |
| **G1** | ONE drone landing: `WnnController` on `BankLayer`/`ThermometerEncoder`; shader helpers from `common.metal`; `mlp_head` -> `DenseMlp`; `VoteTally` -> `SparseTrainer`; Python promotions (3.4, 3.5) with `ControllerArchGAStrategy` rebased | 3.0 | controller ABI 102 -> 103; `cargo test -p ram_controller --lib --no-default-features` (all parity sweeps, CTRL-46 vote, CTRL-84 MLP, WNN-15 pins); full pytest; **lineage `--gate` determinism mode** (new ABI + main reproduce the parent tree bit-identical) + one re-score bit-identical; lands only at a drone queue boundary, no chain armed; pre-deploy-wheel-review |
| G2 | `BenchDomain` refactor of the driver | 0.75 | golden `--dry-run` byte-identical for every `experiments/controller/*.toml`; no ABI involvement |
| 3 | `controller/locomotion` (feature): dlopen FFI, 5 env ports, `BodyId` registry | 2.0 | env parity vs gymnasium v4, 10k random-action steps/body, obs/reward/terminated <= 1e-9 |
| 4 | student, `SacActor`, `ImitationEnv`/`RewardEnv`/`FitnessEnv` impls, lockstep hybrid engine, scorer | 1.5 | teacher parity <= 1e-5 vs torch; DAgger cells identical 1 vs 16 threads; CPU/GPU return parity; peak memory per genome on Humanoid measured |
| 5 | `wnn/locomotion`: configs, `LocomotionSpec`, evaluator, grid/orchestrator subclasses, runner, YAML, bench domain, TEST table | 1.5 | evaluator contract test with a fake env; YAML round-trip; tabs |
| 6 | Smoke (plumbing only) Hopper + Ant from the unpacked feature site; prereg for the 5 x 10 runs | 0.5 | END rc=0, TEST summary emitted |

**Total ~11.75 agent-days, call it 12** (range 10.5-14; FFI/parity in step 3 and G1's gate are the variance).
The un-shared version was 8.5. The difference (G1 + the Python base work) is the price of one design instead of two.

Order: 0 and G0 first. G1 code is ready about day 4 and lands at the next drone lineage boundary (it never pauses
IDS, and never deploys while a chain is armed). Steps 3-5 develop in parallel on the story branch against the
unpacked feature site. Locomotion merges to main only after G1, so the shared base never coexists with the old drone
copy on main. G0 touches only ram_core: the worker wheel is not rebuilt now. Its `ReadParams` construction sites
change in source and ship at the worker's next natural swap. Production compute (5 bodies x 10 models): measure
step-4 throughput before promising. IDS keeps priority (max 2 heavy runners).

## 9. Risks (top first)
1. **G1 touches the live drone lineage.** A refactor of `WnnController`'s output path plus a shader-helper move
   (CTRL-38 codegen sensitivity). The bit-identity gate is the protection. If the gate fails we fix, we do not fence.
2. **Memory per genome** (diverse states: ~10^8 accumulator entries possible on Humanoid with `Run` scope). Levers:
   `Round` scope (the drone's bound), fewer bits/neuron, capped search samples, `calculate_adaptive_pool_size`. Measured
   in step 4.
3. **Capacity on Humanoid / HalfCheetah** (DWC itself was capacity-limited on HalfCheetah). The prereg states the
   expectation in advance.
4. **MuJoCo FFI layouts per version.** Pinned headers + `mj_version()` check + dlopen contain it.
5. **Teacher drift across MuJoCo versions.** Re-score, report ours.
6. **Fairness framing.** 1M-step teacher + GA env steps vs reward-only DWC. Report env steps; CTRL-170 is the
   reward-only row.
7. **Deploy footprint.** Report written cells/bytes next to DWC LUT counts.
8. **Return noise as fitness.** CRN pools, 5 folds, MSE combine as fallback.

## 10. Pre-existing duplications found (raise; not silently fixed)
1. `controller_rollout.metal` carries per-shader copies of `output_target_bit` / `map_target_level`, against the
   common.metal rule. **Fixed in G1.**
2. Two vote-tally storages (`vote_tally.rs` i64 map vs `SparseTrainer` `Votes`, which ignores `VoteShare`). **Fixed in
   G0/G1.**
3. `counter_rng_*` PyO3 wrappers are written twice (`pyapi/counter_rng_api.rs` and `controller/lib.rs`); the
   `ram_core::cancel` pattern (pyfunction in ram_core, registered by each wheel) is the fix. Touches the worker wheel,
   so schedule with its next swap.
4. The uniform-quantile threshold rule exists twice (drone `np.quantile` ladder in `evaluator.py`, IDS
   `np.percentile` in `representations/thermometer.py`). Unifying changes IDS cut caches (`CUT_METHOD_VERSION`), so
   it is its own story. Locomotion uses the IDS one and adds no third.
5. Two classes named `ControllerMemoryGAStrategy` (`ga_memory.py`, `arch_strategy.py`; phased_ga uses the latter).
   Check whether the `ga_memory.py` one is dead, and delete it if so.

## 11. Rejected alternatives (one line each)
- A 4th wheel `ram_locomotion`: superseded by Luiz's lean. Its one real advantage (deploy independence) is kept by the
  feature build in its own site dir.
- Always-compiled locomotion module: every locomotion edit would change the installed drone .so.
- Link-time MuJoCo (`mujoco-rs` / rpath): the dyld history; dlopen avoids any link.
- A locomotion `RamPolicy` class next to `WnnController`: the parallel class Luiz rejected.
- Promoting only free functions while the drone keeps inline fields: zero copied logic, but still two layer shapes.
  `BankLayer` held by both is the fit.
- A step-level `Plant` trait: the drone has no such abstraction to share; the episode-level plugs are the shared env
  boundary.
- Porting the drone's whole DAgger round loop onto the plug now: moves every pinned drone path for no locomotion gain
  (decision 3 keeps it priced).
- `ClusterGenome` + `ArchitectureGAStrategy` (old doc): the IDS stack has no bank/level roles, no single-layer
  controller semantics and no memory stage. `RecurrentArchGenome` at sn = 0 is the drone's own single-layer genome.
- A full `ClosedLoopEvaluator` base class: the GA contract is already `batch_evaluate_fn`; the reusable parts are the
  cancel guard, FFD packer and fold seeds, and rewriting `_evaluate_core` would risk the drone for nothing.
- gymnasium stepping from Python in production; MJX / MuJoCo Warp (no Metal); SB3 / Minari teachers; storing the DAgger
  dataset (the accumulator is the aggregation).

## 12. Decisions needed from Luiz
1. `BankLayer` + `ThermometerEncoder` in ram_core with `WnnController` holding them (G1, gated): approve?
2. `ImitationEnv` + `imitation_write_iteration` as the third WNN-15 plug, with `SparseTrainer` as the one rule-aware
   accumulator (`VoteTally` storage folded in): approve?
3. Drone `sn = 0` DAgger onto the imitation plug *later*: a follow-up story (~1.5 days + gate), or leave the drone round
   loop as is?
4. Memory mode: QUAD_WEIGHTED cumulative OI primary, BINARY antagonist `Vote(0.1)` (the drone base) as ablation?
5. Tally scope default for locomotion: `Run` (true DAgger aggregation, more memory) or `Round` (the drone's bound)?
   Proposal: `Run` if step-4 memory fits, else `Round`.
6. The locomotion feature build deployed in its own unpacked site dir with its own `LOCOMOTION_ABI`: OK?

Decided 20/12: placement inside `ram_controller`; teacher weights npz + YAML sidecar; 5 seeds cycled over 10
students; the ram_core promotions of the thermometer target/encode and the MLP forward.
