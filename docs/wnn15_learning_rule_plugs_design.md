# WNN-15: learning rules as plugs (R reward-modulated writes, G GA-Memory v2)

Design only (12/12/2026, ~06:15 EST). Question from Luiz: are CTRL-147 R and GA-Memory v2 G reusable plugs, the
way EDRA, DAgger and BPTT are supposed to be, so that IDS (or any WNN problem) can use them?

## 0. Honest answer: not today

| Piece | Where it is | Reusable? |
|---|---|---|
| Cell semantics: `CellMode`, `WriteRule`, `quad_step`, nudge, `coin_prob` | `core/cell_write.rs`, `core/cell_mode.rs` | yes, shared by both wheels |
| Order-free tally weight `VoteShare` | `core/vote_share.rs` | yes |
| Supervised accumulate/commit `SparseTrainer` | `core/train.rs` | yes (labels only) |
| Counter RNG | `core/counter_rng.rs` | yes |
| R: explore read, returns, twin advantage, tally, κ commit, D8 cap | `controller/reward_writes.rs` (branch `ctrl147-teacher-free` @ 82c90301f, ABI 91) | **no**: one 747-line file mixes the pure rule (`discounted_returns`, `twin_advantages`, `vote_weight`, `tally_trace`, `committed_cell`, `commit_plan`) with `AttitudeSim` / `WnnController` / `dagger_train` / `episode_regime` |
| G v1 genome + operators | `src/wnn/control/ga_memory.py` + `memory_mutate_values` / `memory_crossover_keyed` / `memory_random_values` in `controller/lib.rs` | **no**: Python lists, controller-only pyfunctions; v2 (universe growth, visit-weighted mutation) not built | (CTRL-171, ABI 107: those Python exports, `memory_crossover_values`, `random_values` and `crossover_values` were removed; `ga_memory.py` v1 deleted)
| DAgger / EDRA-BPTT | `controller/dagger_train.rs`, `controller_training.rs`, `bptt_*` | **no**: substrate-bound too. IDS trains through `sparse_memory` / `adaptive/` / `multistage.rs` |

So the cell primitives are shared, but every TRAINER (DAgger, BPTT, R, G) is bound to its substrate. "Plug" is
aspirational for all of them, not only for the new ones. The R logic is already about 80 % pure functions, so
extracting it is cheap. G v2 does not exist yet, so building it as a plug costs no more than building it
controller-only.

Context: both CTRL-147 s1 VAL gates FAILED at ABI 91 (`logs/controller/ctrl147/data/ctrl147r{q,b}_s1__val_gate.json`,
criteria a=true, b=false, c=false; lost 100 % on every unit). That is a result about R on this controller, not about
the layering. The refactor below must not be sold as a fix for it.

## 1. The layering: a learning rule = evidence source × commit policy

Every RAM trainer we have does the same two things. It produces **write evidence**: per visited (unit, address),
"push toward bit b with integer weight w". Then it **commits** that evidence into cells under a policy. DAgger takes
b from the teacher, IDS from the label, EDRA/BPTT from the solver's desired state, R from the fired bit XOR
sign(advantage). The commit policies are immediate nudge (DAgger), OI counter (IDS QUAD), signed vote (IDS vote) and
tally + κ + cap (R). G is the outlier: it searches cell values directly and produces no evidence.

```
ram_core::learn        pure rules: VisitBatch, credit, RewardTally, commit plan, ExploreRead, CellStore trait,
                       MemoryGenome / AddressUniverse / variation operators. No physics, no dataset.
substrate adapter      implements RewardEnv / FitnessEnv / CellStore: controller (AttitudeSim + Metal scorer),
                       IDS (cached encoded samples + Forward). Owns rollouts/forward and the reward definition.
owning wheel pyapi     thin #[pyfunction]s: ram_controller (controller adapter), ram_accelerator (IDS adapter).
Python                 orchestrates only: typed configs + one registry entry per rule.
Svelte                 displays the chosen rule + its config (flow params).
```

## 2. Core (`ram_core/learn/`, one type per file)

- `visit_batch.rs` `VisitBatch { units: u32, addrs: Vec<u64>, fired: PackedBits, row_ids: Vec<u32> }`:
  row-major [row × units], where a row = one decision (controller) or one sample (IDS). `layer` is implicit: v1 is
  output layer only (R is exact only for sn = 0). A `layer: u8` field is added when a hidden layer gets a coin, not
  before.
- `explore_read.rs` `ExploreRead { eps: f32, seed: u64, channel: u64 }` with `fired(cell, mode, row, unit) -> bool`.
  QUAD: coin < clamp(weight, ε, 1−ε). BINARY: fire_bit XOR (coin < ε). This is moved verbatim from `ExploreDecode`.
  The antagonist `bank_decode` stays in the controller: it is a decode, not a rule. GPU twin `wnn_explore_fire` goes
  in `core/shaders/common.metal` when the Metal rollout needs it (never a per-shader copy).
- `credit.rs` `discounted_returns(r, γ)`, `twin_advantages(ga, gb)`, `batch_sd(..)`, `vote_weight(a, scale, max)`.
  Moved verbatim.
- `reward_tally.rs` `RewardTally` (FxHashMap<(u32,u64),i64>): `add(&VisitBatch, &[f64] credit, sd, &RewardWriteParams)`.
  Every visited cell is a key, so `len()` is the number of visited cells (D8). The arithmetic stays
  `VoteShare::MAJORITY.delta`.
- `cell_store.rs` `trait CellStore { fn read(&self, unit: u32, addr: u64) -> u8; fn write(&mut self, unit: u32,
  addr: u64, v: u8); fn mode(&self) -> CellMode; }`. This is the only coupling to a substrate's memory.
- `reward_commit.rs` `commit_plan(&RewardTally, &impl CellStore, kappa, cap) -> CommitPlan`, plus `apply`.
  `committed_cell` becomes `CellMode::signed_commit(cell, net, kappa)` in `cell_write.rs`, so the cell rule sits
  with the others. QUAD uses `quad_step`; BINARY uses true/false_cell; any other mode returns `Err` (as today).
- `reward_write_rule.rs` `RewardWriteRule::iterate(env: &impl RewardEnv, store: &mut impl CellStore,
  p: &RewardWriteParams) -> RwStats`: the whole R iteration (twin rollouts → credit → tally → κ/cap commit) written
  ONCE. `trait RewardEnv { fn rollout_pairs(&self, store: &dyn CellStore, explore: &[ExploreRead; 2], pair: u32)
  -> [(VisitBatch, Vec<f32>); 2]; fn pairs(&self) -> u32; }`. The rule controls the order-independence, so no
  adapter can break it.
- G: `address_universe.rs` `AddressUniverse { keys: Vec<(u32,u64)> sorted, visits: Vec<u32> }` with
  `grow(&VisitCounts) -> GrowDelta`. Growth is behaviour-neutral: new cells enter as the unwritten value.
  `memory_genome.rs` `MemoryGenome { values: Vec<u8> }`, indexed by the universe; `apply(&self, &AddressUniverse,
  &mut impl CellStore)`. `memory_variation.rs` holds visit-weighted mutation (QUAD ±1 step, BINARY flip; k cells,
  1/5 rule upstream), keyed uniform crossover and random init, all on the counter RNG keyed (seed, gen, genome,
  cell). **The controller's `memory_mutate_values` / `memory_crossover_keyed` / `memory_random_values` cores move
  here and the pyfunctions become wrappers**, so we keep one implementation, not two. `trait FitnessEnv { fn
  score(&self, &[MemoryGenome], &AddressUniverse) -> Vec<f64>; fn capture(&self, &[MemoryGenome],
  &AddressUniverse) -> VisitCounts; }`.

## 3. Adapters

**Controller** (`controller/`, ABI bump): `reward_writes.rs` shrinks to `StudentFlight` + `impl RewardEnv`
(twin flights, SF reward per D6) + `impl CellStore for WnnController` (output layer). It keeps `teacher_guard`,
`sf_reward` and `record_student_addresses` (as `FitnessEnv::capture`). G's `score` = the Metal scorer with a reward
buffer (the CTRL-147 §3 work, unchanged in scope).

**IDS** (worker root, worker ABI bump): `ids_learn_env.rs`. CellStore = `SparseLayerMemory`. A row = one training
sample from the IDS cache. The forward runs with `ExploreRead` on the sample's cluster cells. The per-row reward is
`+c_k` if the sample's argmax/threshold decision is correct, else `−c_k`, with c_k the cost weight (default: the
existing class-frequency weights; an FPR-weighted variant is an option). The twin is a second coin seed on the same
sample, so the advantage is the coin's effect only. No temporal credit: γ = 0, one decision per row. Fitness and
protocol: R is a TRAINER, so it sits exactly where supervised writes sit. In K-fold CV it trains on 4 folds and
scores the held-out fold, and the arch GA above it is unchanged. Val is used only by the existing val_cal
calibration, and TEST is never touched.

**Is reward-writes on a classifier meaningful? Honestly: as a primary trainer, no.** With full labels the supervised
write already receives, per cell, the exact target that R would have to discover through 1-bit bandit feedback. R
sees strictly less information, so expect it to be at best equal. It does have three real uses. (1) A **cost-aware
refinement pass** on top of a supervised memory: it is error-driven, writes only decision-relevant cells, and can
optimize the operating objective (FPR-weighted) rather than per-class counts. (2) **Bandit / analyst-feedback IDS**,
where an alert is confirmed or dismissed later: a real deployment mode with no full labels. (3) A **genericity proof**
for the plug. **G on IDS is weaker still.** On a static dataset the universe is simply the set of addresses the
training folds visit (fixed, no growth), and supervised writes are already the per-cell closed form. G could only win
on cluster-level interactions, at 10⁶-dimension cost. Leak hazard: if G's fitness is the held-out fold score, the
cells are fit to the eval fold, which is the 28/05 train-on-eval leak. So G-on-IDS needs per-fold populations scored
on train folds, which costs 5× (see open decision 4).

## 4. Existing trainers (propose, do not do now)

Later, DAgger, IDS supervised and EDRA/BPTT become **evidence sources** behind one `WriteEvidence` stream
(unit, addr, toward, w), and immediate-nudge / OI / vote / tally-κ-cap become **commit policies** over `CellStore`.
`SparseTrainer` is already the label-evidence + OI-commit instance. This is a story of its own: it touches the IDS hot
path, needs ids57 equivalence plus all controller parity sweeps, and must not ride on the CTRL-147 merge.

## 5. Python and full stack

- `src/wnn/ram/strategies/learn/` (self-contained): `CellTrainerType` enum (SUPERVISED, REWARD_WRITES; the factory
  lives with it), `reward_write_config.py` `RewardWriteConfig(gamma, eps, eps_final, anneal_every, n_pairs,
  w_scale, w_max, kappa, write_cap, iterations)`, `memory_ga_config.py` `MemoryGAConfig(population, generations,
  grow_every, capture_elites, max_cells, k_mutate, one_fifth)`. These are typed dataclasses, with no kwargs.
- G is `OptimizerStrategyType.MEMORY_GA`, an `OptimizationTemplate` strategy (Python runs the generations, Rust does
  variation and scoring), and it replaces `ga_memory.py` v1 rather than sitting beside it.
- The controller bench `teacher_free/rw_train.py` builds `RewardWriteConfig` from argv. IDS adds the flow params
  `cell_trainer`, `rw_*`, `mga_*`. Path: dashboard POST /api/flows `params` → `KNOWN_PARAMS` (params.py) → worker
  → typed config → `ram_accelerator` pyapi → `ids_learn_env.rs` → `ram_core::learn`. Svelte shows `cell_trainer`
  and its config in the flow detail (display only).

## 6. Migration from `ctrl147-teacher-free`, ABI, proof

1. **Moves to ram_core:** everything in §2. **Stays in the controller:** StudentFlight, twins over AttitudeSim, SF
   reward, teacher_guard, antagonist bank decode, Metal scorer reward buffer, the pyfunction wrappers.
2. **ABI:** controller 91 → 92 (on top of CTRL-146's 90 and CTRL-147's 91, both still branch-only; the live tree
   is at 89). A ram_core change means both wheels rebuild. The worker links none of `learn/` until (b), so the
   worker wheel is rebuilt and checked but **swapped only at an IDS flow boundary** (`scripts/worker_swap.py`). Worker
   ABI 34 → 35 only with (b).
3. **Flag-off identity:** (i) a golden pin taken BEFORE the refactor: `reward_write_iteration` × 3 at fixed seeds,
   QUAD and BINARY, with `memory_digest` + `RwStats`, which must be bit-identical after it (thread count 1 and 8);
   (ii) the G v1 operator pins (`memory_*` outputs) identical after the move; (iii) all `cargo test -p ram_controller`
   tests incl. the 14 parity sweeps, plus `cargo test -p ram_core`; (iv) the experiment driver `--gate` on the TWTM
   lineage (R/G are opt-in, so the tree must reproduce); (v) at the worker swap, `scripts/ids57_abi_equivalence.py`.

**Estimate (agent wall-clock):**
- (a1) R extraction + controller adapter + pins: **~2.5 h**.
- (a2) G v2 as a plug (core genome/universe/variation, controller `FitnessEnv` with the Metal reward buffer,
  `MEMORY_GA` strategy, retiring v1): **~1 day**.
- (b) IDS adapter (CPU path, flow params, KNOWN_PARAMS, dashboard field, CV wiring): **~1 day**, plus ~0.5 day for
  the GPU explore read (GPU-first).

**10:30 EST window: (a) as a whole does NOT fit. a1 fits.** The smallest safe slice is a1 only. That means the R
rule in `ram_core::learn`, `reward_writes.rs` reduced to the adapter, the golden pin bit-identical, cargo tests green,
and merging the branch (it carries CTRL-146 ABI 90 with it) via the main-merge worktree. Install the controller wheel
only if no controller job (SF-PPO training, CTRL-146 reads) is about to spawn a fresh import. Build the worker wheel
but do not swap it. G v2 and the IDS adapter are follow-up stories.

## 7. Rejected alternatives

- Keep R in the controller and write an IDS copy later: rejected because it creates two implementations (house rule).
- A `LearningRule` trait object with `**config`-style dynamic params: rejected because it is untyped and hides
  forwarding gaps.
- Moving DAgger/BPTT behind the interface now: rejected as scope creep on a deploy day, since it touches the IDS hot
  path.
- A Python R loop over Rust primitives: rejected because loops belong in Rust and it would break the rule's
  order-independence guarantee.

## 8. Open decisions for Luiz

1. Approve the layering (evidence × commit; `ram_core::learn` + `CellStore`/`RewardEnv`/`FitnessEnv`) as a
   deliberate core extension (architecture-integrity rule: it is a training paradigm, not a new neuron).
2. 10:30: merge slice a1 (R plug, identity-pinned), or merge the branch as-is and refactor after? The R gates failed,
   so nothing flies on R today either way.
3. IDS adapter: run it at all given the honest expectation (≤ supervised)? If yes, the target is "cost-aware
   refinement after supervised writes" (reward = FPR-weighted correctness), not a replacement trainer.
4. G on IDS: skip (recommended), or fund the 5× per-fold design that avoids the eval-fold leak.
5. Should the §4 unification of DAgger/EDRA/BPTT/IDS-supervised under evidence × commit get its own story now, or
   only after a second substrate actually uses a plug?
6. Since both R gates failed: build G v2 as a plug next (D7 says fly G regardless), or first diagnose R (lost 100 %
   on every unit; criterion a = true means it beat the EMPTY return bar but never held flight)?
