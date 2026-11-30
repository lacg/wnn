# Directed ("purposeful") mutation: design (draft, 30/11/2026)

Status: DESIGN ONLY. No code, no build, no flow. Requested by Luiz on 30/11.
Evidence:
- `docs/ids_fuzzers_s_separation.md` (IDS-85)
- `docs/ids_outside_s_and_width.md` (IDS-86)
- `docs/ids_focused_graft_phase_design.md` (the graft, a hand-built one-shot case of this operator)

**This is an OPERATOR, not a neuron type.** A directed child is an ordinary genome: same `Memory` semantics, memory mode,
write rule, kernels and exporters. Only the choice of WHICH neuron changes, and WHICH input bits it gets, is informed
by TRAIN errors instead of being uniform. Under the Architecture Integrity rule it still needs Luiz's sign-off (D1).

## 0. The problem in one paragraph

Today every connection the GA creates is a uniform draw, `rng.gen_range(0..total_input_bits)`. That draw sits at three
sites in `core/neighbor_search.rs`:
- `push_random_neuron` (the NEURONS phase);
- the add-bits branch of `mutate_bits_phase`;
- the ±2 drift of `mutate_connections_phase`.

All direction comes from selection. On unswr, the move that helps is to assemble a neuron that holds many cut points of
3 features and the TTL anchor bits together (IDS-85 §2h, IDS-86 §1d/§2). A uniform draw over ~2,000 encoded bits almost
never produces that move, so the GA adds only −0.02 to +0.16 TEST F1 over the grid winner. Directed mutation replaces
the uniform draw with a proposal distribution computed from the parent's own TRAIN errors. It also replaces the "drop
from the tail" victim with a credit-ranked victim.

## 1. What already exists (survey; the no-duplicates rule applies)

| mechanism | where | signal | label-aware? | status |
|---|---|---|---|---|
| `axonogenesis_pass` | worker `adaptation.rs` | per-connection entropy; top-20 marginal-entropy candidates; accept if old-memory accuracy improves | weakly (accepts on accuracy, proposes label-blind) | LM-era Lamarckian path |
| `axonogenesis_pass_adaptive` | worker `adaptive/adaptive_eval.rs` | same algorithm on GroupMemory | weakly | `genesis_mode="axonogenesis"` |
| `_axonogenesis` | `control/arch_adaptation.py` | input-bit entropy; rewires the lowest-entropy connections to the highest-entropy unused bits | no | **a Python loop** (violates Rust-first) |
| Phase-5c wish injection | `control/recurrent_genome.py::_mutate_connections` + `controller.rs::split_train_loop` | bits that the discriminative walk wanted for an unresolved conflict | yes (conflicts) | env-gated `WNN_STATE_SPLIT=1`, legacy state layer |
| graft (designed, not built) | `docs/ids_focused_graft_phase_design.md` | rfgain80 pool + TTL anchors per stratum | yes (strata) | one-shot, post-GA |

Three of the four are label-blind: a high-entropy bit is not a bit that separates the errors. The wish mechanism is
label-aware but tied to the legacy split trainer. **Directed mutation is the label-aware generalisation of all of
them.** After adoption, the rest should be retired or re-expressed on it (D2). This design does NOT delete them; that
is Luiz's call, because the Lamarckian genesis modes are reachable from flows.

## 2. Credit: which neuron (Q1)

### Error signal (domain-blind)

Over a row set R (TRAIN only, §5), the domain adapter supplies:
- the packed input bits of every row;
- per (row r, cluster c): the target cell `t_rc ∈ {0,1}` (should c's neurons fire on r);
- per (row r, cluster c): the decision gradient `g_rc ∈ {−1, 0, +1}`: the sign of the score change that would help
  row r, and 0 when the row is outside the decision set;
- per (row r, neuron j): the effective cell weight `v_j(r)`. This is what the production scorer feeds
  `cell_to_weight`, i.e. the `NeuronOutputs` definition, reused rather than redefined.

**Decision set** = misclassified rows plus correct rows within one neuron-vote (1/n_c) of tau. On E these are the
530–606 rows of IDS-85 §2d, and they are where a single neuron can flip a decision.

### Credit rule (chosen): first-order leave-one-out margin change on the decision set

For a mean vote, removing neuron j from cluster c changes that cluster's score on row r by exactly
`(s_c(r) − v_j(r)) / (n_c − 1)`. So

```
credit_j = Σ_r  g_rc · (v_j(r) − s_c(r)) / (n_c − 1)          (c = cluster of j)
```

- Positive credit means j pushes decision rows the right way. Victims are the lowest credit.
- The rule is **exact** for the score. Only the threshold step is nonlinear.
- Cost is O(|R| × neurons), about 16M multiply-adds for 32K rows × 500 neurons. That is negligible next to the
  training pass that produces `v`.

### Rejected credit candidates

- **Per-neuron discrimination d on the error set.** IDS-85 §2f is the counter-evidence. Attack neurons have d ≈ 0 and
  are still useful, because they cancel the benign cluster's noise in the margin. Keeping only the discriminating
  neurons lost 3–5 AUC-S. Credit by d would pick exactly the cancellers as victims. LOO keeps them, because correct
  decision-set rows count in their favour.
- **Address-collision rate.** It has no spread to rank on: 87–96 % of S reads are contested for every neuron (IDS-85
  §2c). It measures saturation, not harm.

### Victim placement and copies

- If the victim has copies, the replaced occurrence is its LAST copy. This is the graft's `random_lastcopy` rule, for
  the same IDS-50 ordinal reason: survivors keep their masks and their cells.
- Ties break by lower index, so the choice is deterministic.

## 3. Proposal: how to mutate (Q2)

For a victim j in cluster c, with connections C_j:
- `E_j` = the decision rows where j votes against the target: `(v_j(r) ≥ .5) ≠ t_rc` and `g_rc ≠ 0`.
- `R'_j` = the rows of R that land on an address of j that some row of `E_j` also reaches. These are j's
  error-touching regions: the errors plus their confusers.

**Two bit weights, both integer counts (so rayon order cannot change them):**

- **Anchor weight `A_b`** = `|mean_{E_j} x_b − mean_R x_b|`. It says where j's errors live. It is the domain-blind
  form of the TTL lesson:
  - S holds about 59 % of the FN and 69 % of the FP, so `A` is maximal on the sttl / ct_state_ttl bits;
  - unanchored focused neurons lost on every measured point (0/18 on S, 0/27 on T).
- **Separation weight `S_b`** = the within-address Gini reduction of `t` over `R'_j` from adding bit b, for b ∉ C_j.
  It says what splits the errors from their confusers given what the neuron already sees. This is the per-neuron
  form of the graft's "in-stratum split gain" (`rfgain80_v1`), computed from counts rather than by fitting an RF.

**Redundancy discount (diversity, §4).** Each weight is divided by `1 + λ · u_c(b) / n_c`, where u_c(b) is the
number of neurons in cluster c already holding bit b. λ = 1 in rule v1. This promotes axonogenesis's Jaccard
redundancy penalty into the one shared implementation.

**Draw.** Over the allowed bits:

```
p_b = (1 − ε) · w_b / Σw + ε / |allowed|
```

- Sampling is without replacement, using Efraimidis–Spirakis keys from `counter_rng`. It is order-independent.
- ε = 1 is the current uniform draw in distribution, so random mutation is the nested special case.
- `allowed` = all bits minus C_j, intersected with the domain mask (controller receptive-field bank, conn scope).

**Moves (phase-aware; each phase still touches only its own dimension):**

| phase | today | directed move |
|---|---|---|
| NEURONS | ±3 % count, add at the tail with uniform connections, drop from the tail | **replace**: the victim's last copy is replaced by a new neuron of the cluster's mode width. It draws `k_a` anchors ∝ A, then the remaining bits ∝ S′, where S′ is S recomputed with addresses defined by the chosen anchors (the anchors define the region, as TTL defines S). The count is unchanged. Growth adds directed neurons in the same way. |
| BITS (grow) | append uniform bits | append bits ∝ S |
| BITS (shrink) | drop a uniform subset | unchanged in v1 |
| CONNECTIONS | ±2 drift per connection | **swap** in a victim: the outgoing connection is drawn ∝ 1/U_i, where U_i is the leave-one-bit-out separation of connection i, so anchors are rarely dropped. The incoming bit is drawn ∝ S. |

**Width (BITS phase) and the ABI-32 rule.**
- Directed moves never choose a width. Width stays the BITS phase's job, and the NEURONS replace move uses the
  cluster's mode width, so v1 creates no new mixed-width clusters.
- IDS production flows have no BITS phase, so the v1 IDS effect is the 80b NEURONS-replace move. That is IDS-86's
  "80b focused" point: about +0.09–0.11 VAL, hand-built.
- IDS-86's 80 → 120b gain needs wider directed neurons inside 80b clusters. That is mixed width with max > 64.
  - It is an optional v2 knob (`ga_directed_width`, D5).
  - It requires the ABI-32 fix (8c03b72d). Directed lands on top of `ids-mixed-width-fix`, so the wheel already
    has the fix.
  - The graft's `check_abi` / `MIXED_WIDE_MIN_ABI` guard becomes ONE shared helper. The graft and directed both
    call it; nobody keeps a second copy.

## 4. Exploration vs exploitation (Q3)

- **Mix:** a fixed rate `ga_directed_rate` per child.
  - With probability `rate`, the child's phase mutation is the directed move. Otherwise it is today's random move.
  - The budget and receptive-field projection run after either one, unchanged (one enforcement point).
  - There is no annealing in v1.
- **Bandit (v2, not v1).** v1 logs, per generation, the children per operator and the fraction that beat their
  parent's CV fitness: `[DIRECTED] gen=12 dir=24/50 beat=7 rand=26/50 beat=3 jac=0.21`. Adaptive pursuit
  (Thierens 2005) can then be fitted from real logs instead of being designed blind.
- **Diversity** (the IDS-86 lesson: focused 160b neurons converged to Jaccard 0.58, and copies added nothing):
  1. sample, never argmax;
  2. the ε floor;
  3. the per-cluster redundancy discount (§3);
  4. each victim's proposal comes from its own E_j, so different victims get different targets;
  5. the existing `known_fps` re-mutation and `ga_dedupe_neurons` still apply.

  The log reports the mean within-cluster pairwise Jaccard of the directed neurons. Above 0.40 (the 128b level in
  IDS-86, where gains flattened) is the alarm.

## 5. Leakage, determinism, RNG (Q4)

### IDS: rows

The error signal for parent p in generation g uses fold `k = rotation(g)`:
- train on the other 4 TRAIN folds;
- score fold k's rows out-of-fold.

It reads only fold indices that `validate_folds` checks against `num_parts`. **The function takes no partition
string**, so VAL and TEST are unreachable by signature, not by convention.

### IDS: the CV-selection optimism (must not be glossed)

Every TRAIN row is a held-out row of some CV fold. So a proposal built from fold k's errors and then scored by the
5-fold mean has seen fold k's labels.

- This is the feature-selection-outside-CV bias (Ambroise & McLachlan 2002). It is the same class as:
  - cut-E's thresholds, fitted on all of TRAIN before CV (`xgb_split_cuts.py`);
  - the graft's CV row (graft doc §4).
- It is NOT a VAL/TEST leak, and the TEST report stays clean.
- The risk is that the GA prefers directed children on an optimistic CV and selects worse genomes for TEST. Two
  defences:
  - the statistic is a low-dimensional bit distribution, not memorised labels;
  - the offline check (§9) judges on a TRAIN part that neither the proposal nor the CV fitness ever saw. If the
    judged gain is much smaller than the CV gain, the optimism is real, and the remedy is a proposal fold excluded
    from that generation's fitness (D4).

Flag for experiment-design before any flow.

### Controller

- The error rows are a reservoir of the DAgger records written during the genome's final training fold, with
  teacher labels. Those records come only from training-pool episodes.
- `--val-units` and `--test-seeds` episodes never pass through the trainer, so they cannot enter.
- In-sample errors are the right signal here: controller folds ACCUMULATE, and an unresolved same-address label
  conflict IS the connectivity deficit (the split trainer's original wish logic).

### Determinism

- The row subsample, the draws and the victim ties are pure functions of
  `(seed, generation, parent fingerprint, neuron, sub-draw)` through `ram_core::counter_rng`.
- The gains are integer counts.
- The directed gate draws from a counter keyed on the call's `seed`, never from the `StdRng` stream.

### Flag off

`ga_directed_rate = 0` (the default) means:
- `GAConfig.directed = None`;
- no error-signal pass, no plan, no draw;
- `search_offspring` is bit-identical, pinned by extending the existing GOLDEN_SEARCH / GOLDEN_OPERATORS tests;
- the controller mutators take the existing branch.

## 6. Architecture for reuse (Q5)

### ram_core (shared; host-side only, so no Metal twin and no GPU parity burden, the `receptive_fields.rs` pattern)

| file | responsibility |
|---|---|
| `core/error_signal.rs` | `ErrorSignal` { `rows: PackedBits`, `num_rows`, `targets: Vec<u8>` (row × cluster), `grads: Vec<i8>` (row × cluster), `cells: Vec<f32>` (row × neuron, effective weight), `allowed: Option<Vec<Vec<u64>>>` (per-cluster bit mask) }. Validation only. |
| `core/neuron_credit.rs` | `pub fn neuron_credit(sig: &ErrorSignal, neurons_per_cluster: &[usize]) -> Vec<f32>` (§2) |
| `core/bit_proposal.rs` | `BitProposal` { `anchor: Vec<(u32, f32)>`, `separation: Vec<(u32, f32)>` } (sparse, top-256 kept). `BitProposal::for_neuron(sig, cluster, conns, cluster_conns, cfg)`; `for_new_neuron(sig, victim_errors, anchors, cfg)`; `draw(&self, k, exclude, eps, coords) -> Vec<i64>` |
| `core/directed_plan.rs` | `DirectedConfig` { `rate`, `anchor_bits`, `eps`, `redundancy`, `max_rows` } + `DirectedPlans`: a `HashMap<NeuronKey, VictimPlan>` holding credit and the lazy proposal. It is keyed by **NeuronKey**, not by position, so a crossover child finds both parents' entries for the neurons it inherited. `build(sig, genome, cfg)` and `merge`. |
| `core/neighbor_search.rs` (mod) | `GAConfig` / `MutationConfig` gain `directed: Option<Arc<DirectedPlans>>` + `DirectedConfig`. `mutate_ga` gates on the rate and calls `directed_neurons_replace` / `directed_bits_grow` / `directed_connection_swap`. A child with no planned neuron falls back to the random move, and the fallback is counted. |
| `core/directed_mutation_tests.rs` | see §9 |

### Worker crate (`ram_accelerator`, IDS adapter)

- `ids_error_signal.rs`: `oof_error_signal(cache, genome, fold, max_rows, seed) -> ErrorSignal`.
  - It is the fold-aware variant of `export_neuron_outputs_ids_cached`: train on folds ≠ k, export cells on fold k's
    decision rows.
  - It also supplies both deferred graft items: `train_impact` = `neuron_credit`, and `auto_tree_v1`'s OOF per-row
    scores. That is one implementation, not three.
- `pyapi/ids_cache_api.rs`:
  - `search_offspring` gains `directed_rate: f64 = 0.0`, `directed_parents: usize = 4`, `directed_anchor_bits: usize
    = 2` and `directed_eps: f64 = 0.1`.
  - When the rate is > 0, it builds plans for the top-`directed_parents` parents by `fitness_scores` inside the same
    call, then breeds.
  - Cost: `parents × 1/5` of a CV evaluation, about 1.6 % of a 50-child generation at k = 4.
  - Probe surface: `directed_plan_probe(genome, fold, ...) -> (credits, victims, proposals)` and
    `apply_directed(genome, plans, phase, seed) -> genome`.
- ABI 31 → **33**, built on `ids-mixed-width-fix` (32).

### Controller crate (`ram_controller`)

- `directed_signal.rs`:
  - a bounded reservoir (`max_rows`, counter-RNG reservoir sampling) of the output-layer input bits;
  - per output bank, the target cell `t` and the gradient `g`, derived from the teacher label versus the student's
    decoded action;
  - the bank → `allowed` mask from CTRL-45 receptive fields, so the RF projection is a no-op on directed bits.

  The exact label → (t, g) mapping for the delta / thermometer output encoding needs a `training-algorithms` pass
  (D6).
- The genome evaluation returns a `DirectedPlan` pyclass (opaque handle) beside `TrainStats`.
- `arch_ops.rs` gains `resample_suffix_directed` and `replace_output_neuron_directed`, drawing through `ram_core`.
- ABI 74 → 75.

### Python (orchestration only)

- `src/wnn/ram/strategies/connectivity/directed_mutation_settings.py`: `DirectedMutationSettings` (frozen dataclass:
  `rate`, `parents`, `anchor_bits`, `eps`). It is domain-blind and used by both substrates.
- IDS:
  - `ids_param_resolution.resolve_directed(params) -> DirectedMutationSettings | None`;
  - `IdsEvaluatorSettings.directed`;
  - `ids_evaluator.search_offspring` passes the four args explicitly (no `**` splat);
  - `architecture_ga._rust_offspring` passes the settings through;
  - `ExperimentFlow` writes `extra_metrics.directed`, the per-generation operator counts (the `[DIRECTED]` line).
- Controller:
  - `phased_ga` flags `--directed-rate`, `--directed-anchor-bits` and `--directed-eps` build the same dataclass;
  - `evaluator.py` stamps `g.directed_plan`, at the site where Phase-5c stamps `g.pressure` today;
  - `recurrent_genome._mutate_connections` / `_mutate_neurons` call the directed `arch_ops` when the parent has a
    plan and the gate fires;
  - the wish-injection branch is retired in the same change, subject to D2.

### Refusals at ingestion (IDS)

Each of these is refused when the rate is > 0:
- `ids_receptive_fields="family"`: the projection would undo directed bits (the graft refuses this too);
- `ids_streaming`, hierarchical, multiclass: unmeasured;
- `ids_offspring_folds != "all"`.

### Full-stack param path (Rule 6)

1. Svelte: the flow JSON params → `POST /api/flows` (the free-form `params` HashMap). There is no dashboard Rust or
   Svelte change. The keys show in the generic params view.
2. Worker: `flows.config_json.params` → `validate_flow_params` (KNOWN_PARAMS) → `resolve_directed` →
   `IdsEvaluatorSettings.directed`.
3. `ArchitectureGAStrategy._rust_offspring` → `IdsEvaluator.search_offspring(...directed_*...)` → PyO3
   `IDSCacheWrapper.search_offspring`.
4. Rust: `oof_error_signal` → `DirectedPlans::build` → `GAConfig.directed` → `mutate_ga`.
5. Back: the `[DIRECTED]` log line + `experiments.extra_metrics.directed` → shown by the existing experiment page.

**KNOWN_PARAMS** (`src/wnn/ram/experiments/params.py`), with defaults and ranges:

| key | default | range |
|---|---|---|
| `ga_directed_rate` | 0.0 = off | [0, 1] |
| `ga_directed_parents` | 4 | |
| `ga_directed_anchor_bits` | 2 | 0 allowed only as the "no anchor" control |
| `ga_directed_eps` | 0.1 | (0, 1] |

The rule constants (λ, row cap 32,768, top-256) are fixed in rule version `directed_v1` and recorded in
extra_metrics. They are not params (Rule 3).

### Deploy

A `ram_core` change rebuilds BOTH wheels.

1. Land the `ram_core`, worker and controller code together; `cargo test` (§9).
2. **Controller wheel (swap-free, but NOT now).** Install it only after the CTRL-99 queue is done, or between its
   runs with the queue stopped. `logs/controller/ctrl99/queue_n10.sh` asserts `ram_controller.ABI_VERSION == 74`
   before every run, so an ABI-75 install aborts Q99 (`Q99 ABORT`).
3. **Worker wheel:** `maturin build --release` only, then `scripts/worker_swap.py` at worker-idle. Do this together
   with or after the armed ABI-32 swap. Worker Python lands at the same restart.

## 7. Relation to the graft (Q6)

The graft is a one-shot directed mutation with four parameters fixed:
- the victims are q per cluster, chosen by a rule, not by credit;
- the error set is fixed to a named stratum;
- the anchors are fixed to TTL;
- the pool comes from `rfgain80_v1` instead of the per-neuron count gain.

**It can be expressed as one call:** `apply_directed(genome, plans_from(stratum_signal, anchors_override), phase=
NEURONS_REPLACE, victims=q, rate=1, eps=0)`. The graft's proposal is a different rule (an RF fitted on raw buckets),
and the IDS-85/86 evidence was measured with it.

**Recommendation.** Keep graft v1 exactly as designed, so it is evidence-matched; the other architect pass owns that
doc. Then make graft v2 a thin caller of this operator, with `rfgain80_v1` as one `BitProposal` source. That leaves a
single draw, victim and ABI-guard implementation.

## 8. Prior art (Q7)

- **Guided mutation** (Zhang, Sun & Tsang 2005) samples part of each child from a probability model and copies the
  rest from a good parent. That is our rate + ε mix.
- **EDAs** (PBIL, Baluja 1994; UMDA; BOA, Pelikan et al. 1999) learn a distribution over genes. Borrow the
  distribution-as-operator idea. Avoid their known failure, diversity collapse from sharpening, which is why we
  sample with an ε floor and a redundancy discount.
- **Sparse-network rewiring** (SET, Mocanu et al. 2018; RigL, Evci et al. 2020) is the closest analogue: prune
  low-value connections, regrow where the gradient is large. Our LOO credit and within-address gain are the
  weightless counterparts. RigL's cosine-annealed update fraction is the natural v2 schedule.
- **Lamarckian GAs and the Baldwin effect** (Whitley et al. 1994) write learned traits back. Directed mutation writes
  nothing back; learning only steers where variation lands, which is closer to Baldwinian guidance. Rewired neurons
  drop their cells, as today.
- **Adaptive operator selection** (Thierens 2005, adaptive pursuit) is the v2 bandit.
- **Avoid:** computing the proposal on the rows that judge it (Ambroise & McLachlan 2002, §5), and argmax regrowth.

## 9. Validation before any flow (Q8)

1. **Rust unit tests** (`cargo test -p ram_core` and `-p ram_accelerator --lib --no-default-features`;
   `-p ram_controller --lib --no-default-features`):
   - **LOO exactness:** on a small genome, `neuron_credit` equals the brute-force sum of `g` × (score without j −
     score), computed by re-scoring through the production scorer.
   - **Proposal sanity:** a planted conjunction (class = x2 AND x5, conditioned on anchor x9) puts x2 and x5 at the
     top of S and x9 at the top of A. A uniform-label dataset gives S ≈ 0.
   - **Determinism:** two builds with the same coordinates are identical; with 1 rayon thread vs 16 they are
     identical.
   - **Flag-off goldens:** GOLDEN_SEARCH / GOLDEN_OPERATORS outputs are unchanged with `directed = None`.
   - **Copies:** replacing a duplicated victim removes its last occurrence, and every survivor's `NeuronKey` and
     ordinal are unchanged.
   - **Leak by signature:** `oof_error_signal` rejects a fold index ≥ `num_parts`, and the module has no
     VAL/TEST accessor.
2. **Operator-level probe (the MVP gate, VAL-free).**
   - On E winners 7591–7593, with `ids_num_parts = 6`: parts 0–4 are the K=5 CV world, and part 5 is the TRAIN
     judge, never seen by the proposal or the fitness.
   - For each genome, make 64 single-move children: 32 directed NEURONS-replace and 32 random replace (same victim
     positions, ε = 1), plus the same for CONNECTIONS-swap.
   - Read the fraction of children that beat the parent, and the mean Δ, on CV (parts 0–4) AND on the judge
     (part 5).
   - **Gate** (prereg): directed beat-rate > random on the judge for 3/3 genomes. If the CV Δ is more than 2× the
     judge Δ, the §5 optimism is material (D4).
   - This uses `directed_plan_probe` / `apply_directed`. There is no GA and no flow.
3. **Tiny GA check (VAL-free).**
   - unswr E config, GA Neurons, 15 gens, pop 24, `ga_directed_rate` 0 vs 0.5, 3 seeds, the same 6-part split.
   - Compare the final best CV fitness AND part-5 judge fitness. Report the `[DIRECTED]` beat rates and Jaccard.
   - Runs offline through the evaluator, not the worker queue.
4. **Flag-off end-to-end:**
   - a tiny grid+GA unswr flow before vs after the change gives identical genome_hashes, `iterations` and
     `test_summaries`;
   - a controller `--pop 12 --conns-gens 5` smoke gives byte-identical gen lines with the rate at 0.
5. **Controller smoke (rate 0.5):**
   - plans are non-empty on every evaluated genome;
   - directed bits fall inside the bank's RF mask;
   - children differ from parents;
   - no wish-path draw remains.

## 10. Work estimate and smallest first version (Q9)

| step | content | days |
|---|---|---|
| 1 | `ram_core`: ErrorSignal, credit, BitProposal, DirectedPlans, draw + unit tests + flag-off goldens | 2.0 |
| 2 | worker: `oof_error_signal`, probe PyO3 (`directed_plan_probe`, `apply_directed`), ABI 33 | 1.5 |
| 3 | operator-level probe (§9.2) | 0.5 + hours of runtime |
| **MVP** | **steps 1–3 = 4 days. Tests the hypothesis "a directed move beats a random move on unseen TRAIN rows" with the real implementation, no GA wiring, no flow.** | **4.0** |
| 4 | IDS GA wiring: search_offspring args, settings, KNOWN_PARAMS, refusals, `[DIRECTED]` log, end-to-end flag-off | 1.5 |
| 5 | tiny GA check (§9.3) | 0.5 + ~1 day runtime |
| 6 | controller adapter: DAgger reservoir, plan pyclass, directed arch_ops, wish retirement, flags, smoke | 3.0 |
| 7 | deploy (worker swap at idle; controller after Q99) | 0.5 |

**Total ≈ 11 days; IDS through step 5 ≈ 6.5 days.** IDS work outranks controller work, and unswr is the open front
(Luiz 30/11), so the controller (step 6) waits for the step-5 read.

**Smallest first version:** steps 1–3, NEURONS-replace only, at the cluster's mode width. If the probe gate fails, stop
there. Nothing has reached the worker queue or the controller wheel.

## 11. Open decisions for Luiz

- **D1.** Approve directed mutation as a GA operator (Architecture Integrity: no new neuron type, but a new learning
  pathway).
- **D2.** On adoption, retire the label-blind rewirers?
  - Candidates: both worker axonogenesis passes, controller Python `_axonogenesis`, Phase-5c wish injection.
  - Alternatively, re-express them as ErrorSignal sources.
  - Keeping them all leaves four ways to rewire a neuron.
- **D3.** Default mix `ga_directed_rate` for the first arm (proposed 0.5), and whether `anchor_bits = 0` is a required
  control arm. It mirrors the graft's `anchored_random` and isolates the anchor lesson.
- **D4.** CV-selection optimism (§5): accept the cut-E precedent, or require a proposal fold excluded from that
  generation's fitness if the probe shows CV Δ > 2× judge Δ. Experiment-design should rule.
- **D5.** v2 wider directed neurons (`ga_directed_width`, mixed width > 64 under ABI 32): the IDS-86 80 → 120b gain
  says yes eventually. It is not in v1.
- **D6.** Controller target/gradient mapping for the delta-thermometer output (needs a training-algorithms pass), and
  timing: after CTRL-99, because of the ABI-74 assert in the queue.
- **D7.** Graft sequencing: build graft v1 first (evidence-matched, about 4 days) and re-express it on this operator
  later, or skip straight to directed? Both are about 4 days to their first read.
