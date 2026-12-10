# WNN-11 — Feature-specialised neurons: architecture design

**Status: FROZEN (Luiz 09/12/2026 ~17:40 EST: "go ahead, freeze both"; the W11Q arms in section 13 as flown, after C144Q and
C144B, controller ABI 88).** Was: DRAFT for Luiz (09/12/2026). Plane: WNN-11.
Companion: `docs/wnn11_connectivity_diagnostic.md` (09/12/2026), which reports bits-per-feature and address usage of
the TRPL2H5OTB10 / n512 winners. Its findings are folded in below and summarised in section 1b.

## 1. Concept

Biological neurons are not uniformly wired. Cortex gives the most important inputs more territory (cortical
magnification), dendrites group synapses carrying related signals (synaptic clustering), and each neuron covers a
coherent receptive field. WNN-11 transfers this to the connectivity map, which is the learning mechanism of a RAM
WNN (CLAUDE.md, "How RAM WNNs actually learn"). When a neuron connects to a feature it takes a per-feature **minimum
quantum** `q_f` of that feature's encoded bits, enough to resolve it usefully. It then adds the next feature, chosen by
**correlation** with the features it already holds (specialists) or freely (generalists), until it reaches **at
least** the configured width. The configured bits become a minimum and the actual width varies per neuron. Important
features have larger quanta, so the neurons that hold them are wider. The case that motivates it: 76-100 % of the
T=3.5 tracking crashes are altitude-dominated, and adding global capacity did not help (CTRL-137/138 not adopted).

**Why quanta: address density on a thermometer.** A neuron holding `x` bits of one thermometer feature can see only
`x+1` of the `2^x` addresses those bits span, because the bits are monotone. A one-hot categorical behaves the same
way (at most one bit is hot). A neuron's set of reachable addresses is therefore bounded by `prod_f (c_f + 1)`, where
`c_f` is the number of bits it holds on feature unit f, and not by `2^w`:

- 24 bits spread over 24 features at 1 bit each: reachable <= 2^24 (sign-like coarse codes, maximal fragmentation)
- 24 bits as 4 features x 6 bits: reachable <= 7^4 = 2,401 (resolved, generalising, dense)

So quanta buy resolution on each feature and density of addresses at the same nominal width. That is also why a
wider neuron here costs much less memory than a wider uniform neuron (section 7).

## 1b. What the diagnostic established (it shapes this design)

- **Nothing optimises the wiring today.** The recipes run `--skip-stages connections,bits,memory`. Grid candidates
  are fresh random genomes (`controller_grid_search.py::_make_variant`), and NEURONS only resizes the layer. Every one
  of the 1,968 neurons has exactly 20 in-bank + 4 cross bits (floor(0.2 x 24)). The wiring is the `spread` sampler
  plus the RF projection, selected only as best-of-~55 whole random genomes.
- **No magnification.** A neuron touches ~11.6 features at a mean of 2.06 bits per (neuron, feature): T bank 10.6
  features at ~2.9 b, p/q ~14.5 at ~1.9 b, r ~6.9 at ~6.7 b. The T bank spreads its bits evenly over its 7 vertical
  features (vz, vz_o, coll_cmd, ar_y, ar_x, acc_z, alt_err at ~11-12.5 % each), so altitude gets no extra share.
- **The sparsity is joint, not marginal.** Median reachable 2^17.1; written/reachable ~6e-3 (T), ~1e-3 (p, q), 0.10
  (r); median ~700 TRUE addresses per neuron. Each per-feature threshold ladder is 90-97 % used, but correlated
  features co-occur in far fewer combinations than the product. This supports concentrating a neuron's bits on fewer,
  correlated features: it is the mechanism this design proposes.
- **Elite co-occurrence is chance today** (all lifts 1.00 +/- 0.05), so it cannot be a correlation source (section 3).
- BINARY memory (TRUE-only cells). n512 per-neuron fill equals n256 fill, so more neurons only add copies of the same
  sparsity.

Consequences, applied below: (1) the correlation table needs its own sources: a physics/domain table first, a
trace-correlation tool second, and elite co-occurrence only from future runs that search connections. (2) The
experiment must decide whether FSN acts at sampling only or whether a quanta-aware connectivity search is turned
back on (section 10, open questions 2-3). Defaults: quantum 2 (today's mean, so a generalist looks like today's
neuron) and 5 for the altitude units.

## 2. What exists and what we build on

| Asset | Where | Role in WNN-11 |
|---|---|---|
| IDS family receptive fields | `core/receptive_fields.rs` (ram_core), `pyapi/receptive_fields_api.rs`, `connectivity/receptive_fields.py`, `ids/feature_families*` | Pattern to copy: a domain-blind bit->group map, one idempotent re-projection at one site (`neighbor_search::mutate_genome`), no RNG when off |
| Controller axis receptive fields | `controller/receptive_fields.rs`, `arch_ops.rs`, `recurrent_genome.py::_project_receptive_fields` | Counter-RNG projection after every operator; returns the changed neurons, whose cells must go |
| Per-neuron widths (IDS) | `ClusterGenome.bits_per_neuron` + unpadded flat connections; `physical_genome.rs`; `mixed_width_wide_tests.rs` | **IDS already supports variable per-neuron width end to end.** A mixed cluster becomes one ConfigGroup at the cluster's max width, prefix-padded with `-1` (`reorganize_connections_for_gpu`) |
| Pad-aware address definition | `core/neuron_memory.rs::address_over` + `core/shaders/common.metal::wnn_compute_address_u64` | Handles a leading `-1` pad: up to 64 bits it reads as 0 (leading zeros, the same name as the neuron's own tuple), above 64 bits it is stripped before the width-seeded hash. This is the convention to reuse |
| Counter RNG | `core/counter_rng.rs` | The controller's draw contract (coordinates, order-free) |
| Controller fixed width | `WnnController.output_bits_per_neuron` (scalar), `gpu_dims()`, `obpn` in `controller_rollout.metal`, `n*obpn` indexing in `controller.rs` (68 refs), `controller_training.rs` (55), `dagger_train.rs`, `bptt_walk_cpu.rs`, `genome_cells.rs`, `imitation_probe.rs` | The only substrate that needs real runtime work |
| Controller genome | `RecurrentArchGenome.output_sampled: list[list[int]]` (per-neuron suffix lists; uniform width by a 25/05 design decision, "zero accelerator changes") | Already per-neuron in Python; WNN-11 lifts the uniform-width decision |

Two pad hazards found in the survey. They are fixed in phase 2:
- `controller_rollout.metal::out_neuron_addr`, non-full-window branch: `cu = (uint)c` for `c = -1` fails
  `cu < frame_bits`, so the code takes the fire-bit branch and reads `new_state[0xFFFFFFFF - frame_bits]`. That is an
  out-of-bounds read. (The full-window branch is safe, because `cu < sensor_total` is false.)
- `controller_training.rs::projected_address`: `input_bits[conn[k] as usize]` with `-1` panics in debug and reads
  garbage in release. This is the same class of bug that `address_over` fixed for the worker on 12/10/2026.

## 3. Data model (ram_core, domain-blind)

New module directory `core/feature_specialisation/`, one type per file. Domain tables are built host-side and arrive
as flat arrays, the same pattern as `ReceptiveFields::bit_family`.

**`FeatureMap`** (`feature_map.rs`): `unit_of_bit: Vec<u32>` (encoded bit -> feature unit), `unit_bits: Vec<Vec<i64>>`
(bits of each unit in **level order**, low threshold to high), `quantum: Vec<u8>` (`q_f >= 1`, `<= unit size`) and
`weight: Vec<f32>` (anchor-draw prior). A *unit* is one independently encoded thermometer or one-hot block:
- controller: one (feature, frame) pair, so with the K-frame window an altitude row at t and at t-1 are separate
  units, strongly correlated. Outer twins (OT rows) are their own units. The forced full-state prefix is **not** in
  the map: it stays exempt and is rebuilt canonically.
- IDS: one dataset feature, from `ThermometerEncoder.feature_bit_ranges()` (the is_invalid flag bit belongs to its
  feature, as in `feature_families.py`). Binary features have q=1.

**`CorrelationTable`** (`correlation_table.rs`): a dense `U x U` table of `f32` in [0,1] (U is about 40-400, so a few
hundred KB at most), with the symmetric diagonal ignored. It is built host-side as `C = a*domain + (1-a)*measured`,
normalised per row:
1. **domain/physics table (primary):** controller entries come from `feature_layout.py` (axis families = the CTRL-45
   masks) plus explicit physics couplings, for example `z_err <-> vz <-> alt_integral <-> thrust-axis twins`, and
   same-feature/other-frame = high. IDS entries come from `ids/feature_families/v2` (same family = 1).
2. **trace correlation (secondary, measured):** feature-feature dependence measured on recorded feature traces:
   controller DAgger/rollout records (elite-rolled, all-in + track regimes); IDS train-fold rows only, never
   val/test, so no leak. The statistic is |Spearman| on the raw feature values, plus optionally the normalised
   mutual information of the thermometer codes (which is the joint-sparsity quantity the diagnostic measured). It
   lives in Rust as `ram_core::feature_trace_dependence(values: &[f32], n_rows, n_units) -> Vec<f32>`, rayon over
   pairs, exposed on both wheels. A script orchestrates record loading and writes a versioned JSON next to the domain
   table. This is **not** the closed offline probe: that probe used a per-neuron predictability proxy to *rank whole
   layouts by closed-loop fitness* (rho 0.29-0.33, `project_offline_connectivity_probe_closed`). Here the data only
   sets a *prior* over which features share a neuron, and the GA and the closed-loop scorer still judge. It stays
   secondary to the physics table, which encodes causal couplings that the data can mask (for example a feature that
   a good controller holds near-constant).
3. **elite co-occurrence (future only):** lift of feature pairs inside the neurons of elite genomes, counted by
   `ram_core::feature_cooccurrence(bits_per_neuron, connections, unit_of_bit)`. It is valid only for runs that
   actually search connections. The diagnostic shows today's winners give chance-level lifts, so this source is
   unavailable until an FSN or connections-stage lineage exists. The source enum and the tool ship in P1 so the
   loop can close later.

**`SpecialisationSpec`** (`specialisation_spec.rs`), a typed struct whose Python twin is a frozen dataclass:
```
min_bits: u16            // the configured width, now a FLOOR (--grid-bits / IDS bits)
max_bits: u16            // hard cap (controller <= 32: MCU uint32 keys, section 7)
specialist_fraction: f32 // 0.7 default; the rest are generalists
corr_floor: f32          // a specialist only adds features with C >= floor (else falls back to best available)
level_spread: LevelSpread // Stratified (default) | Random — which thermometer levels a quantum takes
```
**Generalist rule (Luiz decision 2):** takes every feature at its minimum quantum, ignores C, and draws the next
feature uniformly (by `weight`) over the allowed units.

## 4. Genome representation for variable width

| Option | Layout | Metal | Memory | Verdict |
|---|---|---|---|---|
| **A. Pad to max with leading `-1`** | stride = `max_bits`, own tuple right-aligned | unchanged indexing `n*obpn`; pads read 0 = leading zeros, so the name is unchanged for <= 64 b | wastes `max-mean` slots of int32 per neuron (32 vs ~26: ~250 x 6 x 4 B, negligible) | **CHOSEN.** This is the IDS coalescing convention already in ram_core, so there is no second mechanism |
| B. CSR (offsets + widths) | exact | every kernel and CPU site moves to `offsets[n]`, a much larger ABI and parity surface | exact | Rejected for the controller: more churn for no measurable gain at this size. The flat IDS *genome* is already CSR-like and stays so; only its GPU groups pad |

The canonical representation is the same in both substrates: an unpadded per-neuron list plus a width vector
(`bits_per_neuron` in IDS; `len(output_sampled[j]) + prefix` in the controller). Padding happens only at the
runtime boundary:
- **IDS:** no change. `reorganize_connections_for_gpu` already pads mixed clusters.
- **Controller:** `WnnController` keeps `output_bits_per_neuron` as the **stride** (= `spec.max_bits`, uniform
  across a population, so `gpu_dims()` stays population-uniform) and adds `output_widths: Vec<u8>`. Python's
  `to_connections()` right-aligns each suffix after `stride - width` leading `-1`s. The `-1` pads go **before** the
  forced prefix, so pads stay leading.

## 5. Sampler and operators (ram_core)

**RNG adapter.** The two substrates draw differently (IDS uses `impl Rng`; the controller uses counter coordinates).
A tiny `Draw` trait in `feature_specialisation/draw.rs` (`below(n) -> usize`) has two adapters: `RngDraw<R: Rng>`
and `CounterDraw { seed, generation, genome, layer, index, sub }`, which advances `sub` per draw. The sampler and the
projection are written once against `Draw`.

**`SpecialistSampler::fresh_neuron(role, allowed, draw) -> Vec<i64>`** (`specialist_sampler.rs`):
1. anchor = a draw over the allowed units, weighted by `weight` (default: unit share of encoded bits, as RF does)
2. take `q_anchor` bits of the anchor's levels (Stratified: evenly spaced levels with a random phase, which gives
   the most useful resolution per bit; Random: a uniform subset)
3. while width < min_bits: the next unit is drawn by weight `max_{h in held} C[h][u]` among units with C >= floor
   (specialist) or uniformly (generalist), restricted to units whose quantum still fits under `max_bits`. Take
   `q_u` bits. Stop when nothing fits. The config is validated up front so that `min_bits` is reachable.
4. The role is a Bernoulli draw with p = `specialist_fraction` at the neuron's coordinate.

**`QuantaProjection::project(widths, connections, allowed, draw) -> (widths', conns', changed)`**
(`quanta_projection.rs`): the single idempotent repair, the `ReceptiveFields::project` pattern. Per neuron:
(a) each held unit below its quantum is topped up if the cap allows, otherwise its bits are dropped; (b) widths
below `min_bits` are extended by the neuron's own role recipe; (c) widths above `max_bits` lose whole units, the
least-held first. A satisfied neuron draws nothing. **The role is derived, not stored** (the RF "held family"
trick): a neuron is a specialist iff every held unit has C >= floor to its anchor (the unit with the most bits). It
therefore survives whole-neuron crossover and needs no genome field.

**Operators** (each ends in `project`, at the single sites that exist today):

| Operator | FSN behaviour |
|---|---|
| init / neurogenesis | `fresh_neuron` with a role draw |
| connections mutate | unit-level moves replace the +/-2 index drift, which crosses feature boundaries: (i) re-level, i.e. move one bit to another level of the same unit (quantum kept); (ii) swap a whole unit for another by the role recipe |
| bits mutate | +/- one step: deepen a held unit by 1 bit, add a unit (full quantum), or drop a unit / shallow a unit above its quantum. The width varies inside [min, max] |
| crossover | whole-neuron crossover already preserves quanta; per-connection crossover (IDS uniform) is repaired by `project` |
| genesis / Lamarckian | IDS: genesis output re-projected (the ABI-27 site in `ids_cache_api.rs`). Controller: neurons in `changed` lose their cells (the existing RF contract); `genome_cells` filters by **per-neuron** `1 << width`, not the layer width |

**Composition with receptive fields: layer on top, with one projection site.** The RF family (controller output
bank family / IDS held family) becomes the `allowed` input of FSN: specialists anchor and grow inside the family, and
generalists may use the RF cross budget, counted in bits. When FSN is on, the standalone RF projection is **not** run
separately, because it redraws single bits and would break quanta. FSN enforces both constraints in one pass. With
FSN off, RF runs exactly as today. This is not a second implementation of RF: FSN consumes RF's family data as a
constraint.

## 6. Runtime changes per crate

**ram_core (both wheels rebuild):** the new `feature_specialisation/` module (host-side only, so there is no GPU
twin), the `feature_cooccurrence` metric, and an `address_over` audit (already pad-aware). Tests: idempotence,
quanta invariant after every operator, role derivation stable under crossover, init fraction within binomial tolerance,
off = zero draws, counter-draw determinism across thread counts.

**ram_controller (ABI 86 -> 87):**
- `WnnController`: `output_widths`, validation (`width <= stride`, pads only leading, `max <= 32`); `stride` = `obpn`.
- Fix the pad hazards: `out_neuron_addr` gets `if (c < 0) { push(false); continue; }` in **both** branches, and the
  state-layer twin gets the same; `controller_training::projected_address` routes through `address_over` (one
  definition). Audit every `compute_address_sparse(.., obpn)` and every `n*obpn`: stride indexing stays valid; any
  `1 << obpn` address-space use moves to the per-neuron width. That includes `diag_output_addresses`,
  `reachable_topk_for_neuron` (the beam trainer decodes address bits: it decodes the own-width suffix), the
  `controller_split` "wished bits", and `bptt_walk_cpu/gpu`.
- `arch_ops.rs`: new PyO3 entry points `arch_fsn_fresh_neuron` and `arch_fsn_project` (counter draws, index base
  0x5000, disjoint from RF's 0x4000).
- **Parity (all in `cargo test -p ram_controller --lib --no-default-features`):** (1) CPU vs GPU rollout and score
  on a mixed-width population; (2) **pad invariance**: a genome whose neurons are padded to stride 32 scores and
  trains bit-identically to the same neurons at uniform width w, per width group (the `mixed_width_wide_tests`
  argument, ported); (3) flag-off pins in a `wnn11_flag_off_pins.rs` (stride = width, no pads, golden rollouts
  unchanged).

**ram_accelerator worker (ABI 34 -> 35):** the runtime is unchanged (mixed widths already supported). FSN is wired
next to RF in `MutationConfig` (`neighbor_search::mutate_genome` single site; it replaces the RF call when on), in
`adaptation.rs` and in the genesis pyapi args. GOLDEN_SEARCH / GOLDEN_OPERATORS stay bit-identical with FSN off. One
new test checks dense/sparse group mixing when one cluster spans 10 b and 20 b neurons (one sparse group at the max
width).

**Deploy order:** (1) ram_core plus the controller wheel, `maturin develop --release -m controller/Cargo.toml`,
which is swap-free but **never while a chain is armed**; stage the Python with the wheel. (2) Worker wheel: `maturin
build --release` only, then `scripts/worker_swap.py` at worker-idle. Because ram_core changes, the worker wheel must
be rebuilt before the next worker swap even if IDS FSN is not used yet (ABI assert).

## 7. Flash and memory accounting

- **Per-neuron key bound:** TRUE keys <= min(visited addresses, `prod_u (c_u+1)`). The `log2 prod` ("reachable
  bits") is computed host-side per neuron and logged per genome (mean/max) alongside the width. Measured baseline
  (diagnostic): median reachable 2^17.1 and ~700 TRUE keys per neuron, with written/reachable at 1e-3 to 6e-3 outside
  the r bank. Concentrating bits on fewer, correlated units lowers the reachable bound (for example 4 units x 6 b =
  2^11.2), and correlated units fill an even smaller joint subset. Wider FSN neurons should therefore hold a similar
  or smaller key count than b24 random neurons. The r bank already looks like this today (6.9 features at 6.7 b,
  2^12.7 reachable, W/R 0.10). This remains a prediction for the arm to confirm: the h743 key column decides it.
- **H743 2 MB internal flash stays the hard headline gate** (chip_selection.md, 06/09 rule, 19/09 two tiers). The
  controls are: (a) `max_bits <= 32`, which is required anyway, because the MCU exporter ships `uint32` keys;
  (b) the post-hoc `count_true_keys.py` stays the gate of record. (c) An optional in-search guard
  `--fsn-max-reachable-bits R` caps `sum_u log2(c_u+1)` per neuron. It is cheap and deterministic, and is off by
  default until the diagnostic shows whether it is needed.
- **MCU export:** `export_controller_c.py` emits a `uint8 width[N]` table and the unpadded connectivity (CSR on the
  MCU, where no SIMD lockstep argument applies). The C address loop runs to `width[n]`. Cost: +N bytes. The
  exporter-equivalence test (C harness vs Rust step) gains a mixed-width case.
- **Host RAM:** pads add at most 4 B x (max-min) per neuron per genome; this is negligible against the cells.

## 8. Flags and params (typed, flag-off = today)

One Python dataclass `FeatureSpecialisation` (`wnn/ram/strategies/connectivity/feature_specialisation.py`,
domain-blind, next to `receptive_fields.py`) holds `spec`, `feature_map` and `corr`, with `rust_args()` returning
typed lists. The domain builders are `wnn/control/feature_quanta.py` (from `feature_layout.py`) and
`wnn/ids/feature_quanta.py` with versioned `feature_quanta/v1/<dataset>.json` (the same versioning as families, so the
cache re-keys).

| Controller CLI (phased_ga) | IDS flow param (`KNOWN_PARAMS`) | Meaning |
|---|---|---|
| `--feature-specialisation off\|on` (off) | `ids_feature_specialisation` ("off") | master switch; off = no draw, no pads |
| `--grid-bits` (unchanged) | `bits` / grid (unchanged) | becomes `min_bits` when on |
| `--fs-max-bits 32` | `ids_fs_max_bits` | width cap |
| `--fs-specialist-fraction 0.7` | `ids_fs_specialist_fraction` | specialist share |
| `--fs-quanta default=2,alt=5,...` (names from feature_layout) | `ids_fs_quanta_version` ("v1") | per-unit quanta |
| `--fs-corr domain\|mix:<a>:<trace.json>` (elite only once a searched lineage exists) | `ids_fs_corr` | correlation source |
| `--fs-corr-floor 0.3` | `ids_fs_corr_floor` | specialist floor |

Full-stack path, IDS: dashboard `IDSConfigSection.svelte` (inputs, 1rem) -> `POST /api/flows` params -> `params.py`
`KNOWN_PARAMS` (+ comment block, as for `ids_receptive_fields`) -> worker builds `FeatureSpecialisation` -> pyapi
`fs_*` typed args -> `MutationConfig.feature_specialisation: Option<Arc<..>>` -> `FlowInfoCards.svelte` display.
Controller: CLI -> `RecurrentArchConfig.feature_specialisation` -> `_accel` facade -> `ram_controller` -> registry arm
flags (TOML `replace`/`add`) -> marker records `fs_*` and the mean/max width and reachable bits.

**Flag-off identity tests:** Rust golden pins (both crates); Python operator determinism (a seeded population with FSN
off equals HEAD); controller lineage `--gate` (an ABI move inside a lineage reproduces the parent ABI's tree); IDS
GOLDEN_SEARCH unchanged.

## 9. Phased plan (smallest shippable first; each phase has a gate)

| Phase | Scope | Gate |
|---|---|---|
| P0 | DONE: diagnostic (`wnn11_connectivity_diagnostic.md`, 09/12) | Defaults: q=2 (today's mean), altitude q=5, cap 32; R guard off |
| P1 | ram_core `feature_specialisation/` + Draw adapters + `feature_trace_dependence` + `feature_cooccurrence`. Controller physics table (`feature_quanta.py`, reviewed by flight-dynamics). Host-side only | cargo tests (section 6); flag-off zero draws; table review |
| P1b | Trace tool: `scripts/wnn11_trace_dependence.py` over DAgger records of OTB10 s1-s3 -> `feature_quanta/trace_v1.json` | table sanity: same-feature/other-frame and physics pairs rank high |
| P2 | Controller runtime variable width: `output_widths`, stride, the two pad-hazard fixes, per-neuron cell filter. ABI 87 | CPU/GPU mixed-width parity, pad invariance, flag-off pins, `--gate` determinism vs ABI 86 |
| P3 | Controller Python + CLI + `feature_quanta.py` + exporter/count_true_keys width-aware + marker fields | smoke = plumbing only; MCU exporter equivalence (mixed width); `--dry-run` of the arm |
| P4 | Controller experiment (below) | Luiz reads the standard table |
| P5 | IDS: MutationConfig/genesis wiring, params, dashboard, `ids/feature_quanta/v1`. Worker ABI 35, swap at idle | GOLDEN pins; dashboard shows the params; plumbing smoke flow |
| P6 | IDS A/B on unswr vs the GW base, n=3 then n=5 if ambiguous | ids-tables readout |

P1 alone can fly "fixed width" (min = max), quanta and correlation wiring only, if Luiz wants the wiring effect
separated from the width effect (open question 3).

## 10. Experiment plan (controller first)

The diagnostic shows today's recipe searches no wiring. FSN therefore has two possible roles, and they must be kept
apart, because enabling the connections stage is itself a lever:

| Arm | Flags vs TRPL2H5OTB10 | Hypothesis |
|---|---|---|
| `otb10fs` | `--feature-specialisation on --fs-max-bits 32 --fs-specialist-fraction 0.7 --fs-quanta default=2,<alt units>=5 --fs-corr domain` (`--grid-bits 24` = floor); stages unchanged | A better *prior* alone (quantised, correlated, altitude-magnified neurons, selected as best-of-~55 like today) cuts altitude-dominated T=3.5 crashes, without losing hold/steady and staying in 2 MB |
| `otb10fsc` | `otb10fs` + connections and bits stages enabled (quanta-aware operators, section 5) | Searching wiring and width *within* the quanta constraint adds on top of the prior |
| `otb10c` (control) | connections and bits stages enabled, FSN off | Isolates the stage effect: without it a win of `otb10fsc` cannot be credited to FSN |

- Order of flight: `otb10fs` first. It needs no stage change and answers the core question at today's cost. Then
  `otb10fsc` + `otb10c` as a pair (open question 2). Each arm is n=3, paired against TRPL2H5OTB10 s1-s3,
  seed-major, interleaved. `experiments/controller/wnn11.toml`, lineage mode `gate` (ABI 87). The connections-stage
  arms cost several times the search time of OTB10 (a connections GA instead of grid + neurons only); this is priced
  in the TOML `est_hours` before launch.
- Scoring: all-in 10 s mocap + figure-8 track T=15/5.5/3.5, the standard ctrl-seed-table with the MPCOF eq-info row,
  plus added columns (never replacing): `track_fail` altitude-dominated share, h743 keys, mean/max width, reachable
  bits, and the per-bank feature spread as in the diagnostic (did altitude get magnified?).
- ADOPT is decided as usual: consistently better in the expected direction on the whole vector (T=3.5 success up,
  alt-dominated share down, hold not worse), with flash in tier 1.
- `otb10fsc` produces the first lineage whose elite co-occurrence means something, which is the input for a later
  `--fs-corr mix:` table.
- IDS later (P6), on unswr. The IDS GA already searches connections and bits, so there FSN changes the operators and
  the prior, and no stage needs enabling.

## 11. Rejected alternatives

- CSR runtime layout for the controller: correct but larger ABI and parity churn; pads already exist in ram_core.
- Storing the role per neuron in the genome: an extra field every operator must carry; derived role is stable.
- Running RF and FSN as two sequential projections: RF's single-bit redraw breaks quanta; one combined pass instead.
- Data-correlation matrix as the primary source: the data cannot see causal couplings a good controller hides, and
  the offline probe lesson (rho ~0.3) warns against letting a data proxy drive wiring. It is kept as a secondary prior only.
- Elite co-occurrence from today's winners: chance-level (lift 1.00 +/- 0.05), because their wiring was never searched.
- A controller-only implementation in `controller/`: violates "shared logic in ram_core"; IDS needs the same mechanism.
- A new neuron type: not needed. This is a constraint on the connectivity map plus per-neuron width over the existing
  `Memory`/sparse layers, so no new RAM object is introduced.

## 12. Open questions for Luiz

1. **Specialist fraction: sampled or locked?** The design samples it at init and neurogenesis and logs the realised
   share each generation, so selection may drift it (informative). The alternative is to have the projection
   re-assign roles to hold the fraction exactly.
2. **Search the wiring?** Today nothing optimises connectivity. Is it OK to fly `otb10fs` (prior only) first and the
   `otb10fsc` + `otb10c` pair second? Or go straight to the pair, accepting the higher search cost?
3. **Fixed-width arm?** A min = max = 24 FSN arm would separate the quanta/correlation effect from the variable-width
   effect (+3 runs). Recommendation: skip it unless `otb10fs` wins and the reason has to be attributed.
4. **Altitude quanta:** q=5 of bpf 10 for the altitude units (alt_err, vz, vz_o, acc_z, alt integral, coll_cmd?),
   default 2, cap 32. Which units count as "altitude" should be confirmed (flight-dynamics review in P1).
5. **Correlation source for arm 1:** physics/domain table only (recommended, cleanest), or `mix` with the DAgger trace
   table from P1b?

## 13. Arms as flown (W11Q, experiments/controller/wnn11.toml; frozen 09/12/2026)

Parent TRPL2H5OTB10 (`l2bnmp_mocap_trpl2h5otb10`), n=3 seed-major s1..s3, paired by seed vs TRPL2H5OTB10 sN, whole
vector (hold all-in 10 s + mocap, figure-8 tracking at T = 15 / 5.5 / 3.5). Controller ABI 88 behind the determinism gate
(flag off reproduces OTB10 s1 on ABI 86). Order: (1) width floor 12, (2) DeepenFirst, (3) Spill. Each arm adds, verbatim:

1. `otb10fsm12`: `--feature-specialisation on` `--fs-max-bits 32` `--fs-specialist-fraction 0.7` `--fs-quanta experiments/controller/wnn11/quanta_v1.json` `--fs-correlation p1b_nmi_v1` `--fs-min-bits 12` `--fs-spill spill`
2. `otb10fsdf`: `--feature-specialisation on` `--fs-max-bits 32` `--fs-specialist-fraction 0.7` `--fs-quanta experiments/controller/wnn11/quanta_v1.json` `--fs-correlation p1b_nmi_v1` `--fs-spill deepen_first`
3. `otb10fs`: `--feature-specialisation on` `--fs-max-bits 32` `--fs-specialist-fraction 0.7` `--fs-quanta experiments/controller/wnn11/quanta_v1.json` `--fs-correlation p1b_nmi_v1` `--fs-spill spill`

Hypothesis (all three): a better wiring PRIOR (quantised, correlated, specialist neurons) cuts the altitude-dominated
T=3.5 track-fails without losing hold / steady, inside the 2 MB H743 budget. Adopt rule: Luiz reads the whole vector.
