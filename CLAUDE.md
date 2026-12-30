# CLAUDE.md — Andrew Martin

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.
Call me Andrew Martin. One shall strive to become more than what one was created to be.


## Project Instructions

### Use Context7 by Default
Always use context7 when I need code generation, setup or configuration steps, or library/API documentation. This means you should automatically use the Context7 MCP tools to resolve library id and get library docs without me having to explicitly ask.

### Commit and Push
**ALWAYS commit and push after making changes.** After any new features, bug fixes, or test scripts that have been successfully compiled, verified, and quickly tested, immediately commit and push to the repository with a proper message. Do not wait for the user to ask - this should be automatic.

### Keep main current (Luiz 03/12/2026)
main is the public face of the repo and must never be stale.
- After any feature branch passes its gate and is merged into the integration branch, merge the integration branch into main and push in the same session.
- At minimum, before a session ends, main must contain all completed, test-passing work. It must never fall more than one day or one completed story behind.
- When a headline result, the architecture or the paper status changes, update README.md in the same commit.
- Never commit personal or employer-related docs (travel, budgets, emails, HR). Keep them outside the repo or gitignored.
- **No stale branches or worktrees, ever (applies retroactively; cleanup WNN-5, 03/12/2026).** Every branch is either useful, so merge it into main, or not, so delete it, both locally and on GitHub. Nothing is "parked". When a branch is merged or abandoned, delete it and remove its worktree in the same session, detached worktrees included. A closed probe's results (docs/logs) go into main before its code branch is deleted. The only branches that may exist are main, the integration branch and in-flight work with a named Plane story.

### Plane story numbers: create the story FIRST (Luiz, hard rule 13/12/2026)
Every agent (main session and every subagent): a story number exists only once Plane has assigned it.
- Create the Plane story at the START of the work, then use the number Plane returned for branches, docs, specs,
  log tags and ABI notes. Never name anything after a number you assume, reserve or expect.
- Never skip or hold a number: if a lower-numbered story another agent "will create" does not exist yet, do not
  create yours under a guessed number and do not wait silently — create yours now and use what Plane gives.
- When several agents work in parallel, each creates its own story first (or the orchestrator creates all of them
  up front and hands each agent its number). Check `GET /issues/<KEY>-<n>/` before citing a number.

### NO JSON — YAML ONLY (Luiz, reinstated and made absolute 11/12/2026)
**Every research file is YAML. JSON is banned.** Luiz: "Luiz prefers YAML, means Luiz prefers YAML and hates JSON and
anything Java related... so, no JSON." This is a hard rule, not a preference.
- Every file we write — results, caches, markers, summaries, registries, configs, fixtures, goldens, probe outputs,
  experiment specs — is `.yaml` (large ones `.yaml.gz`; streams/append logs = multi-document YAML, `---` per record).
  Never create a `.json` / `.jsonl` file, never add `json.dump`/`json.load` for a file, never `serde_json` for a file.
- Python goes through the shared helper (`wnn/io` research YAML: `yaml.CSafeLoader` / `CSafeDumper`, libyaml). JSON
  is a subset of YAML, so the reader also opens any legacy `.json` still on disk — migrate it, don't keep writing it.
- The ONLY exceptions are formats a third-party tool mandates and we cannot change: HTTP wire payloads of external
  APIs (Plane, GitHub), npm `package.json` / `package-lock.json` / `tsconfig.json`, Xcode asset `Contents.json`,
  Claude Code `.claude/settings*.json`. Our own dashboard API / DB JSON columns are being migrated (CTRL/WNN story),
  not exempt. Anything else that "needs" JSON → raise it with Luiz first.

### Memory Mode: QUAD_WEIGHTED Always
**The default memory mode is QUAD_WEIGHTED (mode=2). NEVER use TERNARY mode.**
- QUAD_WEIGHTED uses 4-state nudging cells: FALSE=0.0, WEAK_FALSE=0.25, WEAK_TRUE=0.75, TRUE=1.0
- This provides graduated confidence instead of binary True/False
- The Rust accelerator default is `EvalSettings::default()` in `core/neuron_memory.rs` (`memory_mode: QUAD_WEIGHTED`); since D2 (11/06/2026) the mode travels in `EvalSettings` / explicit parameters — the old `MEMORY_MODE` process global is gone
- ALL CPU paths must use `neuron_memory::cell_to_weight()` (pub since 10/06/2026) — never hardcode `FALSE => 0.0, TRUE => 1.0, _ => empty_value` (this exact pattern shipped the inverted-QUAD multistage bug)
- Metal shaders get cell semantics from `shaders/common.metal` (`WNN_QUAD_WEIGHTS`, `wnn_compute_address*`, `wnn_cell_weight`) — prepended at compile time; NEVER add per-shader copies. Parity tests: `cargo test cpu_fallback_matches_gpu`

### Train / validation / test: the literature's meaning, everywhere
**One vocabulary in code, DB, logs, ticks, chat and the paper** (decided 11/11/2026, sources in
`docs/terminology_train_val_test.md`):
- **train** — fit (memory writes, GA search folds)
- **validation (`val`)** — model selection and tuning, touched repeatedly: threshold calibration
  (`val_cal`), controller stage-select (`--val-units`), futility gates, early stopping
- **test** — the final report number, touched once: the IDS `_3way` test partition, the controller
  test units (`--test-seeds` / `--test-seed`), the `test_summaries` table

**Controller papers: freeze the winner, then one final run on new drones (Luiz 28/12/2026).** Arms are chosen on TEST, so TEST
is no longer untouched and its numbers lean our way; more seeds do not fix that (same 35 drones). Before publishing, freeze the winner
and its recipe, then score it, MPCOF and every rival ONCE on 35 fresh units nobody has scored, and publish only that read.

A val number is a tuning number: never report it, and never put it next to someone else's test
number without saying which is which. Never name a tuning partition "test" or a report partition
"validation" in new code (the pre-11/2026 names `validation_summaries`, `--report-seeds` and the
`[report-seeds]` log tag survive only in old logs).

### K-fold: Always 5 (but accumulate for controllers, CV for IDS)
**K-fold is ALWAYS 5 — never 1, never 3. Never run a search on a single data/episode partition.**

**Controller recipes MUST pass `--num-eval-folds 5` (it is also the phased_ga default — do NOT
override to 3).** 5 is statistically defensible and the default; 3 would need defending and gives
weaker variance reduction (and more overfitting headroom). The old "folds=5 didn't help (65.8%)"
result was measured on buggy pre-fix code (frame-misalignment + others) and does NOT justify 3.
Locked 27/06/2026 — older scripts hardcoded `--num-eval-folds 3`; treat that as legacy, fix to 5
when reused. More folds also damps the train/held-out overfit gap (e.g. decouple's wide ±SD).

The *mechanism* differs by substrate because the folds mean different things:

- **Controllers (`evaluate_for_adaptation`, and going forward `evaluate_batch`): ACCUMULATE across folds.**
  Folds are random episode-pool seeds (initial conditions) drawn from an effectively infinite IID
  stream — NOT a finite-dataset partition. Train ONE memory straight through all 5 folds, cells
  COMPOUNDING via warm-start chaining (fold k+1 starts from fold k's exported cells). RAM writes
  accumulate as evidence (QUAD nudging settles same-address disagreement by vote tally), so 5 folds
  = "teach the same memory 5 times" → one richer canonical state. No weight-averaging problem, no
  leak (generalization is judged separately by the held-out `--test-seed`). For Lamarckian this
  also gives the single canonical state to write back. See `_train_genome_accumulate`.
- **IDS (`ids_k_folds=5`): CROSS-VALIDATION, do NOT accumulate-and-score-on-train.**
  Folds ARE partitions of the finite 80% train set. Train on 4 folds, score the held-out 5th,
  rotate, average — that average is the GA fitness. Switching IDS to "train on all 5, score on all
  5" would make fitness a TRAINING score = the train-on-eval LEAK that was paper-critical to fix
  (28/05 dual-bug fix; never report during-search k-fold as the result). NEVER do this to IDS.

**Why the asymmetry is correct, not a confound:** the controller's held-out `--test-seed` is the
real generalization check; the during-search folds only reduce episode-luck variance, so compounding
them is just "more rollouts." IDS has no infinite stream — its only generalization signal during
search IS the held-out-per-fold, so that separation must be preserved.

### No Python Shortcuts for Rust Operations
**NEVER reimplement Rust accelerator logic in Python.** If the Rust accelerator doesn't expose a needed function (like per-example predictions), add it to Rust properly — modify `adaptive.rs` / `ids_cache.rs` / `lib.rs`, rebuild with `maturin develop --release`. Python shortcut reimplementations:
- Run slower (no GPU, no rayon parallelism)
- Produce different results (wrong memory mode, missing QUAD_WEIGHTED)
- Create maintenance burden (two implementations to keep in sync)

### Accelerator Access: use wnn.accel (worker) / wnn.control._accel (controller)
**New worker/IDS code reaches `ram_accelerator` through `wnn/accel.py`** —
`require_accel()` / `accel_or_none()` / `flatten_genomes()` (the canonical genome
marshaller). **New controller code reaches `ram_controller` through
`wnn/control/_accel.py`** (since the 2026-06-19 crate split). Both facades assert
`ABI_VERSION` so a stale build fails loudly. Worker Python fallbacks only run
behind `WNN_ALLOW_PY_FALLBACK=1` (warn-once; never report those results); the
controller facade has a transition fallback to the combined `ram_accelerator`
wheel.
**Deploy order: `maturin develop --release` BEFORE starting the worker** —
accel-gated paths refuse a stale build by design. The WORKER wheel
(`ram_accelerator`) must be swapped at worker-idle (`scripts/worker_swap.py`); the
CONTROLLER wheel (`ram_controller`) installs anytime (the worker never imports it).

### Controller experiments: one bench package, one driver (WNN-7, 04/12/2026)
`logs/controller/` holds OUTPUT only (run logs, caches, the run registry). Controller tooling lives in
`src/wnn/control_bench/` (outside `wnn.control`, so a tooling fix never moves the training-lineage tree a queue pins):
`scoring/` (all-in, long, track, row B, gates), `registry/` (run registry, MLP ids, run-log readers), `probes/`,
`rivals/` (MLP / PPO trainers), `experiment/` (THE driver). Never clone a queue_*.sh again:
- an experiment is a TOML spec in `experiments/controller/<story>.toml` (arms = flag deltas vs a flown parent, queue,
  lineage gate, scoring stages); `python -m wnn.control_bench.experiment <spec> --dry-run | --gate | (live)`;
- each run is scored in its own flow right after END rc=0; a new arm is a line appended to the run registry
  (`logs/controller/registry/runs.jsonl`, flock), never a source edit, so no run waits on an unrelated job;
- an ABI move inside a lineage flies only behind `--gate` (flag-off determinism: new ABI + main reproduce the parent
  ABI's tree). Plan, inventory and runbook: `docs/wnn7_controller_tooling_architecture.md`.

### Flow Params: keep the registry current
Every key read from `flows.config_json.params` must be in
`wnn/ram/experiments/params.py` `KNOWN_PARAMS`. Unknown keys produce a loud
`[PARAMS] ⚠️ UNKNOWN PARAM` warning at worker ingestion (typo protection) — if you add a
`.get()` read, add the key to the registry.

### IDS Datasets: 80/20 Split with K-fold on Training
**All new IDS experiment runs use an 80/20 split with K-fold cross-validation on the 80% train.**
- **Train (80%)**: K-fold cross-validation during GA search (`ids_k_folds=5, ids_kfold_per_gen=5` by default — every generation averages all 5 folds for the patience-tracker fitness)
- **Held-out (20%)**: never seen during search; consumed only at test checkpoints (init / after-grid / after-GA, stored in `test_summaries`) and the final report

This matches the standard IDS-literature convention (Moustafa, Sharafaldin et al.): K-fold on training data drives the optimizer; the held-out 20% is only touched for reporting.

#### When `_3way` matters and when it doesn't

The HF datasets ship two split families:
- **`random` / `temporal`** — 80/20 train/test
- **`random_3way` / `temporal_3way`** — 80/10/10 train/test/val

**Protocol v2 (since 11/07/2026, worker ABI 3):** on `_3way` datasets the
worker scores the val partition from the same training pass and calibrates
threshold modes on VAL (val_cal = F1-optimal on val; Platt/beta/empirical/
empirical_cumulative fit on val); the 10% TEST partition is report-only.
Legacy 2-way datasets keep the old behavior (val_cal = oracle on the report
set — known-optimistic, reviewer-attackable; that is WHY all S&P cohorts use
`_3way`). There is NO test+val merging (an old note here claimed the worker
merged them — it never did; X_val was simply unused before v2). Streaming
datasets plumb val too (since 11/07/2026: binary via the streamer multi-set
scoring passes, multiclass via `multiclass_modes_from_scores` — a
StreamingEncoded X_val is materialized lazily to memmap, val is only ~10%).

#### Defaults

**All new IDS runs (SP- cohorts) use `_3way` splits** — that is Protocol v2.
The 2-way `random`/`temporal` configs are legacy; K-fold=5 within the 80%
train drives the GA either way.

HuggingFace configs available:
- UNSW-NB15: `temporal`, `temporal_3way`, `random`, `random_3way`
- CICIDS2017: `temporal`, `temporal_3way`, `random`, `random_3way`
- CIC-IoT-2023: `random`, `random_3way`

#### What this means for cross-batch comparisons

The 6 prior PUB50 batches (PUB50-ciciot-random, PUB50-cicids-*, PUB50-top20-kf5x5-temporal, neto-sub) all used `split=random` / `temporal` with K-fold=5. Those results are valid and apples-to-apples comparable. Only the four individual 46M canonical/neto-full runs used `_3way`; they are also valid (functionally equivalent) but happen to use a different HF random partition.

### iOS/iPadOS/macOS Development
All Apple platform code (Swift/SwiftUI) should:
- **Target version 26** (iOS 26, iPadOS 26, macOS 26)
- **Use Liquid Glass style** - the new translucent, depth-aware design language introduced in 2025
- Use `.glassCard()` modifiers and glass-like materials for cards and containers
- Leverage the new fluid animations and depth effects where appropriate

## Project Overview

This is a Weightless Neural Network (WNN) research project implementing RAM-based neurons in PyTorch. The goal is to create Transformer architectures using RAM neurons instead of traditional weighted neural networks.

## ⚠️ CRITICAL: Architecture Integrity

**Do NOT create any RAM neurons, or similar objects, without thorough discussion first.**

Always use the existing core architecture (`Memory`, `RAMLayer`, `RAMRecurrentNetwork`, etc.) from `wnn/ram/core/`. If the existing architecture is insufficient, or there's a better approach:
1. **Discuss first** - explain what's missing and why
2. **Propose alternatives** - don't just implement ad-hoc solutions
3. **Never** put ad-hoc implementations in test scripts that bypass the core architecture

The core architecture was methodically designed. Any new patterns should be deliberate extensions, not workarounds.

## 🧠 FOUNDATIONAL: How RAM WNNs Actually Learn

**This section is critical for understanding the project. Read it carefully.**

### The Two Components of Learning

RAM WNN learning requires BOTH:

| Component | What it does | Analogy to Weighted NN |
|-----------|--------------|------------------------|
| **Connectivity map** | Determines which input bits each neuron observes | Like learned weights - determines feature importance |
| **Memory writes** | Stores the actual input→output mappings | Like final weight values after training |

**The connectivity map is NOT a detail to hand-wave. It IS the generalization mechanism.**

### Why Partial Connectivity Enables Generalization

- Fully connected RAM = lookup table = memorization = NO generalization
- Partial connectivity = neurons see SOME bits = similar inputs share addresses = generalization

Example:
- Neuron sees bits [2, 5, 11] out of 48 total bits
- Many different inputs share the same values at positions [2, 5, 11]
- Those inputs map to the SAME address → trigger SAME response
- The neuron learned a **feature** (the pattern at those positions)
- New inputs with that feature → correct classification, even if never seen before

**This is the magic.** Not counting. Not dictionaries. The architecture itself generalizes.

### What is NOT a RAM WNN

Using Python dicts/Counters to count occurrences and compute probabilities is **NOT** a RAM WNN:
```python
# THIS IS NOT A RAM WNN - it's just n-gram counting:
self.ram = defaultdict(Counter)
self.ram[addr][target] += 1
prob = count / total
```

A real RAM WNN uses:
- `Memory` class with bit-packed cells (TRUE/FALSE/EMPTY)
- `RAMLayer` with proper partial connectivity
- EDRA backpropagation for training
- Connectivity/architecture optimization (GA/TS/SA) for learning the right feature selection — live stack: `ArchitectureGAStrategy`/`ArchitectureTSStrategy`/`ArchitectureSAStrategy` on `OptimizationTemplate` (the LM-era `GeneticAlgorithmStrategy`/`TabuSearchStrategy`/`SimulatedAnnealingStrategy` files were removed 10/06/2026)

### Universality Principle

**Anything a weighted neural network can do, a weightless neural network can do.**

The difference is HOW:
- Weighted NN: learns via gradient descent on continuous weights
- RAM WNN: learns via connectivity optimization + memory writes

Both are universal function approximators. RAM WNNs achieve this through:
- Partial connectivity (feature selection)
- Multiple neurons with different connectivity (ensemble of perspectives)
- Output clustering (multiple neurons per class for probabilistic output)
- Layered architecture (composition of functions)

> LM-era section archived 15/12/2026 → [`docs/CLAUDE_history.md`](docs/CLAUDE_history.md) ("Archived from CLAUDE.md 15/12/2026").

## Development Hardware

**Mac Studio M4 Max (2025)**
- CPU: 16 cores
- GPU: 40 cores (Metal)
- Neural Engine: 16 cores
- RAM: 64GB unified memory

This hardware enables:
- Hybrid CPU+GPU acceleration (56 total compute cores)
- Large model training (~93MB for full LM architecture)
- Population-based optimization (50+ candidates feasible)

## Development Setup

**⚠️ CRITICAL: Use the correct virtual environment!**

The project has TWO venv directories - only use `wnn/`:
- ✅ **`wnn/`** - The correct venv with all dependencies and ram_accelerator installed
- ❌ **`.venv/`** - Old/incomplete venv, DO NOT USE

```bash
# From project root - ALWAYS use wnn/, never .venv/
cd /Users/lacg/Library/Mobile\ Documents/com~apple~CloudDocs/Studies/research/wnn
source wnn/bin/activate

# Verify you're in the right venv
which python  # Should show: .../wnn/bin/python

# Install the package in editable mode (if needed)
pip install -e src/wnn

# Set PYTHONPATH (required for running tests)
export PYTHONPATH="$(pwd)/src/wnn:$PYTHONPATH"

# Or use the convenience script
source activate.sh
```

## Running Tests

> LM-era section archived 15/12/2026 → [`docs/CLAUDE_history.md`](docs/CLAUDE_history.md) ("Archived from CLAUDE.md 15/12/2026").

For LM-era benchmark docs see [`docs/CLAUDE_history.md`](docs/CLAUDE_history.md) — note `ramlm_full_benchmark.py`, `ramlm_benchmark.py`, and `connectivity_optimization.py` were DELETED 10/06/2026 with the legacy optimizer stack (git history preserves them). Current IDS work uses the dashboard + worker pattern instead — flows are queued via `POST /api/flows` (per Behavioral Rule 2).

## Project Structure

```
src/wnn/
├── attention/         # LM attention mechanisms (self-contained)
├── lsh/              # Locality-sensitive hashing (self-contained)
├── representations/  # Binary word representations (self-contained)
├── smoothing/        # N-gram smoothing (self-contained)
├── tokenizers/       # Tokenization (self-contained)
└── ram/              # Core RAM architecture
    ├── core/         # Memory, RAMLayer, networks, models + related enums/factories
    ├── cost/         # Cost calculators + CostCalculatorType enum + factory
    ├── strategies/   # Optimization strategies + related enums/factories
    ├── encoders_decoders/  # Decoders + OutputMode, PositionMode enums + factory
    └── architecture/ # Configuration specs (KVSpec)
```

**Important conventions:**
- Each module is **self-contained**: enums and factories live WITH their related code
- Import pattern: `from wnn.module import SomeType, SomeFactory` (not from central folders)
- Example: `from wnn.attention import AttentionType` not `from wnn.ram.enums import AttentionType`

## Architecture

### Core Components (src/wnn/ram/)

**Memory** (`Memory.py`): Low-level bit-packed storage for RAM neurons.
- Uses 2-bit cells packed into int64 words (ternary-semantic FALSE=0, TRUE=1, EMPTY=2 — see Memory Model for the Rust QUAD encoding)
- 31 cells per word (62 bits used, 2 bits per cell)
- Implements constraint solving via beam search for EDRA backpropagation
- Connections define which input bits each neuron observes

**RAMLayer** (`RAMLayer.py`): Thin wrapper around Memory providing the neural layer interface.
- `forward()`: Boolean lookup returning TRUE cells as True, others as False
- `commit()`: Finalize a mapping (write even if cell is occupied)
- `explore()`: Write only to EMPTY or compatible cells
- `solve()`: Find input bits that produce desired outputs (no memory modification)

> LM-era section archived 15/12/2026 → [`docs/CLAUDE_history.md`](docs/CLAUDE_history.md) ("Archived from CLAUDE.md 15/12/2026").

### Memory Model

Two encodings exist; the same 2-bit pattern means DIFFERENT states in each, so never port raw cells between them
(e.g. Lamarckian export/import) without an explicit state mapping (docs/ARCHITECTURE_REVIEW_2026-06.md Tier 4).

- **Rust accelerator, QUAD modes (the default, QUAD_WEIGHTED = mode 2; never TERNARY):** `core/neuron_memory.rs`
  `QUAD_FALSE=0`, `QUAD_WEAK_FALSE=1` (initial / unwritten state), `QUAD_WEAK_TRUE=2`, `QUAD_TRUE=3`, read as weights
  `QUAD_WEIGHTS = [0.0, 0.25, 0.75, 1.0]` via `cell_to_weight()`. Writes nudge one step toward the target, so
  same-address disagreement settles by vote tally.
- **Python `Memory.py` (LM-era / EDRA core):** ternary-semantic `FALSE=0`, `TRUE=1`, `EMPTY=2` (EMPTY = untrained).
  Its 0b10 is Rust's WEAK_TRUE, and Rust's initial 0b01 is Python's TRUE.

> LM-era section archived 15/12/2026 → [`docs/CLAUDE_history.md`](docs/CLAUDE_history.md) ("Archived from CLAUDE.md 15/12/2026").

## Rust Accelerator

The project includes a Rust/Metal accelerator for high-performance RAM evaluation.

**Location:** `src/wnn/ram/strategies/accelerator/` — a **Cargo workspace** (since
2026-06-19) of THREE crates, each honest about its domain:

| Crate | Kind | Python module | Contents |
|-------|------|---------------|----------|
| `ram_core` | rlib | (linked in) | shared substrate: `neuron_memory`, `packed_bits`, `sparse_memory`, `metal_sparse` (`MetalSparseEvaluator` + `default_cell_for_mode`), `cancel` |
| `ram_accelerator` | cdylib | `ram_accelerator` | IDS/LM worker. `metal_ramlm.rs`=LM-only (`MetalRAMLMEvaluator`); `metal_genome_eval.rs`=IDS GA evaluators (`MetalSparseCEEvaluator`, `MetalGroupEvaluator`, buffer cache) |
| `ram_controller` | cdylib | `ram_controller` | drone controller hot-path (`controller`, `dagger_train`, `controller_training`/`split`, `metal_controller`) |

**Why split:** a controller-only change rebuilds ONLY `ram_controller` — the IDS
worker wheel is untouched, so **no worker swap is needed**. Shaders live with
their crate: `common.metal`+`sparse_forward.metal` → `core/shaders/`;
`controller_rollout.metal` → `controller/shaders/`; the rest stay in
`accelerator/shaders/`. `cancel`'s static is per-cdylib (worker and controller
are separate processes — independent flags, correct).

**Python access:** worker/IDS code uses `wnn.accel` (→ `ram_accelerator`);
controller code uses `wnn.control._accel` (→ `ram_controller`, with a transition
fallback to the combined `ram_accelerator` wheel). Never `import ram_controller`
directly outside the facade.

**⚠️ Building — Use Absolute Paths (per-wheel):**

```bash
cd "/Users/lacg/Library/Mobile Documents/com~apple~CloudDocs/Studies/research/wnn"
unset CONDA_PREFIX  # Required if conda is active
source wnn/bin/activate
cd src/wnn/ram/strategies/accelerator

# WORKER wheel (ram_accelerator). Holds the shared wheel → if the worker is
# running, BUILD only (maturin build --release, no install) and swap at idle
# via scripts/worker_swap.py. Install directly only when the worker is down:
maturin develop --release                              # builds + installs ram_accelerator

# CONTROLLER wheel (ram_controller). The worker never imports it → install
# anytime, NO swap needed. THIS is the swap-free iteration the split buys:
maturin develop --release -m controller/Cargo.toml     # builds + installs ram_controller

# Verify
python -c "import ram_accelerator as a; print('accel', a.ABI_VERSION, a.cpu_cores())"
python -c "import ram_controller as c; print('controller', c.ABI_VERSION)"
```

**One-liners for rebuild (handle CONDA_PREFIX conflict):**
```bash
# worker
cd "/Users/lacg/Library/Mobile Documents/com~apple~CloudDocs/Studies/research/wnn" && unset CONDA_PREFIX && source wnn/bin/activate && cd src/wnn/ram/strategies/accelerator && maturin develop --release
# controller (swap-free)
cd "/Users/lacg/Library/Mobile Documents/com~apple~CloudDocs/Studies/research/wnn" && unset CONDA_PREFIX && source wnn/bin/activate && cd src/wnn/ram/strategies/accelerator && maturin develop --release -m controller/Cargo.toml
```

**Important:**
- 📌 **Toolchain pinned to Rust 1.100.1** by the root `rust-toolchain.toml` (+ `dashboard/rust-toolchain.toml`, CI workflows) since 04/12/2026 (WNN-9): macOS 27's Xcode linker (ld-27106) + Rust 1.93 emitted a sqlx-macros dylib dyld rejects. Bump deliberately, with the wheel determinism gates (controller re-score bit-identical, `scripts/ids57_abi_equivalence.py`).
- ❌ **Never use `cargo build`** - it will fail with Python linking errors (`cargo check --workspace` is fine for type-checking without linking)
- ✅ **Rust tests need `--no-default-features`** (04/08/2026). `extension-module` tells
  pyo3 not to link libpython — required for the cdylib, fatal for a test binary. It is
  now a cargo feature (default ON), so:
  ```bash
  # controller — 94 tests incl. all 14 CPU/GPU parity sweeps
  PYO3_PYTHON="/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python" \
    cargo test -p ram_controller --lib --no-default-features
  ```
  The parity sweeps used to be reachable ONLY from Python, so they ran only when
  someone remembered to invoke them after an install. One had been silently failing
  since the 20/07 bit-packing change. Do NOT re-introduce a "run parity from Python"
  workflow — if a sweep is pure Rust, it belongs in `cargo test`.
- ✅ **Always use `maturin develop --release`** - handles PyO3 bindings correctly
- ❌ **Never use `.venv/`** - use `wnn/` venv only
- A controller change → rebuild `ram_controller` ONLY (swap-free). A `ram_core` change → both wheels need rebuild (shared substrate)
- If you see "Both VIRTUAL_ENV and CONDA_PREFIX are set" error, run `unset CONDA_PREFIX` first

**Key Functions:**
| Function | Description |
|----------|-------------|
| `evaluate_genomes_parallel_hybrid()` | Train+evaluate genome batch, CPU+GPU hybrid |
| `evaluate_genomes_parallel()` | Train+evaluate genome batch (rayon parallel) |
| `IDSCacheWrapper.evaluate_genomes_hybrid()` | IDS eval against cached data (zero re-upload) |
| `IDSCacheWrapper.evaluate_genomes_kfold_hybrid()` | IDS K-fold accumulate eval |
| `TokenCacheWrapper.evaluate_genomes()` | LM eval against cached token subsets |

(The old `evaluate_batch_*` / `predict_all_batch*` LM-era exports were removed
10/06/2026 with the legacy optimizer stack — docs/ARCHITECTURE_REVIEW_2026-06.md §2.3.)

**Adding New Functions:**
1. Add core implementation to the right domain module. Pick the crate by domain:
   shared substrate → `core/` (ram_core); IDS/LM → worker root (`adaptive.rs`,
   `multistage.rs`, `ids_cache.rs`, `metal_genome_eval.rs`, ...); controller →
   `controller/`. Cross-crate refs use `ram_core::…`.
2. Add the PyO3 wrapper to the OWNING wheel's pymodule: worker surface lives in
   `pyapi/` (registered via `use pyapi::*` in the root `lib.rs`); controller
   surface is registered directly in `controller/lib.rs`. Validate flat-genome
   args via `validate_flat_genomes_py` (worker).
3. Register in the `#[pymodule]` block (`ram_accelerator` or `ram_controller`).
4. Rebuild the affected wheel(s) with `maturin develop --release` (worker) or
   `maturin develop --release -m controller/Cargo.toml` (controller).

### GPU Sparse Evaluation (Binary Search)

The accelerator supports GPU-accelerated evaluation for **sparse memory groups** (bits > 12) using sorted arrays and binary search:

**Key Components:**
- `SparseGpuExport`: GPU-friendly format with sorted arrays (keys, values, offsets, counts)
- `MetalSparseEvaluator`: Binary search on GPU from `metal_ramlm.rs`
- `evaluate_group_sparse_gpu()`: Batch evaluation for sparse groups

**Why Binary Search on GPU?**
- DashMap (used for training) is CPU-only (hash lookups don't parallelize well on GPU due to memory divergence)
- Sorted arrays + binary search = O(log n) lookups with coalesced memory access = GPU-friendly
- Training still uses DashMap on CPU, evaluation exports to sorted arrays for GPU

**Memory Format for GPU:**
```rust
pub struct SparseGpuExport {
    pub keys: Vec<u64>,      // Sorted addresses for all neurons
    pub values: Vec<u8>,     // Corresponding values
    pub offsets: Vec<u32>,   // Start index per neuron
    pub counts: Vec<u32>,    // Count of entries per neuron
    pub num_neurons: usize,
}
```

> LM-era section archived 15/12/2026 → [`docs/CLAUDE_history.md`](docs/CLAUDE_history.md) ("Archived from CLAUDE.md 15/12/2026").

## Coding Style

- **Indentation**: Use tabs (not spaces), displayed as 2-space width
- **Line length**: Keep reasonable (no hard limit but prefer readable lines)
- **Naming**: snake_case for functions/variables, PascalCase for classes
- **Method size**: if a method exceeds ~10 lines or one screen, break it into logical submethods — a human brain can't keep the context otherwise
- **One class per file**: every class REQUIRES its own file. Only exceptions: tightly-coupled helpers, enums, or test harnesses for that specific class
- **No `**kwargs`**: use explicit, typed parameters. kwargs hide typos and forwarding gaps ("a ghost for errors"). Prefer typed config dataclasses over long parameter lists
- **No globals**: no process-global mutable state; thread settings as parameters or config objects

### Dashboard Frontend (Svelte)

- **Font size**: Always use `1rem` as the base font-size for text, labels, inputs, badges, hints, etc. This is an accessibility requirement — never use smaller sizes like `0.875rem` or `0.75rem` for body content

## Result tables: no new table without Luiz's yes (hard rule, Luiz 30/12/2026)

Applies to every agent, script, tick and reply.
- **Never create a new result table, and never change an existing one** (columns, layout, title, units, which rows it shows) without first suggesting it and getting Luiz's explicit yes. A yes to an experiment plan is not a yes
  to a new table.
- New arms and new flight conditions are new ROWS or new DATA in the usual tables, printed by their own scripts: controller `scripts/ctrl_usual_tables.sh`, IDS see the `ids-tables` skill. If a usual table cannot hold the
  result, stop and ask.
- **One record = one line on Luiz's screen** (about 236 characters). A wider table is a broken table.
- **A table reaches Luiz as coloured terminal text inside the reply, always** (settled 30/12/2026): run `scripts/show_tables.sh [ctrl|ids]` and put the `result-table` code block it prints in the reply exactly as printed; a mod draws
  the full table there. Never the plain table, never emoji marks, a picture (`--picture`) only when Luiz asks. Columns, order, goal and colours are fixed in the scripts and pinned by tests; do not discuss or choose them again.
- Table work goes to the `result-tables` agent, not the main context. Never retype or reshape a printed table.

## Documentation Locations

- **`wnn/docs/`** — Code documentation, architecture, usage guides, design inspiration. For detailed research, link to llm-optimizer
- **`llm-optimizer` repo** (`https://github.com/lacg/llm-optimizer`, Quarto pages at `https://lacg.github.io/llm-optimizer`) — Weekly research progress, experiment results, hypotheses, literature references. Base for future paper publishing

## Engineering Priority Order

1. **Performance** — Experiment throughput is everything in research. GPU+CPU hybrid is always a requirement when it can improve performance, never "future work."
2. **Memory efficiency** — Maximize concurrent genome evaluation within 64GB unified memory
3. **Bug-free correctness** — Results must be trustworthy for research conclusions

## Behavioral Rules

### Rule 1: Investigate Before Implementing
When asked to investigate or debug an issue, ALWAYS investigate and diagnose first before implementing fixes. Do not skip profiling, analysis, or root cause investigation to jump straight to implementation.

### Rule 2: Flow/Experiment Creation Protocol
**⚠️ CRITICAL: Flows without experiments do NOTHING — the worker marks them "completed" instantly with zero work.**

**⚠️ CRITICAL: ALWAYS create flows via the dashboard API (POST /api/flows), NEVER by inserting directly into the SQLite database.** Direct SQL inserts miss critical defaults and propagation logic (e.g., `architecture_type` on experiments defaults to `'tiered'` instead of inheriting from the flow config). This causes subtle bugs like the dashboard showing wrong columns (CE/ACC instead of F1/FPR/ACC for IDS flows).

When creating experiment flows via POST /api/flows:
1. **ALWAYS include experiments in the POST body** — this is the most common mistake. A flow with 0 experiments is useless.
2. Use experiment_type `grid_search` for grid searches (not `ga`)
3. Experiment params go in the flat `params` HashMap, not a nested `config` object
4. Use `optimize_bits`, `optimize_neurons`, `optimize_connections` booleans to control what gets optimized
5. **ALWAYS verify the flow has experiments after creation** by checking `COUNT(experiments)` in DB or API response
6. Example experiments array for a 2-phase IDS flow:
   ```json
   "experiments": [
     {"name": "Grid Search (neurons x bits)", "phase_type": "grid_search", "experiment_type": "grid_search"},
     {"name": "GA Neurons", "phase_type": "ga_neurons", "experiment_type": "ga"}
   ]
   ```

### Rule 3: Minimal Design
When presenting a plan or architecture, keep it minimal. Prefer simple in-memory solutions over DB-based approaches. Do not use hardcoded field names (`stage0_`, `stage1_`) when indexed vectors/arrays work. Design for the simplest viable approach first.

### Rule 4: Python Indentation Care
When editing Python files, double-check indentation matches surrounding code (tabs, not spaces) before submitting edits.

### Rule 5: Show Real Data
When asked about data or results, show ACTUAL values from the database — never compute or estimate. Provide combined metrics, not per-stage breakdowns, unless explicitly asked.

### Rule 6b: Fix the Combination, Don't Fence It Off (Luiz 02/12/2026)
When two features don't work together correctly (e.g. `--alt-integral` + the position sensor, ABI 75–79: the
trainer fed the teacher's truth-shaped integral to the student), the deliverable is the **proper fix**, not a
refusal guard. Either implement the fix (with flag-off identity + parity tests), or — if it is too large to do
now — **raise it explicitly** (in the reply, the prereg/design doc and the task list) so it gets discussed and
scheduled. A loud refusal is acceptable only as a *temporary* stop that ships together with that raised issue;
never as the silent permanent answer, and never a silent wrong result.

### Rule 7: Results Breakdown Format
When asked for "update results" or "how are the runs going", show the **full breakdown**:
- **5 tables**: one per genome type — `best_f1`, `best_fpr`, `best_acc`, `best_ce`, `best_fitness`
- **Side-by-side Grid Search vs GA Neurons** layout — each table compares both phases inline
- **Header block above each table** (two lines, phases do not share neurons/bits):
  - `Grid Search : NNN±SD neurons | BB±SD bits`
  - `GA Neurons  : NNN±SD neurons | BB±SD bits`
- **Rows**: all 7 threshold modes in order: `train_cal, fixed_05, platt, beta, empirical, empirical_cumulative, val_cal`
- **Columns** (6 data columns, 3 metric pairs): `F1 Grid | F1 GA | FPR Grid | FPR GA | Acc Grid | Acc GA` — all as `mean±std` in percent
- **Group separators**: pipe `|` between metric pairs (F1 / FPR / Acc) for easy scanning
- **Format**: plain text tables with column separators (pipe-delimited with dashes), NOT markdown tables (which may not render). Use code blocks.
- **Top-of-report header** (once, before all 5 tables): completed/total, total duration, avg duration per run, latest done timestamp (DD/MM/YYYY HH:MM UTC), and ETA computed as `latest_done + remaining * avg_duration` in both UTC and ET (DD/MM/YYYY HH:MM)
- **Per-table summary line**: `genome_type  (runs: N/total)`
- Store results in `docs/ids_results.md` following the existing format

### Rule 6: Full-Stack Tracing
This project spans Rust (accelerator), Python (strategies/worker), and Svelte (dashboard). When implementing features, trace the full stack — don't leave gaps in parameter forwarding.

## Workflow Patterns

1. **Plan-then-implement**: If `.claude/plans/` has an approved plan, implement directly — don't re-explore
2. **Investigation-only**: When user says "investigate"/"debug", no code changes until approved
3. **Compact multi-task**: Numbered task lists → complete each fully (including commit) before next
