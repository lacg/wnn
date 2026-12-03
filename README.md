# wnn: Weightless Neural Networks for edge security and control

Weightless neural networks (WNNs) replace multiply-accumulate weights with RAM lookups: each neuron reads a few input bits, uses them as an address, and returns what is stored there. Inference is O(1) per neuron, needs no floating point, and fits in very small hardware.

This repository is my research program on making WNNs competitive on real problems, and on the tooling needed to run that research at scale.

## Research tracks

### 1. Intrusion detection on edge hardware

An evolutionary framework (grid search plus genetic algorithm) that optimizes neuron count and connectivity, where each neuron's connectivity acts as built-in feature selection. Every configuration fits in the logic fabric of a $20 Zynq Z-7020 FPGA and is verified through Vivado synthesis.

| Benchmark | Split | F1-macro | FPR | Notes |
|---|---|---|---|---|
| UNSW-NB15 | temporal | 88.87% | 8.77% | +2.82 F1 over Random Forest at about one-third the FPR |
| CICIDS2017 | random | 99.55% | 0.12% | |
| CIC-IoT-2023 (46.7M records) | | 83.13% | 2.06% | 25 KB dense model, 304 logic elements |
| CIC-IoT-2023 (46.7M records) | | 84.79% | 1.59% | sparse configuration |

Results are held-out values across 30 to 112 independent runs per configuration, with a seven-mode threshold calibration protocol.

Status: submitted to RAID 2026; revising for 2027 resubmission.

Code: `src/wnn/`, `fpga/` (SystemVerilog RTL, testbenches, synthesis results), `mcu/bench_ids.c`.

### 2. Flight control

WNN controllers for quadcopter attitude and position control, trained in a Rust simulator with Metal GPU rollouts and compared against classical controllers (PID, MPC) under disturbances, sensor noise and model mismatch. Controller experiments are pre-registered (`docs/ctrl*_prereg.md`) before they run.

The controller also runs on a microcontroller: `mcu/` holds a C port that is bit-identical to the simulator, plus an instruction-count harness for Cortex-M4 (QEMU).

Status: active research; see `docs/controller_research_roadmap.md`.

### 3. `weightless`: a scikit-learn package

`packages/weightless` packages the core as a scikit-learn estimator: WiSARD with a six-mode cell ladder, order-independent training, and a Rust core that runs on CPU everywhere and on the Metal GPU on Apple silicon.

```python
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from weightless import ThermometerEncoder, WiSARDClassifier, CellMode

clf = make_pipeline(
	ThermometerEncoder(n_bits=8),
	WiSARDClassifier(neurons_per_class=50, bits_per_neuron=16, cell_mode=CellMode.QUAD_WEIGHTED),
)
cross_val_score(clf, X, y, cv=5)
```

## System architecture

| Layer | Stack | Role |
|---|---|---|
| Research core | Python (`src/wnn/`) | RAM neurons, encoders, optimization strategies, experiment definitions |
| Accelerator | Rust + PyO3, Metal shaders | Hot paths for training and evaluation; CPU and GPU kept in parity by tests |
| Worker | Python + Rust | Distributed worker that pulls experiment flows and runs them unattended |
| Dashboard | Rust backend, Svelte frontend, iOS app | Create flows, watch runs, compare results across cohorts |
| Hardware | SystemVerilog, C | FPGA classifier (`fpga/`), microcontroller controller and benchmarks (`mcu/`) |

## How the work is built

- **Agents with defined roles.** `.claude/agents/` holds the specialists I work with (architect, IDS security, flight dynamics, experiment design, quality assurance, a judge that orchestrates reviews, and others). `CLAUDE.md` holds the project rules they follow.
- **Tests that verify mechanisms, not just outputs.** Parity tests check that Python, Rust CPU and Metal GPU give the same answer, and that the C port matches the simulator bit for bit.
- **Pre-registration.** Hypotheses, arms and pass/fail gates are written down and frozen before a run starts, so results are judged against the plan and not against what looks good afterwards.
- **Held-out numbers only.** Train, validation and test keep their standard meanings everywhere; reported results come from data the search never saw.

## Repository map

```
src/wnn/            research core (RAM architecture, encoders, strategies)
packages/weightless scikit-learn package
dashboard/          Rust backend, Svelte frontend, iOS app
fpga/               RTL, testbenches, Vivado synthesis results
mcu/                C controller port and Cortex-M4 benchmarks
apps/WNNVerifier    Swift verifier
scripts/            experiment, analysis and report scripts
tests/              unit, parity and regression tests
docs/               designs, pre-registrations, results, foundations
paper/              paper sources
```

## Quick start

```bash
git clone https://github.com/lacg/wnn.git
cd wnn
python -m venv wnn && source wnn/bin/activate
pip install -e .
pip install -e packages/weightless   # builds its Rust core: needs a Rust toolchain
```

`weightless` is not on PyPI yet; install it from this repository. The research accelerator is optional and built with maturin; see the Rust Accelerator section of `CLAUDE.md`.

## History

The project started in late 2025 as an attempt to build language models from RAM neurons (tiered and bitwise RAM language models on WikiText-2). That work produced most of the core architecture and the Rust accelerator. Perplexity stayed far from weighted models, so the research moved to problems where WNNs' strengths (constant-time lookup, tiny hardware footprint, no floating point) matter most: intrusion detection and control. The language-model code is still in `src/wnn/` and documented in `docs/`.

## Citation

If you use this work, please cite the repository until the paper is published:

```bibtex
@software{garcia_wnn,
  author = {Garcia, Luiz},
  title  = {wnn: Weightless Neural Networks for edge security and control},
  url    = {https://github.com/lacg/wnn},
  year   = {2026}
}
```

## License

MIT. See `LICENSE`.
