# CTRL-168: the Differentiable Weightless Controller (DWC) as a rival on our drone task

Status 20/12/2026: the torch port, both trainers and the tests are done, and the smoke tests pass (B2 on the real Rust env;
B1 data plumbing on real DAgger records). **Scoring and B1 training are blocked on one Rust piece, the `DwcHead`
(Section 5).** Per instruction, I stopped before writing any Rust; Luiz's go is needed.

Sources: Kresse & Lampert, ICML 2026, arXiv:2512.01467 (our full read: `docs/papers/kresse2026_differentiable_weightless_controllers.md`);
code `github.com/FKresse/differentiable_weightless_controllers` @ `d1110bf7843af58468057863ac1f5044955251c4`;
DWN/EFD `github.com/alanbacellar/DWN` @ `2b456acfc7f679a8c8f6ea18835f47803aa5b0da`.

## 1. Feasibility (MPS / CPU) and licence

- **Upstream is CUDA-only.** `torch_dwn.LUTLayer` imports the `efd_cuda` extension. Its CPU branch is
  `raise "EFDFunction CPU not Implemented"`, which is itself broken (it raises a str). The DWC README says "`wnn` requires
  a CUDA-enabled device". It cannot run here as shipped.
- **Ported to plain PyTorch** (`src/wnn/control_bench/rivals/dwc/efd_function.py`):
  - The forward is the address gather.
  - The backward re-derives the kernel's inner 2^n loop as one einsum of the LUT table with a constant kernel
    `K[l, a, b] = sign_l(b) * alpha * beta^popcount((a ^ b) & ~(1 << l))`, then gathers per sample and does an
    `index_add` scatter.
  - The kernel's atomics become `index_add_` (the only change is float reassociation).
- **Verified.** The tests in `tests/control_bench_ctrl168_dwc_test.py` all pass in `venv-dwc`:
  - EFD forward is exactly equal, and both gradients match to 1e-5, against a literal Python loop port of
    `efd_cuda_kernel.cu`.
  - The learnable-mapping backward matches the upstream formulas.
  - The Gaussian thermometer matches upstream: 63 thresholds, max = 10, one at 0, symmetric.
  - **CPU and MPS forwards are bit-identical** at 63 bits x 2 x 256 LUTs. Every gradient agrees within rtol 1e-4.
- Full-size step times (41 features, so 2583 input bits; 2 x 1024 LUT-6; train step = forward + backward + Adam). The
  machine was loaded (IDS worker plus a controller queue):

  ```
  device             batch  train step  no-grad forward
  CPU, 4 threads      256     73 ms        5 ms
  CPU, 4 threads     1024    110 ms       17 ms
  MPS                 256     23 ms        2 ms
  MPS                1024     28 ms        4 ms
  ```

  The learnable mapping's backward dominates: a softmax over 2583 x 6144 weights, plus 1024 x 6144 for layer 2. This
  is inherent to the paper's algorithm. The argmax wiring is cached until the weights change; without the cache it
  dominated the no-grad forward (46 ms at B = 256).
- **Licence: MIT for both** (DWC (c) 2026 Fabian Kresse, which incorporates MIT CleanRL; DWN (c) 2024 Alan T. L.
  Bacellar). The notices ship in `src/wnn/control_bench/rivals/dwc/THIRD_PARTY_LICENSES.txt`.
- Venv: `/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv-dwc`.
  - It holds torch 2.10.0, numpy 2.4.3, PyYAML and scipy (the same versions as the live venv).
  - It also holds a *copy* of the installed `ram_controller` / `ram_accelerator` (ABI 102).
  - Nothing was installed into the live venvs.

## 2. Architecture (the paper's) and equal information

- **Input = the WNN's own feature vector** (`obs "feat"`, the pre-thermometer `compute_features` output). For the
  current base TWTMMG that is 41 features: the same features and the same sensing (lab-mocap position sensor, IMU
  noise, latency), from the same controller code path the MLP rival uses.
  - The encoding is the DWC's own, part of the method: running mean/var normalisation, clip +-10, 63 Gaussian-quantile
    thermometer bits per feature.
  - The WNN's encoding is likewise its own: 10 bits per feature plus the twins.
- **Body:** 2 layers of 1024 LUTs, k = 6, learnable wiring in both layers (tau 0.001), EFD alpha = 0.5 * 0.75^5,
  beta = 1/3, LUT entries clamped to [-1, 1], straight-through binarisation.
- **Head:**
  - The 1024 last-layer bits split into 4 groups of 256 (CTBR banks T, p, q, r). Each group is popcounted, then
    `y = e^log_alpha (clamp(pop/256, 1e-6, 1-1e-6) - 1/2) + beta`.
  - Deployment tabulates `squash(y)` over pop = 0..256, so the circuit is threshold compares, then LUT reads, popcounts
    and one table read per bank. There is no float arithmetic after the thresholds, and the Rust/Metal twins are
    bit-exact by construction (no libm `tanh`; that is the ld-27106 lesson of `mlp_head.rs`).
  - The head's output replaces only the WNN's per-bank raw decode in [0, 1]. Everything downstream is the same code as
    for the MLP rival: CTBR alphabet, delta law, inner firmware rate loop.
- **Footprint** (`DwcPayload.cost()`, from the smoke payload): 2583 compares, 2048 LUT reads, 4 popcounts per decision.
  - Truth tables 16 KB, wiring 16.5 KB (12/10-bit indices), thresholds about 10 KB, action tables 4 KB: about 48 KB in
    total.
  - For comparison, the WNN TR winners are about 1.2-1.3 MB (pef64). This makes the size axis of the comparison
    interesting in the DWC's favour, and we should say so.

## 3. Protocol

Both variants are paired per seed with the base arm's sN run, the CTRL-108 rule (`rivals/mlp_trainer.load_pair`). The
run's own argv and EpisodeConfig are used verbatim: plant, sensor, figure-8 training mix with holds, weather, CTBR
decode, inner loop. So a DWC flies exactly the plant and the episodes its paired WNN is trained and scored on.

### B1: DWC trained by DAgger against the WNN's teacher

- **Budget: EQUAL TO THE WNN'S.** It uses the same packed training config (`ControllerEvaluator.packed_train_config`):
  the MPCOF teacher, rounds x episodes per round, tilt curriculum, gate, checkpoint rule, the same 5 CRN fold seeds
  `train_seed*100 + k` (accumulated), and DAgger data aggregation across rounds and folds.
- **Why:** B1 exists to isolate *RAM-write learning vs gradient LUT learning* under one teacher. The paper has no
  imitation budget to borrow, and the MLP rivals use exactly this protocol, so B1 slots in beside them.
- **Fit:** `DwcFitter` keeps the `MlpFitter` contract: aggregate, fit, snapshot, and `end_fold` restores the kept
  round.
  - Loss: MSE of y on the raw-decode target, deployed clamped. Adam with eps 1e-5 (the paper's actor optimiser),
    batch 1024 (the MLP rival's).
  - Normaliser: the paper's running mean/var, updated with each round's new records.
- **Hyperparameters:** a VAL-selected grid of 4 configs, lr {3e-4 (paper), 1e-3} x epochs per round {4, 16}. The
  selection rule is the MLP rival's (fewest fails, then err, then steady, on the run's 20 VAL units). The architecture
  is the paper's, unchanged.
- **Stated deviation:** beta starts at the decode NEUTRAL instead of 0, so the untrained head is the empty WNN's hold
  policy, as the MLP rival's zero output layer is. The alternative (paper's 0) starts at raw decode 0 = "full negative
  delta" on every bank.

### B2: DWC trained by RL as in the paper

- **Learner:** SAC with EFD surrogate gradients, float twin critics (256-256) and a float log-std head (64, dropped at
  deployment).
  - CleanRL HPs unchanged, as in the paper: gamma 0.99, tau 0.005, batch 256, learning_starts 5000, policy lr 3e-4
    (Adam eps 1e-5), q lr 1e-3, policy_frequency 2, autotuned alpha, buffer 1M.
  - One env, update-to-data ratio 1.
- **Budget: THE PAPER'S, 1M env steps.** One step is one 100 Hz decision: 10^4 s of flight, about 2000 five-second
  episodes.
  - **Why:** "RL-trained as in the paper" makes the paper's budget the faithful one. The WNN has no RL budget to equal.
  - For scale, the WNN's DAgger flies about 5 x 8 x 24 = 960 student episodes plus eval.
- **Env and reward:** `ram_controller.PpoEnvBatch`, the env the SF-PPO rival trains on: our plant, sensor, episode
  draw, and SimpleFlight's code reward (`controller/ppo_env.rs`). There is no reward of our own.
  - **Stated deviation:** the env's `done` joins loss-of-track (> 1 m) and the time limit, and it returns no final
    observation. Both stop the bootstrap, and the critics read t/T (time-aware), which is the SF-PPO rival's
    convention.
- **Selection:** the FINAL checkpoint at the declared budget (the CTRL-110 ruling §3.1 rule). The last checkpoints are
  scored on VAL as a logged late-collapse check only.

### Reading

- **TEST (unchanged, no new table):** all-in 10 s + pos sensor mocap (`scoring/allin.py`) and the figure-8 track read
  (`scoring/track.py`). Each is 35 TEST units x 100 episodes, scored by the same Rust scorer call the WNN and MLP rows
  come from (`ControllerEvaluator.score_mlp`, which takes any payload with `attach` / `shape_key` /
  `preview_tail_s`).
- **New rows** in the existing rivals block:
  - `DWC 2x1024 LUT-6 (DAgger)`
  - `DWC 2x1024 LUT-6 (SAC, paper)`
- **Statistics:** per CTRL-167, the paper set flies n = 30 fresh seeds from s1. The DWC paper itself used 10 seeds,
  median [IQR].

## 4. Wall time per seed (agent wall-clock estimates, from the measured step times above)

B1 per HP config:
- Fit samples are the sum over 40 fits of the aggregate size x epochs. The aggregate reaches about 100k records (from
  the MLP rival's logs: `mlptrc5_s1.log`, 8 rounds x 24 eps, 33.6k / 61.6k / 76k records kept after folds 1-3).
  Summed over the 40 fits that is about 4M records per epoch.
- Measured on real records (tap smoke): about 88 µs per sample on CPU, 2 threads, loaded; about 27 µs per sample on MPS.
- The Rust rollouts and VAL cost about as much as the MLP's (MLP: about 2 min training rollouts + fits, about 100 s VAL).

```
                                      MPS (GPU idle)     CPU (2-4 threads)
B1, 1 config  (lr 3e-4, 4 epochs)        ~11 min           ~27 min
B1, full 4-config VAL grid               ~1.5 h            ~4.2 h
B2, SAC 1M steps                         ~9 h              ~35 h (measured 125 ms/update, 2 threads, loaded)
```

B2: about 31 ms per update on MPS, about 125 ms per update on CPU. The 1M Rust env decisions add only minutes (the
SF-PPO run flew 123M decisions in 2.9 h).

**At n = 30, B2 on CPU is about 1050 h (about 44 days on one light runner).** See decision D2.

## 5. The Rust dependency (design; NOT written, waiting for Luiz's go)

Today the only learned head the controller can fly is `MlpHead` (`controller/mlp_head.rs`). Scoring (`score_mlp`) and
the DAgger loop (`dagger_train_mlp`) both run the head inside the Rust rollout. So a DWC cannot be scored on TEST/VAL,
and B1 cannot fly its own rollouts, until the controller can carry a DWC.

B2 *training* does not need Rust: `PpoEnvBatch` already flies Python-chosen actions through the action-override path.

**Proposed (controller wheel only, so swap-free; ABI 102 to 103):**
1. **`controller/dwc_head.rs`, the struct `DwcHead`:**
   - Fields: `in_dim, bits, n, sizes, mean, var, clip, thresholds[bits], wiring[layer][L*n] u32,
     tables[layer][L] u64, action_table[out*(g+1)] f32`, obs = `feat` only.
   - Forward: `z = clamp((x - mean) / sqrt(var + 1e-8))` in f32 (IEEE div/sqrt, torch's CPU op order). Then
     thermometer bits into a `u64` bitset, the layer loop `addr |= bit(w[j,l]) << l`, `out = (table[j] >> addr) & 1`,
     popcount per group, and `action_table[a][pop]`.
   - No libm. The Metal twin is trivial and bit-exact; it is raised as an open item (Rule 6b). Scoring is on the CPU
     at first, as for the SF heads (`gpu_fits` refuses).
2. **`WnnController`:** `mlp: Option<MlpHead>` becomes `head: Option<PolicyHead>` with `enum PolicyHead { Mlp(MlpHead),
   Dwc(DwcHead) }`, dispatched at the one site that replaces `raw_bank_decode`. `mlp_head_ref()` keeps its meaning
   (returns `Some` only for `Mlp`). The action override and the obs plumbing are unchanged.
3. **PyO3:** `WnnController.set_dwc_head(...)` / `dwc_head_export()`. `DwcPayload.attach` calls it (today it raises).
4. **DAgger:** `dagger_train_mlp`'s fit callback may return a DWC tuple (first element `"dwc"`). The best-round keep and
   restore generalises from `MlpHead` to `PolicyHead`. Records are unchanged (the head input is the feature vector).
5. **Tests:**
   - cargo: `DwcHead` forward == golden vectors from `dwc_lookup.lookup_forward`, bit-exact (fixture in YAML).
   - cargo: flag-off pins (no head installed gives an identical trajectory).
   - cargo: `set_dwc_head` refusals (sn > 0, QSR/PLN, width mismatch).
   - Python: `score_mlp([dwc_payload])` runs.
6. **Python integration (about 5 sites):**
   - `mlp_ids.PAIRS["dwc"]` with base arm TWTMMG and arms `b1 = dict(kind="dwc", method="dagger")`,
     `b2 = dict(kind="dwc", method="sac", steps=1_000_000)`. The ids are `mlpdwcb1_sN` / `mlpdwcb2_sN`, so every
     `is_mlp` path (allin, allin_pos, cell_score, long_score, track) already routes them.
   - A `load_head(k)` dispatch replaces `MlpPayload.load(M.payload_path(k))` at the 4 load sites.
   - Two rows each in `tables/constants.py` `POS_MLP_ARMS` / `TRACK_MLP_ARMS`.
   - A `dagger` subcommand in `rivals/dwc_trainer.py` (the B1 driver proper: the `mlp_trainer` main loop with
     `DwcFitter`).
7. **Deployment without touching the live venv:** scoring already honours `WNN_CTRL_SITE` (an unpacked wheel prepended
   to PYTHONPATH). Training runs from `venv-dwc` with the same unpacked wheel. No install is needed while queues fly.

Estimate: Rust about 1 agent-day (head, enum, PyO3, DAgger callback, cargo tests); Python integration about 0.5 day.

## 6. Risks

- **B2 may not fly at all on this task.**
  - The SF-PPO rival, on the same env and reward with 123M decisions, deployed heads with VAL stable 0 % (pos
    0.11-0.15 m, fails 2000/2000).
  - SAC with 1M steps and a 1-bit policy is weaker still. A failed B2 is a legitimate result ("the paper's learner does
    not transfer to full-randomisation drone control"), but it must be reported as such, not tuned until it works.
- **Normaliser skew (B1 and B2):**
  - The paper's mean/var normaliser is pulled by early crash states. The MLP rival had to switch to robust stats for
    exactly this (`mlp_fitter.robust_norm`; integrator std 15 vs a flying-state std of 3).
  - With a fixed Gaussian thermometer this compresses the flying range into a few bits. Paper-faithful is mean/var; a
    robust-norm arm would be our deviation (decision D4).
- **Compute:** the GPU is shared. The trainers resolve the device once per run (MPS only if the gate says idle, else
  CPU). B2 at n = 30 is not affordable on CPU.
- **Port fidelity:** the CUDA kernel cannot be run here. Fidelity rests on the loop-port oracle test, which pins the
  kernel's arithmetic. Float reassociation only; MPS gradients agree within 1e-4 rel.
- **B1 beta-init deviation** (neutral, not 0): stated above. It can be flipped to 0 by config if Luiz prefers strict
  paper init.
- **Rival strength:** B1 uses the same teacher, so it cannot beat MPCOF by construction (as for the MLP). Only B2 can
  exceed its teacher (it has none).

## 7. Experiment spec sketch (joins the paper set's seed rounds)

Training is not a phased_ga arm, so it runs as a rival campaign (like `run_mlp.sh` / SF-PPO). Scoring joins through the
driver's existing `[[controller]]` score-only entries, gated on the trainer's `TRAIN done` line:

```toml
# experiments/controller/ctrl168.toml  (SKETCH; needs the DwcHead, ABI 103, and Luiz's D1-D4)
[experiment]
story = "CTRL-168"
log_tag = "C168Q"
prereg = "docs/ctrl168_dwc_baseline_design.md"
abi = 103
seeds = [1, 2, 3]             # first round; the paper set grows to n = 30 (CTRL-167); B2 per D2
order = "seed-major"
need_gb = 6
nice = 10

[parent]
arm = "l2bnmp_mocap_trpl2h5otb10twtmmg"   # TWTMMG, or the paper set's final base (D1)

# Training (rival campaign, one line per seed, before the scoring entries):
#   python -m wnn.control_bench.rivals.dwc_trainer dagger --seed N              -> mlpdwcb1_sN  (B1, VAL-selected of 4)
#   python -m wnn.control_bench.rivals.dwc_trainer sac --seed N --steps 1000000 -> mlpdwcb2_sN  (B2, final checkpoint)

[[controller]]
id = "mlpdwcb1_s1"
stages = ["allin_pos", "track:all", "track:nom"]
threads = 2
wait_for = "MLP mlpdwcb1_s1 TRAIN done"
env = { WNN_CONTROLLER_GPU_EVAL = "0", OMP_NUM_THREADS = "2" }

[[controller]]
id = "mlpdwcb2_s1"
stages = ["allin_pos", "track:all", "track:nom"]
threads = 2
wait_for = "MLP mlpdwcb2_s1 TRAIN done"
env = { WNN_CONTROLLER_GPU_EVAL = "0", OMP_NUM_THREADS = "2" }
# ... one pair per seed

[scoring]
pos_sensor = "mocap"
threads = 2
periods = [15, 5.5, 3.5]
```

## 8. Decisions for Luiz

- **D0. Go for the Rust `DwcHead` (Section 5)?** Without it nothing can be scored, and B1 cannot train.
- **D1. Pairing base.** TWTMMG (the base since 19/12), or wait for the paper set's final base?
- **D2. B2 compute.** 1M SAC steps is about 9 h per seed on MPS and about 35 h on CPU. Options:
  - (a) B2 at n = 10 (the DWC paper's own n) while B1 flies the full n = 30;
  - (b) give B2 MPS windows when the IDS worker idles;
  - (c) a shorter declared budget (a deviation from the paper).
- **D3. B1 HP grid.** The 4-config VAL grid (about 1.5 h MPS / 4.2 h CPU per seed), or the paper's lr only with
  4 epochs (about 11 / 27 min)?
- **D4. Normaliser.** Paper mean/var only, or add a robust-norm B1 arm as a stated deviation?

## Files

- `src/wnn/control_bench/rivals/dwc/`:
  - `efd_function.py`, `binary_ste.py`, `learnable_mapping.py`, `lut_layer.py`, `gaussian_thermometer.py`,
    `running_obs_norm.py`, `popcount_head.py`, `dwc_config.py`, `dwc_policy.py`, `dwc_payload.py`, `dwc_lookup.py`
  - B1: `dwc_fit_config.py`, `dwc_fitter.py`, `record_tap_fitter.py` (smoke only)
  - B2: `sac_config.py`, `soft_q_network.py`, `dwc_sac_actor.py`, `replay_buffer.py`, `dwc_sac_trainer.py`
  - `THIRD_PARTY_LICENSES.txt`
- `src/wnn/control_bench/rivals/dwc_trainer.py`: the driver (`sac`, `dagger-tap`).
- `tests/control_bench_ctrl168_dwc_test.py`: 7 tests.

## Smoke log (20/12/2026, ~22:00 ET; scratch output only, nothing in the shared logs)

- **B2:** `dwc_trainer sac --seed 1 --steps 800 --n-envs 2 --device cpu`, paired with
  `..._twtmmg_full_s1` (41 features).
  - 400 updates in 51 s, finite losses, alpha autotuned 1 to 0.65.
  - The payload saved and reloaded, and `lookup_forward` runs on it.
- **B1 tap:** `dwc_trainer dagger-tap --seed 1 --rounds 6 --episodes 12 --folds 1 --device cpu`.
  - 35,184 real records; the DWC fit MSE fell 0.111 to 0.054 over 6 rounds; 43 s of DWC fit.
  - Plumbing only: the MLP flew the loop.
