# CTRL-168: the Differentiable Weightless Controller (DWC) as a rival on our drone task

Status 20/12/2026, ~23:00 ET: **built, smoke-tested, not flown.** Luiz's rulings D0-D4 (Section 8) are folded in.
- The Rust `DwcHead` is built (controller ABI 108, Section 5), on top of CTRL-171 (ABI 107). Merge order: CTRL-171
  dedupe, then CTRL-168 DWC, then CTRL-172 Crazyflow.
- 21/12/2026 (Luiz 07:10 ET, "a gap, fix it now"): the DWC head's **Metal twin** is built, **controller ABI 109**
  (Section 5.1). CTRL-172's branch also used 109; it must re-bump to 110 when it rebases on this branch.
- B1 (DAgger with the D3 grid and its pooled VAL pick) and B2 (SAC) both run end to end on the real Rust env. A DWC row
  scores through the MLP rival's path.
- The one open piece is the **pairing with the paper set** (D1): CTRL-167 has not yet named the paper-set arm or its
  fresh-seed tag. `mlp_ids.PAPER_SET_ARM` stays `None` until it does, so the pair has no ids and no table reads a
  half-defined pairing.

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
  - It holds this branch's controller wheel (ABI 108, built with `maturin build`, installed into venv-dwc only) and a
    copy of the live `ram_accelerator`, plus pytest.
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
- **Hyperparameters (Luiz D3, option 2): the grid flies on s1-s3 only, one config is picked on VAL, then FIXED for
  s4-s30.** The architecture is the paper's, unchanged. Code: `rivals/dwc/dwc_hp_grid.py`.

  ```
  index  lr     epochs per round
    0    3e-4   4      (the paper's actor lr; the MLP rival's epochs)
    1    3e-4   16
    2    1e-3   4
    3    1e-3   16
  ```

  - **The pick rule (deterministic, POOLED over s1-s3):** each of the 12 (config, seed) heads is scored on its run's 20
    VAL units x the run's VAL episodes (100). Configs are ranked lexicographically on:
    1. fewest fails, SUMMED over s1-s3 (episodes not stable, out of 3 x 20 x 100 = 6000);
    2. lowest attitude err (deg), the mean of the three per-seed VAL means;
    3. lowest steady err (deg), pooled the same way;
    4. lowest config index (the paper's lr first).

    This is the MLP rival's own VAL rule (`rivals/mlp_trainer.select`), pooled across seeds so that ONE config carries
    to s4+. TEST is never read for the pick.
  - **TEST only for the chosen config.** `dwc_trainer pick` writes `dwcb1_pick.yaml` and copies the picked config's
    s1-s3 heads to `mlpdwcb1_s{1,2,3}.npz`, the only B1 files the scorers read. The other 9 grid heads stay on disk
    (`__hp<i>.npz`) with their VAL rows (`__val.yaml`) and are never scored on TEST, so the reported B1 is not a best-of-4
    on TEST.
  - s4-s30 run `--hp fixed` (the default `auto` resolves to it), which refuses to start before `dwcb1_pick.yaml` exists.
  - The extra cost of the grid is in Section 4.
- **Declared deviation (Luiz, kept 20/12):** beta starts at the decode NEUTRAL instead of 0, so the untrained head is
  the empty WNN's hold policy, as the MLP rival's zero output layer is. The paper's 0 starts at raw decode 0, which means
  "full negative delta" on every bank. B2 keeps the paper's beta 0.
- **Normaliser (Luiz D4):** the paper's running mean/var only. There is no robust-norm arm.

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
- **Statistics (Luiz D2):** B1 at n = 30 (the paper set's fresh seeds from s1); B2 at n = 10, which is the DWC paper's
  own seed count (median [IQR] there), trained on MPS.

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

**Ruled (D2):** B2 at n = 10 on MPS is about 90 h of GPU time; B1 at n = 30.

**The extra cost of the D3 grid.** The grid adds 3 configs on 3 seeds, 2 of them at 4x the fit epochs:
- MPS: about +1.3 h per grid seed, so **about +4 h in total**;
- CPU: about +3.7 h per grid seed, so **about +11 h in total**.

The grid's VAL scoring is negligible: about 11 s per config, see below. s4-s30 pay for one config only.

**Scoring time for a DWC row (measured 20/12, CPU, 2 rayon threads, loaded machine, load average about 5):**
- Rust per decision (`WnnController.step`, nf 15, 20k steps): WNN lookup 0.8 µs, DWC 63 b x 2 x 1024 LUT-6 5.4 µs, MLP
  2 x 555 221 µs.
- Rollout scoring (`B.score_units`, the TEST evaluator construction, TWTMMG s1 spec, 3 VAL units x 100 episodes):
  - DWC: **0.53 s per unit**;
  - MLP 2 x 555 on the same units: 11.9 s per unit (22x slower).
- Extrapolated to one seed's TEST rows. The 10-s all-in horizon is about 2x the VAL episode, which is the measured
  MLP ratio between VAL and all-in. The figure-8 stages are scaled from the WNN's own walls on TWTMMG s1:

  ```
  stage                                   DWC (estimate)   WNN TWTMMG s1 (measured)   SF-PPO 3x256 s1 (measured)
  all-in 10 s, 35 units x 100 eps             ~1 min              78 s                       409 s
  track:all fig-8 T15 / 5.5 / 3.5             ~8 min             466 s                      4129 s
  track:nom fig-8, same three                 ~8 min              —                           —
  ```

  **About 15-20 min of CPU per seed for a full DWC row** (all-in plus both track reads). That is the WNN's own cost and
  about 10x cheaper than the SF-PPO row. The head is a few compares and table reads; the plant step dominates.

## 5. The Rust head (built, Luiz D0; controller ABI 108)

The DWC flies in the MLP head's slot, beside the MLP and with no parallel stack. Every consumer of a learned head flies
it unchanged: the CPU scorers through `score_mlp`, the DAgger loop through `dagger_train_mlp`, and the PPO env.

- **`controller/dwc_head.rs`, `DwcHead`.**
  - Fields: `in_dim, out_dim, bits, n, sizes, mean, var, clip, thresholds, wiring[layer] u32, tables[layer] u64,
    action_table[out*(g+1)] f32`.
  - Forward: `z = clamp((x - mean) / sqrt(var + 1e-8), +-clip)` in f32, which is torch's CPU op order. Then the
    thermometer bits, `addr |= bit(w[j, l]) << l`, `out = (table[j] >> addr) & 1`, popcount per group, and
    `action_table[a][pop]`. There is no libm.
  - Construction refuses a bad shape, bad layers or non-finite values.
- **`MlpHead` carries `dwc: Option<DwcHead>`.**
  - `MlpHead::new_dwc` builds it; `kind()` returns `"dwc"`; `forward` dispatches to it; `cost()` returns 0 (the DWC cost
    is `DwcPayload.cost()`).
  - A DWC head is never `same_shape` with a dense one.
  - ABI 108: `gpu_fits` refused it (CPU only). ABI 109 closes that gap: Section 5.1.
- **PyO3 (`controller/dwc_pyapi.rs` and `controller.rs`).**
  - `WnnController.set_dwc_head(parts, obs="feat")`, `dwc_head_export()` and `dwc_head_info()`.
  - The wire tuple is `("dwc", bits, n, sizes, mean, var, clip, thresholds, wiring, tables, action_table)`.
  - `mlp_head_export()` returns `None` for a DWC head, so no MLP code path mistakes it for a dense head.
- **DAgger:** the `dagger_train_mlp` fit callback may return the DWC tuple. The best-round keep and restore then holds
  DWC heads, and `DwcDaggerTrainer` checks after every fold that the fitter's restored head IS the head Rust kept,
  bit-identical across every table.
- **Tests.**
  - cargo, `ram_controller` with `--no-default-features`: 832 pass, 36 ignored (the pre-existing ignores). This
    includes 11 new tests:
    - `dwc_head` units: forward by hand, clip, refusals, all 64 bits of a LUT-6;
    - `ctrl168_*`: the **flag-off identity** (a cf21 trajectory digest pinned bit-identical with no DWC head; dense
      heads carry no DWC; set-then-clear is the WNN), the step output equals the DWC forward, scoring is deterministic
      and moves with the head, Metal refuses a DWC population, and a DAgger loop flies and keeps DWC heads.
  - cargo, `ram_core`: 317 pass.
  - Python (`tests/control_bench_ctrl168_dwc_test.py`, 10 tests): the Rust `DwcHead` flown by `WnnController.step`
    equals `dwc_lookup.lookup_forward` **bit for bit** over 300 steps (more than 5 distinct outputs, so the check is not
    vacuous); the `dwc_head_export` round trip; the wire tuple; the D3 pick rule's tie-breaks.
  - The whole `control_bench` pytest suite passes on this branch: 83 tests.
- **Deployment without touching the live venv:** training runs from `venv-dwc`. Scoring a DWC row needs the ABI-108
  controller wheel, which reaches the live scorers only through the normal merge (dedupe, then DWC); `WNN_CTRL_SITE`
  can prepend an unpacked wheel before then.

### 5.1 The Metal twin (controller ABI 109, 21/12/2026)

- **Kernel:** `controller_rollout.metal` `dwc_forward` under the function constant `FC_DWC` (17), set together with
  `FC_MLP` (10) for a DWC population. It is the bit-for-bit twin of `DwcHead::forward`:
  - the thermometer runs in a strict-FP scope (`math_mode(safe)`, `contract(off)`; the CTRL-171 lesson that the
    fast-math divide is not correctly rounded), with Rust's `f32::clamp` spelled out, so a NaN sets no bit;
  - the LUT layers run on packed 32-bit words, then a masked popcount per group and the action-table read.
  - `sd = sqrt(var + 1e-8)` is computed on the host (`DwcHead::sd`, one source for the CPU forward and the blob), so the
    kernel's only float ops are a subtract, a correctly rounded divide, the clamp and the compares.
- **Blob:** `DwcHead::gpu_blob`, 32-bit words, in the MLP slot of buffer 10 (`P.mlp_off + g * P.mlp_stride`). It holds
  `[L, bits, n, g, clip | sizes | mean | sd | thresholds | action table | per layer: wiring, tables as (lo, hi)]`.
  There is no new `RolloutParams` word and no Python surface change.
- **Limits** (`gpu_fits`, checked before any dispatch, refused and never approximated): a non-feature observation,
  more than 48 inputs (`MAX_FEATURES`), more than 4096 LUTs per layer. Every legal thermometer (48 x 255 bits) fits.
  Mixed DWC / dense populations and mixed DWC shapes are refused.
- **Flag-off:** every non-DWC pipeline key is the ABI-108 specialization. `ram_controller` cargo: 836 pass, 36 ignored
  (832 before, minus the retired "Metal refuses a DWC" test, plus 5 new).
- **Parity (`ctrl168_dwc_metal_tests.rs`):**
  - the forward is bit-identical on the paper's circuit (41 x 63 bits, 2 x 1024 LUT-6) and two small ones, on random
    rows, on rows one ulp either side of every threshold, and on clipped, NaN and +-inf rows;
  - rollout sweeps `cpu_fallback_matches_gpu_ctrl168_dwc_rollout` (stage 2) and `..._joint_ood` pass under the CTRL-54
    policy (the measured relative difference is about 1e-5). The plant itself is fast-math f32 on the GPU, so
    closed-loop parity is statistical for every head, the WNN's included;
  - in a population, genome g reads its own blob (each head scores bit-identically to scoring it alone).
- **Measured on one DWC seed** (the B1 smoke head `mlpdwcb1_s1`, paired TWTMMG s1, the 35 TEST units x 100 eps,
  21/12 ~08:10 ET, with IDS flow 7775 on the GPU):

  ```
                       GPU (Metal)   CPU (rayon)
  DWC head (ABI 109)     129-130 s       17.9 s
  WNN winner (same)          169 s       22.2 s      <- the baseline under the same GPU load
  ```

  - The GPU is deterministic (two runs gave identical rows). Against the CPU, stable is 0.0637 vs 0.0640 (one episode of
    3500 forks), and the per-unit err / steady / pos / alt differ by at most 1.5e-3 relative (mean about 1e-4).
  - **One head on the GPU is slower than on the CPU for every head, not only the DWC.** One controller x 100 episodes is
    only 100 GPU threads, and the GPU is shared with the IDS worker. The twin's own cost is not the bottleneck: the DWC
    scores faster than the WNN on the GPU. The GPU pays off for populations (for example the DAgger round evals or a
    GA over heads). Single-row scoring stays on the CPU (`WNN_CONTROLLER_GPU_EVAL=0`), and the scorers already pin it.

## 6. Risks

- **B2 may not fly at all on this task.**
  - The SF-PPO rival, on the same env and reward with 123M decisions, deployed heads with VAL stable 0 % (pos
    0.11-0.15 m, fails 2000/2000).
  - SAC with 1M steps and a 1-bit policy is weaker still. A failed B2 is a legitimate result ("the paper's learner does
    not transfer to full-randomisation drone control"), but it must be reported as such, not tuned until it works.
- **Normaliser skew (B1 and B2):**
  - The paper's mean/var normaliser is pulled by early crash states. The MLP rival had to switch to robust stats for
    exactly this (`mlp_fitter.robust_norm`; integrator std 15 vs a flying-state std of 3).
  - With a fixed Gaussian thermometer this compresses the flying range into a few bits. Luiz ruled paper mean/var only
    (D4). If the DWC rows come out weak, this is the first suspect to name in the paper, not something to tune.
- **Compute:** the GPU is shared. The trainers resolve the device once per run (`--device auto` gives MPS only if the
  gate says idle, else CPU). B2 is n = 10 and needs MPS windows (about 9 h each).
- **Port fidelity:** the CUDA kernel cannot be run here. Fidelity rests on the loop-port oracle test, which pins the
  kernel's arithmetic. Float reassociation only; MPS gradients agree within 1e-4 rel.
- **B1 beta-init deviation** (neutral, not 0): declared, kept by Luiz (20/12).
- **D3 grid on s1-s3:** the pick uses VAL units that s1-s3 also report VAL on, but TEST stays untouched for the pick,
  and only the picked config is scored on TEST. s1-s3 carry a mild selection advantage on VAL that s4-s30 do not;
  pooling the pick over three seeds keeps it small.
- **Rival strength:** B1 uses the same teacher, so it cannot beat MPCOF by construction (as for the MLP). Only B2 can
  exceed its teacher (it has none).

## 7. Experiment spec sketch (joins the paper set's seed rounds)

Training is not a phased_ga arm, so it runs as a rival campaign (like `run_mlp.sh` / SF-PPO). Each training ends with
the line `MLP <id> TRAIN done (<N> min)`, appended to runs.log. Scoring joins through the driver's existing
`[[controller]]` score-only entries, gated on that line. The parent arm and the seed token come from CTRL-167:

```toml
# experiments/controller/ctrl168.toml  (SKETCH; the paper-set arm + seed token from CTRL-167, ABI 108 merged)
[experiment]
story = "CTRL-168"
log_tag = "C168Q"
prereg = "docs/ctrl168_dwc_baseline_design.md"
abi = 108
seeds = [1, 2, 3]             # round 1 = the D3 grid seeds; then s4-s30 (B1) and s4-s10 (B2)
order = "seed-major"
need_gb = 6
nice = 10

[parent]
arm = "<paper-set arm, CTRL-167>"   # = mlp_ids.PAPER_SET_ARM

[dwc]                         # read by the rival campaign (a TOML table the driver ignores)
b1_seeds = "1-30"             # D2
b2_seeds = "1-10"             # D2, MPS
b1_hp = "auto"                # D3: grid on s1-s3, then `pick`, then fixed for s4-s30
b1_hp_rule = "pooled VAL over s1-s3: fewest summed fails, then lowest mean err, then lowest mean steady, then lowest index"
b2_steps = 1000000            # the paper's budget; the final checkpoint is deployed

# Training (rival campaign; WNN_CONTROLLER_GPU_EVAL=0):
#   s1-s3:   python -m wnn.control_bench.rivals.dwc_trainer dagger --seed N          (grid: 4 heads + __val.yaml)
#   then:    python -m wnn.control_bench.rivals.dwc_trainer pick                      (dwcb1_pick.yaml; s1-s3 deploy)
#   s4-s30:  python -m wnn.control_bench.rivals.dwc_trainer dagger --seed N          (fixed config -> mlpdwcb1_sN)
#   s1-s10:  python -m wnn.control_bench.rivals.dwc_trainer sac --seed N --device mps (final ckpt -> mlpdwcb2_sN)
# The s1-s3 B1 scoring entries wait for the pick (wait_for = its line), not for the grid's TRAIN done.

[[controller]]
id = "mlpdwcb1_s1"
stages = ["allin_pos", "track:all", "track:nom"]
threads = 2
wait_for = "picked config"
env = { WNN_CONTROLLER_GPU_EVAL = "0", OMP_NUM_THREADS = "2" }

[[controller]]
id = "mlpdwcb2_s1"
stages = ["allin_pos", "track:all", "track:nom"]
threads = 2
wait_for = "MLP mlpdwcb2_s1 TRAIN done"
env = { WNN_CONTROLLER_GPU_EVAL = "0", OMP_NUM_THREADS = "2" }
# ... one entry per seed and variant; s4+ B1 entries wait for "MLP mlpdwcb1_sN TRAIN done"

[scoring]
pos_sensor = "mocap"
threads = 2
periods = [15, 5.5, 3.5]
```

The table rows already exist and stay hidden until scored: `DWC 2x1024 LUT-6 (DAgger)` and `DWC 2x1024 LUT-6 (SAC,
paper)` in `tables/constants.py` `POS_MLP_ARMS` / `TRACK_MLP_ARMS`.

## 8. Rulings (Luiz, 20/12/2026)

- **D0 (~22:30 ET):** yes, build the Rust DWC head now. Done (Section 5, ABI 108).
- **D1:** pair with the PAPER SET (the CTRL-167 fresh-seed set), not a single base. Wired as `PAIRS["dwc"]`;
  `PAPER_SET_ARM` and `PAPER_SET_SEEDS` wait for CTRL-167.
- **D2 (a):** B2 at n = 10 on the GPU (MPS); B1 at n = 30.
- **D3 (~22:40 ET), option 2:** the 4-config grid on s1-s3, the pooled VAL pick, then fixed for s4-s30; TEST only for
  the chosen config (Section 3).
- **D4:** the paper's running mean/var only.
- **Declared deviation, kept:** B1's beta starts at the decode neutral.

**Still open:** CTRL-167 must name the paper-set arm and its seed token. Until then a DWC campaign can only be smoked
with `--base-arm`.

## Files

- `src/wnn/control_bench/rivals/dwc/`:
  - `efd_function.py`, `binary_ste.py`, `learnable_mapping.py`, `lut_layer.py`, `gaussian_thermometer.py`,
    `running_obs_norm.py`, `popcount_head.py`, `dwc_config.py`, `dwc_policy.py`, `dwc_payload.py`, `dwc_lookup.py`
  - B1: `dwc_fit_config.py`, `dwc_fitter.py`, `dwc_dagger_trainer.py`, `dwc_hp_grid.py` (D3 grid and pick)
  - B2: `sac_config.py`, `soft_q_network.py`, `dwc_sac_actor.py`, `replay_buffer.py`, `dwc_sac_trainer.py`
  - `THIRD_PARTY_LICENSES.txt`
- `src/wnn/control_bench/rivals/dwc_trainer.py`: the driver (`dagger`, `pick`, `sac`).
- `src/wnn/control_bench/registry/mlp_ids.py`: `PAIRS["dwc"]`, `is_dwc` and `load_head` (used by allin_pos,
  cell_score, long_score and track).
- `src/wnn/control_bench/tables/constants.py`: the two DWC rows (hidden until scored).
- Rust (`src/wnn/ram/strategies/accelerator/controller/`): `dwc_head.rs`, `dwc_pyapi.rs`, `ctrl168_dwc_tests.rs`, and
  edits to `mlp_head.rs`, `controller.rs`, `mlp_dagger.rs` and `lib.rs` (ABI 108); `src/wnn/control/_accel.py`
  (`EXPECTED_ABI = 108`).
- `tests/control_bench_ctrl168_dwc_test.py`: 10 tests.

## 9. CTRL-181: the stronger DWC (Luiz, 23/12/2026)

Two holes to close before a DWC row goes in the paper: only the default size was tried, and the MLP rival got a robust input
scaling that the DWC did not. This replaces D4 for the new row only. The default rows (B1, B2) keep flying unchanged.

- **New arm `b1x`** (`mlpdwcb1x_sN`, `--arm b1x`): B1's teacher, budget, seeds and pooled VAL rule, over its own grid:

  ```
  index  LUTs per layer  bits  scaling   lr    epochs  second wiring
    0         1,024        63  robust    3e-4    16    learned
    1         4,096       255  mean/var  1e-3     4    learned
    2         4,096       255  robust    1e-3     4    learned
    3        16,384       255  robust    1e-3     4    random, fixed (the DWC paper's own rule at this size, Sec. 5.1)
  ```

- **Robust scaling** = the MLP rival's `robust_norm` itself (median, IQR / 1.349, refit on all records each round).
- **Declared after** the pilot's TEST rows were seen (hold stable 83.86 %, n = 5); the paper must say so. Choice on VAL only.
- **Not covered:** B2 (SAC) keeps the paper's size and scaling. The robust refit needs all records, which RL does not keep.
- **Measured cost** (MPS, shared with 2-3 trainings): about 0.4-0.75 s per step at 4,096 and 2.0 s at 16,384 (31 GB of memory);
  4 epochs are about 26,000-36,000 steps per seed (pilot).
- **Smoke, 23/12/2026:** all four configs train, fly in Rust and score on VAL (2 rounds x 2 episodes, plumbing only).
- **Open:** whether config 3 flies at once or only if 4,096 beats 1,024 on VAL; it is not queued until that is ruled.
- **Later (Luiz: after n = 30, or n = 100):** reproduce a published score with our port (e.g. Hopper, about 3.1k).

## Smoke log (20/12/2026, ~22:00 ET; scratch output only, nothing in the shared logs)

- **B2:** `dwc_trainer sac --seed 1 --steps 800 --n-envs 2 --device cpu`, paired with
  `..._twtmmg_full_s1` (41 features).
  - 400 updates in 51 s, finite losses, alpha autotuned 1 to 0.65.
  - The payload saved and reloaded, and `lookup_forward` runs on it.
- **B1 tap (pre-ABI-108; the tap subcommand is retired):** `dwc_trainer dagger-tap --seed 1 --rounds 6 --episodes 12 --folds 1 --device cpu`.
  - 35,184 real records; the DWC fit MSE fell 0.111 to 0.054 over 6 rounds; 43 s of DWC fit.
  - Plumbing only: the MLP flew the loop.
- **B1 with the Rust DWC flying (ABI 108, ~22:35 ET):** `dwc_trainer dagger --seed 1 --base-arm ..._twtmmg --hp paper
  --rounds 3 --episodes 8 --folds 2 --val-units 2 --device cpu`.
  - The round eval err fell from 78.4 to 15.9 deg across the 6 rounds; 22,000 records; last fit loss 0.054.
  - The kept-head check passed on both folds (the fitter's state is bit-identical to the head Rust kept).
  - 2-unit VAL: stable 0 %, err 17.4 deg. Expected at this toy budget.
  - Training took 29 s; VAL 1 s.
  - Plumbing only, not a result.
