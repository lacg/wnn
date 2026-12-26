# CTRL-167: the paper set (ICML 2027, sim only)

**Status: STOPPED** by Luiz, 26/12/2026 (15:07 EST), at 42 of 120 runs scored: see §10. Until then: **FROZEN** by Luiz, 22/12/2026 (~15:50 EST). Changes from here on are dated amendments. Luiz's rulings of 22/12/2026 are in: two recipes, no main comparison named, QUAD s1
first, and as many runs at once as gives the most runs per day. The live driver starts only while this line says FROZEN (§8).

Spec: `experiments/controller/ctrl167_paper.toml` (log tag `C167P`). Driver:
`python -m wnn.control_bench.experiment experiments/controller/ctrl167_paper.toml [--dry-run | --score-only]`.

## 1. Arms and pairs

The paper set has two recipes (Luiz, 22/12/2026; four before). Each one flies as a QUAD + BINARY(+vote) pair (Luiz, 20/12),
so there are 4 arms and 120 runs. TWTMM and TWTMW2 are older versions of these two: their development-seed results stand, and
the per-step evidence at n = 30 is given up knowingly.

```
class            recipe     story      role                    registry arms (BINARY | QUAD)
attitude-strong  TWTMMG     CTRL-159   THE base                ps167_twtmmg_bin  | ps167_twtmmg_quad
position-strong  TWTMMW2    CTRL-161   THE contender           ps167_twtmmw2_bin | ps167_twtmmw2_quad
```

**The flag sets are the flown ones. None was reconstructed by hand.**

- Every arm is built from ONE parent: the flown TWTM s1 argv (registry `l2bnmp_mocap_trpl2h5otb10twtm` s1, ABI 89).
- On top of that, each arm adds exactly the flags its own flown s1 argv carries beyond TWTM s1. This was checked on
  21/12 against the flown `.out` argvs: nothing is removed and nothing changes. These deltas are the ones in
  ctrl159.toml and ctrl161.toml:
  - TWTMMG adds `--obs-mid-twins gyro=0.026:0.8,att=0.00785:0.0436` and `--select-hold gate`.
  - TWTMMW2 adds the same mid twins, `--teacher-pos-omega 2` and `--train-err-ref teacher`.
- Verified with the driver's own builder: each `_bin` arm's s1 argv equals its recipe's flown s1 argv in every
  segment except `--base-seed` (the fresh seed) and the save paths.
- **BINARY (`_bin`)** is the recipe as flown: `--memory-mode BINARY --write-rule vote --vote-share 0.1`. The decode
  defaults to antagonist.
- **QUAD (`_quad`)** is the same recipe plus `--memory-mode QUAD_WEIGHTED` and `--output-decode antagonist`, with
  `--write-rule` and `--vote-share` removed (QUAD refuses the vote, because its nudge already tallies). This is the
  CTRL-170 pairing: only the cell granularity differs, and the decode topology stays the same.
- **The QUAD arms have never flown on this lineage.** The dry run resolves all 120 runs with only the arm flags
  differing from the parent. A tiny smoke of both QUAD arms
  ran every stage on 22/12 (§8). Memory and wall time at full size are unknown until QUAD s1 flies.

## 2. Seeds: a fresh set from s1

- Run sN flies `--base-seed 167000000 + N` (spec `seed_base = 167000000`). The convention used so far is 31337000 + N;
  those seeds were the development and selection seeds and are never pooled with this set.
- The token `ps167` (spec `seed_token`) starts every registry arm name. Tags (`..._gt_ps167_<arm>_full_sN`), controller
  ids (`ps167_<arm>_sN`) and every cache keyed by them can therefore never collide with an old sN of the same recipe.
- The driver refuses an unsafe fresh set. It requires:
  - a base at least 100 000 away from 31337000;
  - a pinned `[parent] seed`;
  - the token on every arm;
  - slots of 2 or fewer.
- Test: `tests/control_bench_ctrl167_seed_base_test.py`. For N = 1..100, none of these meets the legacy set (N =
  1..1000) or the 35 TEST units: the base seeds, the derived train/test/val seeds (`wnn.seeds.derive_seeds`) and the
  20 VAL units. The build is deterministic.
- The TEST units are unchanged: the 35 CF2.1 units 99990101..135. Only the training and VAL seeds are fresh.

## 3. Counts, order and slots

- **n = 30** is the submission (spec `seeds = 1..30`).
- **n = 10** is reported early, as soon as s1..s10 of all 4 arms are scored.
- **n = 100** comes later. Extend `seeds` in the spec (an amendment of this doc). Runs already done are skipped, and the
  pinned tree must be the same (§8).
- **Order:** seed-major. Within each seed the order is TWTMMG bin, quad, TWTMMW2 bin, quad, so each QUAD/BINARY pair flies side by side.
- **QUAD s1 first** (Luiz, 22/12): `ps167_twtmmg_quad` s1 is read for memory, wall time and stage-select before any other QUAD
  seed flies. It is a plumbing read; its scores decide nothing.
- **Slots: measured, not assumed** (Luiz, 22/12: whatever gives the best performance). The s1 pair flies one at a time and the s2
  pair flies side by side. With T1 the mean wall of a run alone and T2 the mean wall of a run in the pair, two slots win only if
  T2 < 2 x T1 and memory holds; otherwise the set stays at one. All four are real runs of the set. The slot count changes speed
  only, never a result. Two is the ceiling (the box rule).
- **The light lane counts too:** rival trainers share the CPU at nice 19. If they slow the runs, they wait.
- **Runtime:** the only measured walls are TWTMMG s1..s3, 155-164 min alone. One at a time, 120 runs are about 13 days; two at a
  time without any slowdown would be 6 to 7. QUAD is not timed yet.

## 4. Device

- **WNN arms (phased_ga): the GPU scorer is required.** `--select-tail p99` reads per-episode rows that only the Metal
  scorer exports. With `WNN_CONTROLLER_GPU_EVAL=0`, stage-select raises a `HoldoutScoringError`. Every flown parent
  trained with the GPU scorer. Luiz's IDS hold was conditional on the controllers using the GPU.
- **Post-run scorers (all-in, track): Metal and CPU give identical records** (CTRL-173 / CTRL-176). The device is whichever
  finishes the set sooner, given that training holds the GPU; decided with the slot measurement (§3).
- **DWC trainers: `--device auto`.** The gpu_gate uses MPS only while the GPU is idle, and the CPU otherwise.
- **Settled (21/12 ~10:05 EST):** IDS flow 7775 has ended and the worker is idle (held), so the WNN arms train on the
  GPU scorer.

## 5. Rivals and references in the set

- **References:**
  - MPCOF eq-info TUNED + alt-I (pi). This is THE comparator.
  - est-fed (mpcofA), PID and LQI, each with `--alt-integral pi`.
  - All four are scored on the standard reads on ABI 117 (§6).
- **MLP and SF-PPO: RETRAINED on the fresh seeds** (Luiz 21/12 ~10:05 EST). They run s1..s30 on the same seeds as the
  WNN arms, so every comparison is paired. A re-score on the old 5 seeds is not enough.
  - Ids: `mlppsc5_sN` and `mlppssfr_sN` (`registry/mlp_ids.py` pairs `ps` and `pssf`, data in `ctrl167/data`). Each is
    paired with `ps167_twtmmg_bin` sN.
  - The recipes are those of the s1..s5 TR rows, unchanged:
    - MLP (c) 2x555 relu, DAgger, the HP grid and its VAL rule: `mlp_trainer --pair ps --arm c5 --seed N` (the mlptrc5
      recipe);
    - SF-PPO 3x256 ELU+LN on obs `sf`, the SimpleFlight code reward, the FINAL checkpoint at the declared 15,000
      iterations: `ppo_trainer --pair pssf --arm r --seed N --iterations 15000` (the mlptrsfr recipe).
  - The size stays 2x555, the TR-compact equal-memory size of the CTRL-108 row. It is not re-sized to the paper-set
    winners.
  - **They fly in the spec as `[[rival]]` rows** in the driver's light lane (`experiment/rival_lane.py`):
    - rival sN starts once `ps167_twtmmg_bin` sN is `.done`;
    - seed-major, one at a time, nice 19, not counted against the 2 heavy slots;
    - on rc=0 the lane writes `MLP <id> TRAIN done (<N> min)` to runs.log and scores the id (all-in + mocap, pos
      non-failed, track all / nom).
  - The old TR-paired rows (`mlptrc5`, `mlptrsfr`, s1..s5) stay in the ABI-117 re-score as history and a continuity
    check. The paper's rival rows are the retrained ones.
- **DWC (CTRL-168):** paired with the base arm `ps167_twtmmg_bin`.
  - Wiring: `registry/mlp_ids.py`, with `PAPER_SET_ARM = "ps167_twtmmg_bin"`, `PAPER_SET_SEED_TOKEN = "ps167"`,
    `PAPER_SET_SEEDS = 1..30`. B2 carries its own `seeds = 1..10`.
  - Ids: `mlpdwcb1_s1..5` and `mlpdwcb2_s1..5`. **Amendment 23/12/2026 (Luiz): n = 5 for every DWC row** (was 30 / 10), decided
    before any paper-set DWC was scored. The WNN arms, MLP and SF-PPO stay at n = 30.
  - The largest DWC, `mlpdwcb1x_s1..5` (CTRL-181): one declared config, flown by `scripts/ctrl181_dwc_large.sh`.
  - **They fly in the same light lane as `[[rival]]` rows** (one training at a time, each waiting on its paired
    `ps167_twtmmg_bin` sN, each scored as it finishes):
    - `dwcb1grid`, s1..s3: `dwc_trainer dagger --hp grid`, the 4 configs of `dwc/dwc_hp_grid.py` (lr 3e-4 / 1e-3 x
      4 / 16 epochs). VAL only: nothing is scored (`score_ids = []`).
    - `dwcb1pick`: runs once every grid seed is done. `dwc_trainer pick` applies the pooled-VAL rule, writes
      `dwcb1_pick.yaml` and deploys the picked config as `mlpdwcb1_s1..3`. Only those three heads are then scored on TEST.
    - `dwcb1`, s4, s5: `--hp fixed`. It starts only after the pick step is done AND `dwcb1_pick.yaml` exists.
    - `dwcb2`, s1..s5: `dwc_trainer sac --device mps`, the GPU job. It starts only while no IDS flow runs.
  - Tested in `tests/control_bench_ctrl167_seed_base_test.py::test_dwc_gates_grid_pick_fixed_gpu`.
  - The trainers run from the live venv (torch 2.10) once the freeze's controller wheel is installed (§8).

## 6. Reference rows and Crazyflow

- **References:** one folder, `logs/controller/ctrl176/{allin,track}`, controller ABI 117 / 118 (the same results: CTRL-177).
  - CTRL-176 scored the all-in and track `all` rows. Two gaps were found and scored on ABI 118 on 22/12: track `nom` for the four
    references, and PID / LQI with `--alt-integral pi` (`paper-refs` lines of `rescore.log`).
  - The s1-s5 MLP / SF-PPO rows are history; they have no track `nom` row on this ABI, and the paper does not use them.
- **The set is flown and read with `ALLIN_DATA` and `TRACK_DATA` pointing at that folder.** Without them the scorers and tables use
  `ctrl83` / `ctrl101`, which hold older-ABI reference rows, and would show those without a warning.
- **Crazyflow (CTRL-172's bench):** the 4 arms, MLP, SF-PPO and the classical rivals fly it after their own-simulator read, on
  the GPU (rivals on the CPU twin). Cells and rules come from CTRL-172's prereg (no sealing: results are read as they land, amendment A3); what the pilot teaches goes in before the
  freeze. DWC flies it like the MLP
  (CTRL-168, 22/12: same head slot, Metal == CPU on every plant, `tests/test_ctrl168_dwc_crossflow.py`).

## 7. Stop and report rules

- **The read is TEST only.** That means the 35 units, the standard all-in 10 s + mocap, pos over the non-failed
  episodes, and the figure-8 track `all` / `nom` at T = 15 / 5.5 / 3.5.
  - The triple err / stable / steady is always reported, with pos beside it.
  - The in-run END line is a VAL figure and is never reported.
- **A run is done when it is scored, not at its END line.** The driver scores each run in its own flow right after
  END rc=0.
- **n = 10 early read:** reported as soon as s1..s10 of every arm, of MLP / SF-PPO, and of DWC B1 / B2 are scored. It is the
  standard table (means over the scored seeds, n column) plus the track read. It is a REPORT, not a decision point:
  - no arm is dropped or added;
  - no recipe or selection changes;
  - nothing stops early on results.
- **n = 30 submission:** the same reads over s1..s30 per arm. QUAD and BINARY are shown side by side, never one as
  "the ablation". Statistics and claims go to the experiment-design specialist before they are written up.
- **The queue stops only for these reasons:**
  - Luiz's word: `touch logs/controller/ctrl167/stop`, or `stop_after_s<N>`.
  - The attempt-3 rule: a run that fails 3 times with the same failure is DEFERRED and reported as missing. It is never
    replaced by another seed.
  - Memory: the controller is the sacrifice, never the IDS worker.
- **No main comparison is named** (Luiz, 22/12): the set is there to find out which version is best. All 4 arms are therefore
  reported side by side against every rival, never only the winner.
- **No arm changes after launch:** Luiz fixed the arms before any fresh seed flew.

## 8. Launch checklist (checked 22/12/2026 at the freeze)

1. The CTRL-172 pilot is read for the WNN arms, MLP, SF-PPO and the classical rivals, and the three CTRL-170 re-flights are done.
   The pilot's DWC B1 / B2 heads are still training: they share the GPU with the first runs of the set. That changes speed only, so
   the slot measurement of §3 counts only walls taken after they finish (the set stays at one slot until then).
2. CTRL-174, CTRL-177 (one tilt formula, no result change) and this branch are merged into main.
3. In the spec: `lineage.tree` = `git rev-parse HEAD:src/wnn/control` of that main; `abi` and `parent_abi` = its `EXPECTED_ABI`.
   355feb44, ABI 118: checked again at the freeze.
4. DONE 22/12: the ABI-118 wheel is in the live venv (the old one is kept in `wnn7/site102_live_backup`); §6 has no missing
   reference row.
5. DONE 22/12: the smoke. Both QUAD arms (pop 2, 1000 steps, 32 neurons, seed 5550001, units outside the TEST set) ran grid, GA,
   stage-select and the winner save, rc=0. The MLP trainer (`--pair tr`, shrunk) trained, selected on VAL and saved, rc=0.
   The SF-PPO trainer (`--pair trsf`, 6 iterations, 64 envs) trained, ran its VAL check and saved, rc=0.
   Not covered: the trainers under the driver's own lane (DWC's trainer is running for the CTRL-172 pilot).
6. DONE 22/12: Luiz froze this doc. Then commit, and fly the spec from the main checkout with `ALLIN_DATA` / `TRACK_DATA` set (§6).

## 9. Raised (not fixed here)


None open.

## 10. Amendment, 26/12/2026 (~15:05 EST): the set is stopped

Luiz's ruling: the paper's direction is now the teacher-free controller R3 (CTRL-170), so these teacher-trained runs will not be
part of the paper. ICML 2027 is no longer the target for now; if R3 closes its gap to MPCOF in time, it is a bonus.

- **How it stopped:** the stop file `logs/controller/ctrl167/stop` was set, then run 43 (TWTMMW2 BINARY s11) was ended with
  SIGTERM (`END rc=143`, 50 minutes in, no result). No other run was cut.
- **What stands:** 42 of 120 WNN runs are scored: s1-s10 of all four arms, plus TWTMMG BINARY and QUAD s11. All files are kept.
- **Rivals:** the DWC SAC training s3 was already in the air. It finishes and is scored, because SAC has no teacher and is
  therefore a fair rival of R3. No MLP or SF-PPO seed starts after it.
- **Still flying, on its own launcher:** the largest DWC (`mlpdwcb1x_s1..5`, CTRL-181), second priority behind the R3 gap.
- **The stop was not made on a comparison between the arms of this set.** No arm was picked or dropped by it.
