# CTRL-167: the paper set (ICML 2027, sim only)

**Status: DRAFT (21/12/2026), not frozen.** Luiz confirmed the arms on 21/12/2026 ~09:20 EST. The live driver refuses
to start until this status line says FROZEN. Before that, two things must happen (§8): the CTRL-173 GPU strict-FP fix
must merge into main (expected controller ABI 114; 113 went to CTRL-172 arm B, 8355714cf), and the reference and rival rows must be re-scored on that code (§6).

Spec: `experiments/controller/ctrl167_paper.toml` (log tag `C167P`). Driver:
`python -m wnn.control_bench.experiment experiments/controller/ctrl167_paper.toml [--dry-run | --score-only]`.

## 1. Arms and pairs

The paper set has four recipes. Each one flies as a QUAD + BINARY(+vote) pair (Luiz, 20/12), so there are 8 arms.

```
class            recipe     story      role                    registry arms (BINARY | QUAD)
attitude-strong  TWTMMG     CTRL-159   THE base                ps167_twtmmg_bin  | ps167_twtmmg_quad
attitude-strong  TWTMM      CTRL-157   the previous base       ps167_twtmm_bin   | ps167_twtmm_quad
position-strong  TWTMMW2    CTRL-161   THE contender           ps167_twtmmw2_bin | ps167_twtmmw2_quad
position-strong  TWTMW2     CTRL-152   the earlier contender   ps167_twtmw2_bin  | ps167_twtmw2_quad
```

**The flag sets are the flown ones. None was reconstructed by hand.**

- Every arm is built from ONE parent: the flown TWTM s1 argv (registry `l2bnmp_mocap_trpl2h5otb10twtm` s1, ABI 89).
- On top of that, each arm adds exactly the flags its own flown s1 argv carries beyond TWTM s1. This was checked on
  21/12 against the four flown `.out` argvs: nothing is removed and nothing changes. These deltas are the ones in
  ctrl157, ctrl159, ctrl161 and ctrl152.toml:
  - TWTMM adds `--obs-mid-twins gyro=0.026:0.8,att=0.00785:0.0436`.
  - TWTMMG adds the same mid twins and `--select-hold gate`.
  - TWTMMW2 adds the same mid twins, `--teacher-pos-omega 2` and `--train-err-ref teacher`.
  - TWTMW2 adds `--teacher-pos-omega 2` and `--train-err-ref teacher`.
- Verified with the driver's own builder: each `_bin` arm's s1 argv equals its recipe's flown s1 argv in every
  segment except `--base-seed` (the fresh seed) and the save paths.
- **BINARY (`_bin`)** is the recipe as flown: `--memory-mode BINARY --write-rule vote --vote-share 0.1`. The decode
  defaults to antagonist.
- **QUAD (`_quad`)** is the same recipe plus `--memory-mode QUAD_WEIGHTED` and `--output-decode antagonist`, with
  `--write-rule` and `--vote-share` removed (QUAD refuses the vote, because its nudge already tallies). This is the
  CTRL-170 pairing: only the cell granularity differs, and the decode topology stays the same.
- **The QUAD arms have never flown on this lineage.** The dry run resolves all 240 runs with only the arm flags
  differing from the parent. Feasibility (memory, wall time, stage-select) is unknown until QUAD s1 flies.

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
- **n = 10** is reported early, as soon as s1..s10 of all 8 arms are scored.
- **n = 100** comes later. Extend `seeds` in the spec (an amendment of this doc). Runs already done are skipped, and the
  pinned tree must be the same (§8).
- **Order:** seed-major. Within each seed the order is TWTMMG bin, quad, TWTMM bin, quad, TWTMMW2 bin, quad, TWTMW2 bin,
  quad, so each QUAD/BINARY pair flies side by side.
- **Slots:** `slots = 2`.
  - The driver keeps up to 2 runs in the air. It counts heavy runners on the box: phased_ga, teacher-free, and running
    IDS flows (one `flow_runner` per flow).
  - While IDS flow 7775 runs, only one controller run flies. After 7775 ends, two fly, because the IDS queue is held
    for this set (Luiz 20/12; release only on his word, with `/resume` in id order).
  - With `slots = 1` (every spec before this one), the driver behaves exactly as before.
- **Runtime per run:** taken from the TWTMMG s1..s3 walls (155-164 min with one slot). Two concurrent runs share the
  CPU, so per-run wall time will be longer.

## 4. Device

- **WNN arms (phased_ga): the GPU scorer is required.** `--select-tail p99` reads per-episode rows that only the Metal
  scorer exports. With `WNN_CONTROLLER_GPU_EVAL=0`, stage-select raises a `HoldoutScoringError`. Every flown parent
  trained with the GPU scorer. Luiz's IDS hold was conditional on the controllers using the GPU.
- **Post-run scorers (all-in, track): CPU** (`WNN_CONTROLLER_GPU_EVAL=0`, which the driver's child env sets).
- **DWC trainers: `--device auto`.** The gpu_gate uses MPS only while the GPU is idle, and the CPU otherwise.
- **Settled (21/12 ~10:05 EST):** IDS flow 7775 has ended and the worker is idle (held), so the WNN arms train on the
  GPU scorer.

## 5. Rivals and references in the set

- **References:**
  - MPCOF eq-info TUNED + alt-I (pi). This is THE comparator.
  - est-fed (mpcofA), PID and LQI, each with `--alt-integral pi`.
  - All four are scored on the standard reads after the CTRL-173 merge (§6).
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
  - The old TR-paired rows (`mlptrc5`, `mlptrsfr`, s1..s5) stay in the plan (b) re-score as history and a continuity
    check. The paper's rival rows are the retrained ones.
- **DWC (CTRL-168):** paired with the base arm `ps167_twtmmg_bin`.
  - Wiring: `registry/mlp_ids.py`, with `PAPER_SET_ARM = "ps167_twtmmg_bin"`, `PAPER_SET_SEED_TOKEN = "ps167"`,
    `PAPER_SET_SEEDS = 1..30`. B2 carries its own `seeds = 1..10`.
  - Ids: `mlpdwcb1_s1..30` and `mlpdwcb2_s1..10`.
  - B1 sN and B2 sN start once `ps167_twtmmg_bin` sN is `.done`, because they train under that run's argv.
  - The trainers run from `venv-dwc` with the post-CTRL-173 controller wheel unpacked (`WNN_CTRL_SITE`). The output is
    appended to `logs/controller/ctrl48/runs.log` so the `TRAIN done` line reaches the score-only `wait_for`.

    ```
    # B1 (n = 30): the D3 grid on s1-s3, the pooled VAL pick, then FIXED for s4-s30
    for N in 1 2 3: python -m wnn.control_bench.rivals.dwc_trainer dagger --seed N --hp grid --device auto
    python -m wnn.control_bench.rivals.dwc_trainer pick          # dwcb1_pick.yaml; s1-s3 deploy the picked config
    for N in 4..30: python -m wnn.control_bench.rivals.dwc_trainer dagger --seed N --hp fixed --device auto
    # B2 (n = 10): SAC + EFD, the paper's 1M steps, the final checkpoint
    for N in 1..10: python -m wnn.control_bench.rivals.dwc_trainer sac --seed N --device auto
    # scoring (spec [[controller]] entries, each waits for its TRAIN done / 'picked config' line)
    python -m wnn.control_bench.experiment experiments/controller/ctrl167_paper.toml --score-only
    ```

  - The DWC trainers are light runners: 2 threads, nice 10, one at a time. They are not counted against the 2 heavy
    slots. B2 on the CPU (busy GPU) is about 35 h per seed, against about 9 h on MPS.

## 6. Re-score plan (b): the reference and rival rows on the CTRL-173 code

- **When:** after the CTRL-173 merge, and before the first paper-set run.
- **Where it runs:** from the merged main checkout, with the post-CTRL-173 wheel unpacked (never installed into the live
  venv).
- **Output:** scratch caches only. The live caches stay untouched until the comparison below.

```
R=/Volumes/20260401-WDBlack-SN850X-2TB/src/ctrl/167/rescore ; SITE=<unpacked post-CTRL-173 site>
E="ALLIN_DATA=$R/allin TRACK_DATA=$R/track ALLIN_POS_SENSOR=mocap WNN_CONTROLLER_GPU_EVAL=0 RAYON_NUM_THREADS=2 WNN_CTRL_SITE=$SITE PYTHONPATH=$SITE:<main>/src"
# 1. references, all-in 10 s + mocap (mpcofBt = row B TUNED, the cargo probe)
for k in mpcofBt mpcofA pid lqi: env $E nice -n 15 python -m wnn.control_bench.scoring.allin score $k --pos-sensor mocap --alt-integral pi
# 2. references, figure-8 track (mpcofB = row B88 TUNED in the track probe)
for k in mpcofB mpcofA pid lqi; for c in all nom: env $E nice -n 15 python -m wnn.control_bench.scoring.track score $k --T 15,5.5,3.5 --cell $c --alt-integral pi
# 3. MLP (c) 2x555 and SF-PPO 3x256, the old TR-paired s1-s5 (history / continuity; the paper rows are retrained, §5)
for k in mlptrc5_s{1..5} mlptrsfr_s{1..5}:
	env $E nice -n 15 python -m wnn.control_bench.scoring.allin score $k --pos-sensor mocap
	env $E nice -n 15 python -m wnn.control_bench.scoring.allin_pos $k --horizon 10
	for c in all nom: env $E nice -n 15 python -m wnn.control_bench.scoring.track score $k --T 15,5.5,3.5 --cell $c
```

- **Comparison:** each scratch summary `.yaml` against the live cache of the same name in `ctrl83/data` and
  `ctrl101/data`, on stable, err, steady, pos, fails and the track RMSE.
  - Expectation, NOT a result: these rows are CPU-scored and CTRL-173 changes the Metal path, so the rows should
    reproduce bit for bit.
  - If they are identical, the live rows stand, labelled "re-scored on the CTRL-173 ABI, identical".
  - Any difference is reported in full. The scratch cache replaces the live one only on Luiz's word.
- **Gap that stays a gap:** the rival `+ai-pi` all-in rows have no pos-over-non-failed, because `allin_pos` has no
  `--alt-integral`. The tables show `?` there today.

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
- **No selection on TEST:** the arms were fixed by Luiz before any fresh seed flew.

## 8. Launch checklist (TODO; nothing launches before every item holds)

1. **The box is free:** no `ctrl172_pilot` and no `e1_launcher`. Then merge in this order:
   1. CTRL-173 (ABI 114);
   2. CTRL-174 (the teacher-free importer, already rebased under this branch);
   3. this branch.
2. After CTRL-173 is in main:
   - set `lineage.tree` in the spec to `git rev-parse HEAD:src/wnn/control` of that main;
   - check that `abi` and `lineage.parent_abi` (114) equal the merged `EXPECTED_ABI`.
3. Re-score plan (b) run and compared (§6).
4. The post-CTRL-173 controller wheel is installed in the live venv at a quiet point. The driver checks the installed
   ABI and .so sha before every run.
5. A plumbing smoke of one QUAD arm and one rival trainer at a tiny budget. It is not a run and not a result.
6. Luiz freezes this doc. Then commit, and fly the spec from the main checkout.

## 9. Raised (not fixed here)

- The DWC trainings stay a manual campaign (§5 commands; scored through the spec's `[[controller]]` entries). The s1..s3
  grid followed by `pick` does not fit the one-command-per-seed rival lane. B1 s4..s30 and B2 could join the lane later.
