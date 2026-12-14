# CTRL-152 "stiff teacher": the teacher's position loop 1 → 2 rad/s on TRPL2H5OTB10TWTM — preregistration (13/12/2026)

**Status: FROZEN 13/12/2026 07:36 EST — Luiz: "ok, let's freeze" (D1 = B, D2 = W 2).** Luiz asked for it on 13/12/2026 at about 02:15 EST: "prereg the
STIFFER-TEACHER lever NOW (no need to wait for A1/A2 results)". The driver refuses a live start until this line reads
FROZEN. **D1 and D2 were decided by Luiz on 13/12/2026 at about 07:00 EST (§8): D1 = option B, D2 = one arm at
W = 2.** Option B is built (§2), and the dry-run passes with it.

- Plane: CTRL-152 (792afa71-55ab-45ec-80a7-2e53b6d80bf6). Spec: `experiments/controller/ctrl152.toml` ('C152Q' lines).
- Branch: `ctrl152-stiff-teacher`, taken off `origin/ctrl149-inner-cuts`.
- Diagnosis: `docs/ctrl_xyz_precision_gap_sfppo.md` (flight-dynamics, commit 87ffb6f48), lever 1 of §8.
- Base: TRPL2H5OTB10TWTM (`l2bnmp_mocap_trpl2h5otb10twtm`, CTRL-145 2b, ADOPTED 12/12, flown on ABI 89).
- **This is a new training lineage.** The teacher's labels change, and so does the meaning of the student's
  tilt-reference inputs. The parent is TWTM's recipe plus the teacher flag.
- **Wheel:** controller ABI 97, from a private site `/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site97_ctrl152`.
  - The wheel is built with `maturin build` and unpacked into the site. It is never installed into the shared venv,
    because DEPLOY-1212 is armed.
  - ABIs 95, 96 and 98 are reserved for CTRL-147, CTRL-150 A2 and CTRL-151 A3.
- **Setup:** n=3, seeds s1..s3, seed-major. Each run is paired with TWTM sN. `--num-eval-folds 5`, no memory stage
  (as the base).
- **Model-free (standing rule):** the change sits in the teacher's labels only. The student has no observer and no
  MPCOF part, and its inputs keep the same features, ladders and bit count. Only the ω inside the existing
  tilt-reference input changes.

## 1. Where the 1 rad/s lived (before this branch)

- **The law.** `controller/position_loop.rs` implements `a_des = ω_n²·e − 2ζω_n·v`, then the tilt inversion with b_xy = g
  and the clamp. ω_n was never a flag:
  - `RewardGatedConfigPacked.pos_omega` exists, but its pyo3 default is 1.0 and no Python caller ever passed it;
  - `EpisodeConfig` had no field for it, and `tilt_ref_shape()` read `getattr(self, "pos_omega_n", 1.0)`;
  - the scorers' `pos_omega` kwargs also default to 1.0.
- **One number, four jobs.** In the trainer (`episode_regime.rs`), `cfg.pos_omega` fed all of these:
  1. `pos_loop_for` — the teacher's position loop. This covers the DAgger label cascade (MPCOF privileged, CTBR) and,
     through `track_law_for`, the tracking law (ff + the same PD). The calibration sampler, the MEMORY recorder and
     `att_bias_pred` fly it through `OuterLoops::for_cfg`;
  2. `att_err_ref_for` — the G5 attitude-error reference (DAgger gate, per-round checkpoint, L4 priority);
  3. the student's `obs_tilt_ref_err` law, which `validate_train_regime` requires to equal the config's loop;
  4. in `score_classical_baseline`, BOTH the rival's flown loop (`dagger_train.rs` "mirrors pos_loop_for") AND its G5
     reference (`stage1_extras`).
- **WNN scorers.** In `score_controllers_cpu` / `_metal` / stage1, `pos_omega` is the G5 reference only. The WNN has
  no position law of its own; its tilt-reference input law travels inside the controller.
- **Not shared.** The altitude-integral `pi` law is separate. It reshapes the altitude PD (ω_z = 2, `altitude_pd.rs`)
  and never reads the horizontal ω. `track_law.rs` takes the PositionLoop from `pos_loop_for`, so it follows the
  teacher.

## 2. Design (ABI 97, flag off = ABI 94 bit-identical)

The flag is named by its meaning: `--teacher-pos-omega W` (`EpisodeConfig.teacher_pos_omega`, dashboard key
`controller_teacher_pos_omega`). It splits the teacher's ω from the reference's ω:

| consumer | flag off | `--teacher-pos-omega 2` |
|---|---|---|
| teacher loop + tracking law (DAgger labels, calibration sampler, MEMORY recorder): `pos_loop_for` → `cfg.teacher_omega()` | 1 | **2** |
| student `--obs-tilt-ref-err` law (`EpisodeConfig.tilt_ref_shape()`, enforced in Rust by `validate_train_regime`) | 1 | **2** |
| trainer G5 reference (gate, checkpoint, L4 priority): `att_err_ref_for` → `cfg.pos_omega` | 1 | 1; **2 with `--train-err-ref teacher` (option B)** |
| the run's own WNN scorers' G5 reference (GA search, VAL stage-select, in-run TEST) | 1 | 1; **2 with option B** |
| THE READ (control_bench track.py / allin / allin_pos / every probe, through `stress_cells.apply`) | 1 | **1, always** (the read resets `train_err_ref` to fixed) |
| the added own-law column (`ALLIN_ERR_REF=own`, stages `track:*+own`, `allin+own`, cache `+ref-own`) | (= err°) | 2 |
| classical rivals flown in-run (classical_baseline.py: "the rival rides the same cascade the WNN's teacher does") | 1 | 2 flown; reference 1 (A) or 2 (B) |
| the standard MPCOF reference row (B88 + pi, built from `l2bnm_s1`) | 1 | 1, unchanged |

**Option B (`--train-err-ref teacher`, `EpisodeConfig.train_err_ref`, dashboard key `controller_train_err_ref`).** It is
refused without `--teacher-pos-omega`, where it would be inert, and with `--att-err-ref level`. Nothing in it is
computed in Python:
- the reference attitude, the tilt-reference law and every err / steady / stable / fitness term are computed in Rust:
  `att_err_ref.rs` builds `AttErrRef::tilt` → `position_loop.rs` from the ω it is given, on the CPU scorer and the
  trainer, and the Metal kernel reads the same law through `gpu_shape()` uniforms;
- Python passes one scalar: `pos_omega` to `RewardGatedConfigPacked` and to `score_controllers_cpu` / `_metal`, and
  `pos_omega_n` to `score_classical_baseline`. These kwargs existed in Rust since ABI 32 / 51 and defaulted to 1.0;
- pinned in Rust: `tpo_err_reference_at_w_cpu_matches_gpu` (CPU scorer == Metal at reference ω = 2, the reference
  reaches both sides, and the flight is bit-unchanged) and `tpo_trainer_gate_at_w_cpu_matches_gpu_walk` (GPU walk ==
  CPU walk with the gate at ω = 2, QUAD_WEIGHTED and BINARY, and the gate reference reaches the trainer);
- tested in Python (`test_option_b_selection_reference`): the run passes 2, THE read passes nothing (= 1), and the
  own-law read passes 2.

**Rust** (`controller/`):
- `RewardGatedConfigPacked(teacher_pos_omega=0.0)` plus a getter. `teacher_omega()` and `validate_teacher_pos_omega()`
  accept 0 (off) or a finite ω > 0, and refuse it without translation and xy_offset > 0, where it would be inert.
- `pos_loop_for` flies `teacher_omega()`, and the student-law check compares against it.
- `score_classical_baseline(teacher_pos_omega=0.0)`: `rival_flown_omega` sets the flown loop, while `pos_omega_n` stays
  the reference. The row-B cargo probe reads a fixture key `teacher_pos_omega` (absent ⇒ 0).

**Python:**
- `EpisodeConfig.teacher_pos_omega`, `teacher_pos_omega_kwargs()` and `teacher_omega()`;
- `_train_asym_kwargs` (every training host);
- `classical_baseline._stage1_fields`;
- phased_ga `--teacher-pos-omega` with an argv refusal and a `[TEACHER-OMEGA]` header line;
- `_accel.EXPECTED_ABI = 97`;
- `track.py --rival-teacher-omega W`, the fairness re-score of a rival row (cache `+tpo-W`).

**Tests:**
- `controller/ctrl152_teacher_omega_tests.rs`, 7 tests:
  - off = `teacher_pos_omega == pos_omega` bit-for-bit (trainer cells + stats, with and without the student law; rival
    row);
  - the teacher moves and the reference stays;
  - a student law ≠ the teacher's is refused;
  - the refusals;
  - **GPU walk == CPU walk** under ω = 2 (QUAD_WEIGHTED and BINARY);
  - **CPU scorer == Metal kernel** for an ω = 2-law student on the ω = 1 reference, with the law reaching both sides.
- Full `cargo test -p ram_controller --lib --no-default-features`: **775 passed, 0 failed** (36 ignored), every
  earlier flag-off pin included. 9 of the passes are the ctrl152 tests: the 7 above plus the 2 option-B parity tests.
- `tests/controller_ctrl152_teacher_omega.py`:
  - flag off adds no kwarg;
  - flag on changes exactly one EpisodeConfig field (teacher 2 / reference 1 / student law ω 2, rival fields 2 / 1);
  - the refusals, and the registry key.

## 3. Choosing W = 2 rad/s (one arm; physics + non-TEST data only, no TEST number was looked at for this)

1. **VAL data on the label law itself** (`docs/ctrl_gap_after_block9.md` §C.4: MPCOF>rate, est + bias comp, VAL units,
   2 s episodes, 50 ms lag; there ω moved both the flight and the reference):

   | ω_n | fails / 2000 | outcome |
   |---|---|---|
   | 1.5 | 0 | 0 fails |
   | 2 | 1 | hold |dx|,|dy| 0.138 → 0.044 m |
   | 3 | 299 | 85 % stable: "too fast for the attitude loop and the rotor lag" |

   The all-in plant lag is longer (T_e ~ U(0.16, 0.24) s), so ω = 3 can only be worse here.

2. **Loop margin** (critically damped outer PD on a double integrator):
   - crossover ω_c = 2.06 ω_n, nominal phase margin 76°;
   - conservative phase loss counts the plant lag as if it sat in the outer path (in reality the attitude loop
     closes around it), plus 12 ms latency, the 10 ms mocap delay and half the 10 ms CTBR hold.

   | ω_n | PM at T_e = 0.16 s | PM at T_e = 0.24 s |
   |---|---|---|
   | 1 | 55° | 47° |
   | 2 | 37° | 25° |
   | 2.5 | 29° | 17° |
   | 3 | 22° | 11° |

   ω = 2 keeps a usable margin on the slowest airframe. 2.5-3 approach the ω = 3 failure regime of point 1.

3. **Authority** (the T/W ≥ 1.44 floor and the 40° D5 clamp). On the all-in hold (initial |e_xy| ≈ 0.42 m), the ideal
   law's peak tilt is:

   | ω_n | peak tilt |
   |---|---|
   | 1 | 2.5° |
   | 2 | 9.7° |
   | 3 | 21° |

   - SF-PPO's failure mode is a 34-36° initial lunge and then flips at saturation, on T/W 1.44-1.61. ω = 2 stays far
     below it.
   - At 40° the collective must reach 1/cos 40° = 1.31 of hover. That leaves 9 % headroom on a T/W 1.44 airframe, so
     the clamp, not ω, guards the tracking extremes. The clamp is unchanged.
4. **Loop separation.** Altitude flies ω_z = 2 too. These are parallel loops coupled only through cos(tilt): 1.4 %
   thrust at 9.7°. That is not the cascade-separation rule, which applies to position over attitude, and point 2
   prices that rule.
5. **Expected effect size at W = 2.** Static bias scales as 1/ω², so the teacher's 2-6 cm xy offset becomes 0.5-1.5 cm.
   The ideal law's 10 s mean |e| on the hold falls 0.084 → 0.042 m.
   - W = 1.5 halves the effect (1/ω² = 0.44) and tests the hypothesis weakly.
   - A W = 2.5 follow-up is allowed only if W = 2 passes AND its VAL-measured margins allow it. It is not part of this
     freeze.

## 4. Hypothesis and predictions (n=3, paired vs TWTM sN; TWTM numbers are its published TEST rows)

**Hypothesis.** The WNN inherits its teacher's 1 rad/s outer loop. The diagnosis supports this:
- hold closing rate: TWTM 0.26 /s, MPCOF 0.36 /s, SF-PPO 4.1 /s;
- settle below 0.1 m: TWTM 6.5 s, SF-PPO 0.65 s;
- 60 % of TWTM's hold gap to SF-PPO is the 0-3 s approach.

A teacher twice as stiff should teach a student roughly twice as stiff.

1. **Hold (all-in mocap, 35 TEST units × 100 eps).**
   - pos falls from 0.152 / 0.198 / 0.169 m to **≤ 0.10 m on the mean**, and falls on 3/3 seeds;
   - stable is not worse;
   - fails rise by at most +5 per seed.
2. **Mechanism (report-only, hold trace on units 99990101 and 99990121, eps 0-31, the diagnosis scripts).**
   - closing rate up from 0.26 /s to **≥ 0.5 /s**;
   - settle < 0.1 m falls from 6.5 s to **≤ 3 s**;
   - first-2 s peak tilt rises from 6° to about 10° (≤ 15°).

   This is the **transmission check**. If the student's closing rate does not rise while the teacher's labels did, the
   lever did not transmit: imitation or selection absorbed it (see D1). The hypothesis about the teacher is then
   untested, not refuted.
3. **Track (figure-8, all + nom, T = 15 / 5.5 / 3.5).**
   - RMSExy falls at all three T on 3/3 seeds. TWTM's μ is 0.151 / 0.224 / 0.279 m; the T = 15 target is ≤ 0.12 m.
   - The per-episode |xy bias| falls (TWTM 3-9 cm). The teacher's part scales as 1/ω²; the student's part also carries
     the CTRL-148 deadband, so the student's fall is smaller.
4. **T = 3.5 success: the risk.** TWTM is 99.3 % (μ). Required: no worse than −0.5 pp on the mean, and no seed below
   98.5 %. The lowest-T/W quartile of units [1.44, 1.61] is read separately with the fail probe: the SF-PPO failure
   mode would show there first.
5. **err° and steady° (THE read, 1 rad/s) will rise. This is a declared cost of the reference choice.** The own-law
   column (err° against ω = 2, read beside it) is expected to be flat or lower than TWTM's err°, because the student
   tracks the law it learned. Both are measured against the
   1 rad/s tilt reference, and a controller that returns faster than that law asks is charged for it (block 9 §C.3).
   - Ideal-law estimate on the hold: +0.26° of mean err from the reference difference alone, plus attitude-loop lag
     on a manoeuvre four times larger. **Predicted hold err +0.2 to +0.6°** (TWTM 1.053 / 1.468 / 1.509).
   - steady (t ≥ 8 s, e ≈ 0) is about flat.
   - On the track, the charge is ∝ 3·|e|/g while e ≠ 0, so err there rises by an amount that depends on how small e
     gets.

## 5. Judging (whole vector; ADOPT = consistently better in the expected direction, no magnitude bar; Luiz decides)

Read the standard tables, all + nom, T = 15 / 5.5 / 3.5, beside the hold all-in + mocap table. The expected direction:
- **position down:** hold pos, track RMSExy / RMSE3 / MEDxy;
- **robustness held:** T = 3.5 succ, hold stable and fails, trk-stbl;
- **err° up, within the predicted band.**

An err rise inside the §4.5 band is the declared price, not a failure. An err rise above it, or any T = 3.5 loss
beyond §4.4, decides against adoption (the CTRL-121 / 128 / 137 bar). n=3 first; n=5 only if the read is ambiguous.

**Would refute the hypothesis:**
- the transmission check passes (the student's closing rate rises), but hold pos and track RMSExy do not fall on
  ≥ 2/3 seeds. Stiffness is then not what limits the WNN's position;
- or T = 3.5 / weak-T/W failures rise as in SF-PPO. ω = 2 is then already past this airframe's margin.

## 6. Fairness rows (Luiz's rule: MPCOF eq-info is THE comparator; since 13/12 the reference is MPCOF eq-info TUNED + alt-I pi)

New rows go BESIDE the reference row and never replace it. Every row is scored on the SAME 1 rad/s G5 reference.

- **F0 (unchanged):** MPCOF B88 + pi, ω = 1. This is the reference row.
- **F1: MPCOF B88 + pi, flown at ω = 2, CTRL-88 knobs carried (no retune).**
  - Command: `ALLIN_POS_SENSOR=mocap RAYON_NUM_THREADS=2 nice -n 15 python -m wnn.control_bench.scoring.track score
    mpcofB --alt-integral pi --rival-teacher-omega 2 --T 15,5.5,3.5 --cell all`, then the same with `--cell nom`.
  - It runs on the site97 wheel (PYTHONPATH=site97:src). Caches `mpcofB__track_<cell>+pos-mocap-…+ai-pi+tpo-2_*`.
  - Light: CPU, 2-3 threads, nice 15.
  - It can be scored as soon as the box has a free slot (2 heavy runners at most; IDS 7752 and the CTRL-148 phased_ga
    hold both today). It needs no TEST look at the WNN arm.
- **F2: MPCOF + pi retuned at ω = 2 by the CTRL-88 protocol, on VAL only.**
  - The same 160-configuration grid (T_d × q_att × q_rate × l), the same 20 VAL units 1761778187..1761778206 (never
    TEST, never the arm's stage-select units), and row B selects.
  - Selection rule §1.3 unchanged: lowest VAL err with C1 fails / C2 steady +0.010° / C3 pos +0.005 m. The constraints
    compare against **F1's knobs at ω = 2** on the same VAL fixture (the "shipped" point of this grid).
  - It flies + pi (the comparator's law) and is reported ONCE on the 35 TEST units, beside F0 / F1.
    - **Selected on its own law, symmetric with option B.** The VAL fixture flies + pi and ω = 2, and its G5 reference is
    ω = 2 (`pos_omega_n 2`). The WNN arm selects on its ω = 2 law and is read on 1; F2 is tuned on ω = 2 and read on 1.
  - **Tooling (built):**
    - `rival_probe_tests::ctrl152_val_grid`: the CTRL-88 grid code factored into `val_grid()`, unchanged. Both
      CTRL-88 gates still apply: the shipped design lag, and the override identity at the shipped point (an identity
      of the override mechanism, independent of ω). The test asserts that the fixture is the F2 one (teacher_pos_omega 2,
      pos_omega_n 2, alt_integral pi);
    - the fixture key `tuned_knobs` (absent ⇒ CTRL-88 TUNED, bit-identical) makes row B88 of both report probes (track
      and hold) fly the F2 knobs;
    - `control_bench/scoring/rival_variant.py` (RivalVariant: ai / flown ω / knobs) is threaded through rowb / allin /
      track (`--rival-teacher-omega`, `--rival-knobs`, caches `+tpo-2`, `+k-…`);
    - `experiments/controller/ctrl152/f2.py`: `fixture` (fix88's VAL-unit derivation and checks), `run` (cargo),
      `select` (grid88's own `select`, imported, with the comparison point = the B88 knobs carried). It writes YAML to
      `logs/controller/ctrl152/`;
    - CTRL-148's alt-integral re-score of the hold row (origin/ctrl148-mpcof-alti) is merged into this branch, so the
      F0 / F1 / F2 hold rows share one tool.
  - **The F2 TEST report, once, after `select`:** `track.py score mpcofB --alt-integral pi --rival-teacher-omega 2
    --rival-knobs <frozen.yaml knobs>` (all + nom) and `allin.py score mpcofBt --pos-sensor mocap --alt-integral pi
    --rival-teacher-omega 2 --rival-knobs <knobs>`, each with and without `--err-ref own`.
- **Paper wording if adopted:** "the teacher's position law was stiffened to 2 rad/s; the comparator MPCOF is shown
  both at its published 1 rad/s law and at 2 rad/s (knobs carried, and retuned on VAL)".

## 7. Conditional parent (as CTRL-133/134, commit 1fb9b16ef)

If CTRL-149 A1 (TWTMC), CTRL-150 A2 or CTRL-151 A3 is ADOPTED before CTRL-152 flies:
- a dated amendment here, made BEFORE launch, moves `[parent]` to the adopted base (its registry arm, its argv and its
  flags inherited);
- the lineage gate is re-run against that parent's ABI and site;
- the predictions keep their direction, and their TWTM numbers are replaced by the new parent's published TEST rows.

This happens never after a CTRL-152 number exists. If none is adopted, the parent stays TWTM.

## 8. Decisions (Luiz, 13/12/2026 ~07:00 EST: D1 = option B, D2 = one arm at W = 2)

**D1: the reference used for SEARCH and SELECTION (GA fitness, VAL stage-select). DECIDED: option B** (built, §2).

The REPORT reference stays 1 rad/s for every row in both options. The reasoning as it was put to Luiz:
- **The problem with A.** The run's fitness puts 0.62 of its weight on err² + steady (`--fit-weight-err-sq 0.2557
  --fit-weight-steady 0.3580`), both measured against the 1 rad/s law. The GA would then select AGAINST students that
  learned the stiffer law: on the track, every 0.1 m of error costs about 1.7° of "err" for a student that flies ω = 2.
  A null result could then not separate "the student does not inherit" from "selection undid it".
- **Option B.** GA-search and VAL stage-select scorers pass `pos_omega = teacher_omega()`, and so does the trainer's
  own G5 reference (DAgger gate and per-round checkpoint: the trainer config's `pos_omega`). The training objective is
  then internally consistent: imitate the ω = 2 law and be scored on it. Report scoring (track.py / allin, every row)
  stays at 1.
- **The price of B.** The arm then changes two things (teacher and selection reference). Both are the "task law during
  training", so they form one lever, but the attribution is to that pair.
- **"Python only" was wrong wording.** It meant "no new Rust entry point". Every per-step quantity is computed in
  Rust (§2, option B); Python passes the ω.
- **Own-law column (built).** "err° / steady° vs the run's own teacher law" is computed by the same Rust scorers with
  ω = 2 (`ALLIN_ERR_REF=own`, cache `+ref-own`). It sits beside err° and never replaces it.

**D2: the arm. DECIDED: one arm at W = 2** (§3).

## 9. Launch notes (for whoever launches; NOT launched by the author)

- The order is `--dry-run` (passes with option B) → FROZEN → `--gate` (flag-off determinism, ABI 89 TWTM tree vs
  ABI 97 + this tree, TWTM s1) → live.
- One controller run at a time. Never next to a second heavy runner. IDS 7752 is never stopped or paused.
- Do not install site97 into the shared venv while DEPLOY-1212 is armed. The driver flies `new_site` through
  PYTHONPATH.
- The arm's in-run TEST is on the VAL figure. It is NOT the read.

## Amendment 1 — n=5 (Luiz 14/12/2026 ~14:10 EST, after the n=3 read; before any s4/s5 data)

Luiz, on the n=3 readout and the recommendation to adopt: "let's go to n=5". The n=3 read:
- The position precision prediction holds on 3/3 seeds. Hold pos is 0.096 / 0.126 / 0.121 vs TWTM 0.152 / 0.198 / 0.169 m.
  Track RMSExy is lower at every T on every seed. The means are 0.056 / 0.115 / 0.153 vs 0.151 / 0.224 / 0.279 m at T=15/5.5/3.5.
- Hold attitude depends on the seed. err is 2.097 / 1.570 / 1.274 vs 1.053 / 1.468 / 1.509 deg. steady is 1.781 / 1.087 / 0.714 vs
  0.738 / 1.211 / 1.209 deg. s1 is worse on both, s2 is mixed, s3 is better on both.
- Fails: T=3.5 has 37 / 19 / 8 vs 33 / 13 / 24, with a lower total (64 vs 70). T=15 has 1 / 3 / 1 vs 0 / 0 / 1. Hold has 1 / 1 / 0 vs 0 / 0 / 0.
- The strict track err at T=3.5 is 10.37 vs 7.84 deg (MPCOF 9.59).

**Extension:** TWTM s4/s5 already flew on ABI 99 in C149X (CTRL-149 Amendment 1), so only TWTMW2 flies s4 and s5.
- Each run is built from the flown s1 recipe with `--base-seed 31337000+s` (`[parent] seed = 1`).
- Same flags, same ABI 99, same lineage verdict as C152Q.
- Spec `experiments/controller/ctrl152_n5.toml`. The run lines are tagged 'C152X'.
- Queue: after C150Q. C150Q had already passed its launcher's wait and was in its lineage gate when Luiz answered, so it was not stopped.

**Unchanged:** the read and the adopt rule (§5) are the same, now on n=5, paired vs TWTM s1..s5. They cover the whole vector:
hold all-in + mocap, and track all + nom at T=15/5.5/3.5, plus the own-law column.
