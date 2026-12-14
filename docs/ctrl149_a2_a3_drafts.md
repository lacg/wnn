# CTRL-149 follow-ups A2 (twin un-dilution) and A3 (hold in stage-select): DRAFTS (13/12/2026)

**Status: DRAFT — not frozen, not specified, no code.** A2 is queued after A1 (`docs/ctrl149_inner_cuts_prereg.md`).
A3 is a search-config change, so Luiz must approve it before anything is written. Source: `docs/ctrl_hold_attitude_gap_twtm.md`
§1, §4 (cause 2) and §5 (levers 2-3).

## A2 "twin un-dilution" (prereg draft)

**Cause addressed (diagnosis cause 2).** OT (CTRL-132) added 9 outer-twin rows (gyro_x/y, roll/pitch_err, roll/pitch_i,
acc_x/y, vz), taking the layout from 28 to 37 rows.
- Each of the 256 output neurons still samples 24 address bits, now from 370 bits instead of 280. A neuron is therefore less likely to carry the inner gyro/att bits that damp the loop.
- The lineage agrees: hold steady went TRPL2H5O 0.511 → OT 1.499 → OTB10 0.984 → TWTM 1.053.
- The steady 1-10 Hz term on the same TEST units and episodes went 0.41 (O) → 0.89 (OTB10) → 1.14 (TWTM).
- The capacity arms that re-dilute moved hold the right way: N384 0.796 and N512 0.687 steady. They were NOT ADOPTED on T=3.5 tracking, not on hold.

**Hypothesis.** The inner damping bits are under-sampled since OT. Restricting the twin rows to a subset of the neurons in each
axis bank restores the per-neuron odds of sampling the inner rows. The remaining neurons keep the high range that T=3.5 needs.
This recovers the O-level damping without the N384/N512 capacity cost.

**Design options (ranked):**

1. **A2a — per-neuron twin share (recommended).** A new receptive-field option, `--rf-twin-share F` (semantic name, e.g. 0.5).
   - In each axis bank, the first ceil(F·n_bank) output neurons (by rank) may wire twin rows. The others have the twin rows masked out of their feature mask, exactly as `--drop-features` masks a row.
   - Same 37 rows, 256 neurons, 24 bits, so cells and FPGA size are unchanged.
   - **Code.** The masks are enforced in Rust (`ram_controller.arch_project_receptive_fields`, called from `recurrent_genome._project_receptive_fields`). The feature mask is per bank today, so it must become per neuron (or per neuron-rank class), and the GA connection mutation must respect it. That makes it a **controller ABI bump**: 96, or 97 if 96 is taken by the MPCOF alt-integral rival. It needs CPU/GPU parity in `cargo test -p ram_controller --lib --no-default-features` and flag-off identity (F = 1.0 or unset = byte-identical).
   - Estimate: about one agent-session of Rust + Python + gate.
2. **A2b — twins only where the tracking needs them (no code).** Change the `--obs-outer-twins` value to drop the groups that carry no T=3.5 load.
   - Which groups those are would be decided from the CTRL-132/136 satobs reads: candidates are atti and vz. That lowers the row count from 37 toward 33.
   - Cheap, because it is a flag value. But it is a different lever: it removes range rather than un-diluting it. It risks repeating OT's T=3.5 gain loss, which is why it ranks second.
3. **A2c — N384 with twins on gyro/att only** (the diagnosis' alternative). It pays the N384 capacity cost (cells, T=3.5), which is exactly what was not adopted. Not recommended.

**Prediction (A2a, F = 0.5, n=3 paired vs TWTM sN, or vs the A1 base if A1 is adopted):**
- The steady 1-10 Hz term moves back toward the O level of about 0.4 deg.
- Hold steady and err go down on 3/3 seeds.
- T=3.5 success and RMSExy are held, because half of each bank still sees the twins.
- Refuted if the 1-10 Hz term does not move while the inner-bit sampling share per neuron demonstrably rises (count from the genome).

**Order.** A2 runs after A1 reads out.
- If A1 is adopted, A2 stacks on A1, with the parent = the A1 arm.
- If A1 is ambiguous, A1 + A2 combined can fly as one arm (the diagnosis' suggestion).
- If A1 refutes relay quantization, A2 becomes the primary lever.

## A3 "hold in stage-select" (design note for discussion; CTRL-127 lever 4, never flown)

**→ Luiz 13/12 ~02:15 EST "A3 go, with the 1-10 Hz wobble": now CTRL-151, prereg `docs/ctrl151_hold_select_prereg.md`
(metric = the 1-10 Hz steady tilt wobble in Rust, ABI 98; combination = equal-weight rank sum).**

**What it changes.** Stage-select picks each stage's winner from the candidates (`--val-units 20`, `--select-tail p99`) on
the VAL figure-8 tracking read only. A3 adds a hold term computed on VAL hold episodes, for example the hold steady, or
the 1-10 Hz tilt rms. A genome that tracks well but limit-cycles in hover then stops winning the selection.

**Concretely:**
- It adds a hold read per candidate on the **VAL** units (the same `--val-units` draw, hold episodes of the training plant + mocap, 10 s).
- It folds that read into the selection score: either a fixed-weight sum, or a lexicographic rule such as "tracking p99 within ε, then the lowest hold steady". The form and the weight would need freezing.
- Selection cost rises by roughly one hold rollout set per candidate: tens of seconds per stage, which is minor next to GA time.
- Training, fitness, the GA and the ladder are all untouched. It is selection only.

**Leak / val considerations:**
- Selection must stay on **VAL** seeds only. It must never touch the 35 TEST units: no `--test-seeds` unit inside stage-select, and the hold read must not be the all-in TEST cache.
- A val number tunes. It is never reported, and never shown next to a TEST number without a label.
- The hold term's weight is itself a tuning knob. Choose it once before the run (prereg) and do not adjust it after seeing TEST.
- Selection on hold can only pick among genomes the GA produced. It cannot create damping the ladder does not encode, so it ranks behind A1 and A2. It also trades tracking selection pressure, so the risk is a T=3.5 loss, which is the known non-adoption pattern.
- The CTRL-121 precedent (a T=3.5-aware re-pick, NOT ADOPTED, tail/hover worse) shows that selection-only changes can move the vector the wrong way. A3 needs the full A/B, not a re-pick on existing runs.

**Decision for Luiz:** go / no-go on A3 as a search-config change. If go:
- Choose the hold metric: steady (simple, already a scorer quantity) or the 1-10 Hz tilt rms (closer to the mechanism, needs a VAL trace).
- Choose the combination rule.
- Then it gets its own story, prereg and n=3 arm.
