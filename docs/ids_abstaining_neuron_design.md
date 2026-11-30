# Abstaining neurons — design options for discussion (IDS-77 lever 1, 30/11/2026)

**Status:** design only. No code, no flows. CLAUDE.md requires a discussion before new neuron semantics.
**Evidence:** `docs/ids_unswr_fuzzers.md` (IDS-84) and `docs/ids_unswr_gap_e_vs_rf.md` §2–3. All numbers are VAL.

## The idea

A neuron that has seen its address votes, with the confidence of its cell. A neuron that has **never seen** its
address says "I don't know" and drops out of the vote.

> **Correction (30/11, later):** E (flows 7591–7593) runs `memory_mode: BINARY` with `ids_write_rule: vote`,
> `ids_vote_share: 0.02`, not QUAD_WEIGHTED. Under that read an unseen address reads 0 (FALSE), not 0.25. The
> abstain gates (`docs/ids_abstain_gates.md`) accounted for this; the section below describes QUAD only.
> Results: none of A/C/I1/I2 passed; A was not adopted (Luiz: keep the lower FPR).

## What happens today (QUAD_WEIGHTED)

- A cell starts at `WEAK_FALSE` = 0.25 (`neuron_memory.rs:35`). "Never written" and "written weakly false" are the
  same state.
- So an unseen address does not abstain. It casts a 0.25 "probably not" vote and counts in the cluster average.
- QUAD has no fifth state. TERNARY has a real `EMPTY`, but TERNARY is banned as a memory mode.

## Why it might help, and how much

The diagnosis splits the hard Fuzzers rows (RF catches, E misses) into two cases.

| case on the hard rows                                  | share of neuron reads | abstain on unseen helps? |
|--------------------------------------------------------|-----------------------|--------------------------|
| address never written (80b E neurons)                  | ~8 %                  | a little                 |
| address written by **both** classes (both clusters ~0.9 TRUE) | most             | no: the neuron HAS seen it |

Making today's 80b neurons abstain changes only about 8 % of the reads, so the expected value is small.

The gain that was measured came from **adding a bank of wider neurons that abstain**. The mechanism:
- A 160b neuron has almost never seen any given address, so it stays silent on most rows.
- When it has seen the address, the match is near-exact, so its vote is trustworthy.
- Width gives the specificity; abstention removes the cost of being wide.

Without abstention, wide neurons would push every unseen row toward FALSE. That is the "miss bias".

Measured (gate, 3 E genomes, VAL; the bank was trained under TERNARY as an offline proxy):

| added bank           | ΔF1    | wins | FPR (E 0.255) | cells added |
|----------------------|--------|------|---------------|-------------|
| 8/cluster × 1104b    | +0.030 | 3/3  | 0.278         | small       |
| 32/cluster × 160b    | +0.080 | 3/3  | 0.249         | +0.72M (+55 %) |
| 32/cluster × 320b    | +0.146 | 3/3  | 0.310         | +1.35M (+104 %) |

**Honest expectation on TEST: 0 to +0.08 F1, FPR flat.**
- The 160b point was picked from 10 variants on VAL.
- The 320b point costs as much as E500, which did not hold on TEST.
- The gap to RF raw on TEST is 0.45 pp (95.365 vs 95.81). This lever alone does not close it; at best it is a step.

## Options

### A. Abstaining sparse lookup bank (recommended to gate)

Each cluster gets k extra neurons of width W ≥ 64.
- **Training:** like every other neuron (QUAD nudging). No TERNARY.
- **Read:** an address **absent from the sparse map** = abstain. A present address uses its normal QUAD weight.
- **Storage:** abstention costs nothing. Neurons over 12 bits are already sparse (DashMap → sorted arrays on the
  GPU), and "key absent" is information the structure already has. No extra state bits.
- **Combining with the cluster score:**
  - (A1) Add the bank's TRUE votes to the margin with a fixed per-neuron weight, no renormalization. This is what
    the gate measured.
  - (A2) Average over the neurons that voted. One confident wide neuron can then dominate, which is an FPR risk.
  - Recommend A1.
- **GA:**
  - Step 1: append the bank after GA with fixed k and W. No GA change, cheapest arm.
  - Step 2: the GA mutates k and W (and the bank's connections).
- **Code:**
  - Rust: per-group `abstain_on_absent` in the sparse read, CPU (`neuron_memory.rs`) and Metal (`common.metal`),
    with a parity test.
  - Python: params (e.g. `ids_lookup_neurons`, `ids_lookup_bits`) in KNOWN_PARAMS.
  - A worker swap. It needs the IDS-83 mixed-width fix (ABI 32, swap armed) first.

### B. Abstain-on-unseen for every neuron

This needs a fifth state, "never written".
- Dense neurons need an extra bit-plane, about +50 % memory.
- It reaches only the ~8 % of unseen reads.
- Low value per cost. Not recommended.

### C. Conflict abstention: "I've seen both, I don't know"

This targets the actual failure case (addresses written by both classes).
- A cell contested by both classes would read 0 / drop out instead of settling at the QUAD vote tally.
- QUAD nudging loses the history, so it needs a "contested" flag (one bit per written cell; cheap in sparse
  memory, a bit-plane in dense).
- **Untested.** The risk is that contested addresses are exactly where benign traffic lives, so abstaining there may
  raise FPR.
- Can be gated offline on VAL first: export per-cell class-hit counts from one training pass. No Rust in production.

### D. Asymmetric per-cluster vote share (θ_attack .20 / θ_benign .02)

A readout change, not new semantics. Already measured:
- Split-half honest estimate +0.07 on E.
- FPR gets worse (0.33).
- Recall at FPR ≤ 0.25 is flat.
- It moves along the curve instead of separating the classes. Not recommended alone.

## Proposed path

1. **Offline VAL gates, no code in the accelerator:**
   - A with QUAD cells and absent = abstain, replacing the TERNARY proxy, at W = 160 and k = 32 on the 3 E genomes.
   - C on the same genomes.
   - Bar: F1 > E on 3/3 with FPR not worse, and split-half honest above +0.05.
2. If A passes: build A (Rust + parity + params), review, swap. Then an n=3 unswr arm vs E, same seeds, step 1 (post-GA
   bank). About 35–50 h.
3. If C passes: discuss its semantics separately before building.

## Questions for Luiz

1. A first, C first, or both gates?
2. Combination rule: A1 (no renormalization, recommended) or A2?
3. Bank appended post-GA (step 1), or should the GA carry it from the start?
4. Cell budget: is +55 % cells acceptable for unswr, or should the bank come out of E's 500 neurons (equal cells)?
