# CTRL-147 arm R: why the reward-write gate failed (diagnosis, 12/12/2026)

Read-only diagnosis. No code changed and no runs launched. Sources: the design and rulings D1–D8
(`docs/ctrl147_teacher_free_wnn_design.md`), the code at `ctrl147-teacher-free` 82c90301f
(`controller/reward_writes.rs`, `controller/sf_reward.rs`, `control_bench/teacher_free/`), and the gate artifacts
`logs/controller/ctrl147/data/ctrl147r{q,b}_s1{.npz,__val_gate.json}` (the npz `meta` holds the per-iteration
`history` and the greedy `curve`).

## 1. What the artifacts say

| quantity | R-Q | R-B |
|---|---|---|
| config | QUAD + antagonist, ε 0.05 fixed | BINARY, ε 0.25→0.05 |
| iterations / wall time | 300 / 19.4 s (0.065 s/it) | 300 / 19.1 s |
| keys (cells visited) per iteration, mean | 53 425 | 53 284 |
| visits per key per iteration (64 eps × ~72 decisions × 256 / keys) | ~22 | ~22 |
| keys at \|net\| ≥ κ per iteration | 25.4 % | 25.0 % |
| cap kept / withheld (it 300) | 576 / 9 626 | 559 / 4 624 |
| total changes over 300 its / final stored cells | 160 139 / 53 973 (~3 changes per cell) | 159 697 / 50 051 |
| twin advantage SD (return units): median, p10–p90 | 15.8, 9.1–47.6 | 14.7, 9.2–36.5 |
| reward per decision (training) | 7.75 | 7.76 |
| greedy curve (fixed CRN seeds), it 0 → mean of it 50–300 | 564.5 → 585.5 ± 7.7, slope +3.6 / 100 it | 564.5 → 576.2 ± 9.2, slope −2.0 / 100 it |
| VAL: decisions paid, trained vs EMPTY | 113.4 vs 102.1 | 113.3 vs 102.1 |

A twin-pair SD of ~15 return units is about 2 decisions of reward. Exploration moves an episode's survival by ~2 of
~72 decisions. The +11 VAL decisions (≈ +0.1 s before loss of track) are a real but small effect, and they are why
criterion (a) passed.

**The final memories are direction-free.** Per bank, the antagonist decode is 0.5 + (ΣE − ΣI)/64, so learning a
direction means E and I cells moving in opposite directions.

- R-B: the stored TRUE cells split evenly between E and I in every bank (T 11 308 / 11 569, p 6 135 / 5 428,
  q 5 160 / 5 036, r 2 674 / 2 741). The net decode shift is about 0.
- R-Q: E and I cells both drifted down by the same amount (mean Δweight vs the 0.75 default: T −0.170 / −0.159,
  p −0.163 / −0.153, q −0.158 / −0.162, r −0.112 / −0.140). The net decode shift is ≤ 0.014. This is the signature
  of an unbiased random walk on the {0, .25, .75, 1} lattice started at WEAK_TRUE, which relaxes toward the uniform
  mean of 0.5. It is not a learned control law.

## 2. Mechanism: per-cell SNR

One scalar twin advantage is shared by every coin in the pair. Assume roughly equal influence per coin. The
per-visit correlation between one cell's fired bit and A is then ρ ≈ 1/√(2 twins × 256 units × 72 decisions)
≈ 0.0055, so ρ² ≈ 2.7e-5. With ~22 visits per key per iteration, one iteration's tally for a cell has
SNR² ≈ 22·ρ² ≈ 6e-4, i.e. SNR ≈ 0.024. **The sign the cell commits is right about 51 % of the time.**

The commit rule turns this into a random walk:

- **κ = 8 is absolute.** At w ≈ 3–4 per visit it equals 2–3 visits. The pure-noise SD of a 22-visit tally is
  ≈ w·√22 ≈ 15–19. So κ filters nothing. The 25 % pass rate is set by twin cancellation: when both twins visit a cell
  at the same t with the same fired bit, A_a = −A_b and the votes cancel.
- **The tally is discarded every iteration**, so evidence never accumulates. With perfect accumulation, 300
  iterations would give SNR ≈ √(300 × 6e-4) ≈ 0.42, and 2000 iterations ≈ 1.1. Each commit is an independent
  coin-flip-grade decision instead.
- **The D8 cap ranks by |tally|.** Under noise, |tally| grows like √visits, so the cap selects the most-visited
  cells, not the best-evidenced ones. The cap limits damage; it does not select signal.

Caveat: ρ assumes equal per-coin influence. Saturated QUAD cells (60 % of the stored R-Q cells are at 0 or 1, coin
p = ε) contribute fewer coins, and the T bank likely dominates, so the true SNR could be a few times higher. That is
still more than an order of magnitude short.

## 3. Ranking of the candidate causes

1. **(2) Credit assignment / variance: PRIMARY.** This is tabular REINFORCE: about 54 k independent cells, one
   scalar per ~72-decision pair, no shared parameters and no critic. A single iteration carries about 6e-4 SNR² per
   cell. The direction-free memories (§1) are the observable.
2. **(6) Commit-rule design (not a code bug): co-primary.** Absolute κ, a per-iteration tally reset and |tally|
   ranking convert (2) into a lattice random walk. Code bugs were checked and none found: `toward = fired XOR (A<0)`;
   `VoteShare::MAJORITY.delta` is ±w; the commit sign gives net > 0 → up / TRUE; the trace's coin index
   (`decode_step − 1` after `step_decide`) matches the coin the decode used; untraced decisions pay 0.
3. **(1) Budget: secondary, and cheap.** The cap is not the limiting factor: lifting it would add ~25× more
   noise-signed writes per iteration, and every visited cell already changed ~3 times. But even with accumulation,
   the SNR arithmetic needs ≳ 15 k iterations, not 300. At 0.065 s per iteration that is ≈ 16 min (longer as episodes
   lengthen).
4. **(5) Reward shape: contributing.** The return is survival-dominated: the twin difference is ≈ 2 decisions of
   ~7.8 reward. Short episodes cap the information per pair. This is not a defect: the teacher-trained winner earns
   ~9.5 per decision in the same loop.
5. **(3) Exploration: minor.** QUAD at ε 0.05 already explores through its own 0.75 coins (σ ≈ 0.054 decode units at
   init). Saturation shrinks this later, which lowers both noise and signal. R-Q used a fixed ε of 0.05, while R-B
   followed the 0.25→0.05 schedule; the outcomes are identical, so exploration is not the lever.
6. **(4) Address space vs visits: REFUTED.** There are ~22 visits per key per iteration, a quarter of the keys clear
   κ every iteration, and there are ~180 distinct addresses per neuron. Cells are not visited once.

## 4. Smallest principled change for a new prereg (not a VAL re-tune)

**Evidence-accumulating, noise-normalised commit.**

- Keep a persistent per-cell signed tally S and Σw² across iterations, in the integer i64 form, so the result stays
  order-independent.
- Commit one nudge or flip only when |S| ≥ z·√Σw² (z = 3, a sequential sign test). Then reset that cell's
  accumulator.
- Rank the D8 cap by z, not by |S|.
- Declare the budget from the arithmetic above: ≥ 15 k iterations, ≈ 20–30 min.

This is one change to `commit_plan` plus a carried map. It touches neither the flight loop nor the reward.

**Observable to pre-register: split-half sign agreement.** Tally the even and the odd pairs separately and log the
fraction of committed cells whose two half-tallies agree in sign. Today's prediction is ≈ 0.51. It must rise clearly
above 0.5, and the per-bank E − I asymmetry must grow, before the greedy curve can move.

If agreement stays near 0.5 under accumulation, the next lever is variance reduction: **bank-level node
perturbation.** One ±δ coin per bank per decision; credit routed to the bank's cells through the existing
`antagonist_target` vote with label = decode + δ·sign(A). That gives 4 noise sources per decision instead of 256,
about 64× the SNR², and coherent E/I direction by construction. A RAM critic (D5) remains the larger alternative.

## 5. Will G (GA-Memory v2) hit the same wall?

**Likely yes, and harder.** G has the same signal: one scalar sf_return per episode, survival-dominated. Its search
space is the same: ~10⁵ tabular cells, each worth 1/64 of a bank decode. A k = 64-cell mutation perturbs ~0.1 % of
the table. Its fitness delta will sit far below the CRN-pool noise unless the 5-fold pool is large. Elitism stops
G's random walk, which R lacks, but acceptance becomes selection on noise (overfitting the CRN pool). G also extracts
strictly less information per episode than R, because it has no per-cell correlation. Expect a gate failure at 400
generations unless its mutations are bank-coherent (thermometer shifts over an address cluster), which is the same
fix as R's variance lever.
