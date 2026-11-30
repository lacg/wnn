# IDS-86 (TBC): unswr focused-neuron graft on E, preregistration (30/11/2026)

Status: **DRAFT, not frozen.** (W, q) and the stratum composition are filled from the fine VAL sweep that is running
now. The doc is frozen by the commit that fills every `<<…>>` placeholder. TEST is not scored for any graft before
that commit exists.

Evidence this rests on (VAL only, TEST never scored): `docs/ids_outside_s_and_width.md` (IDS-86 analysis),
`docs/ids_fuzzers_s_separation.md` (IDS-85), `docs/ids_abstain_gates.md` (IDS-77). Vocabulary is CLAUDE.md's:
TRAIN = fit, VAL = tuning (threshold calibration and this recipe's hyperparameters), TEST = report, touched once.

## 1. Hypothesis

Replacing q of each cluster's E neurons with **TTL-anchored, S/T-focused neurons** (bits from a TRAIN-chosen
Fuzzers-vs-normal separating pool, at least 2 TTL bits each) puts the hard Fuzzers rows of
S = `sttl==254 & ct_state_ttl==1` and T = `sttl==254 & ct_state_ttl==2` on addresses not shared with other traffic.
Expected on TEST, paired with the same E genome: **macro F1 up by about +0.05 to +0.14 pp** (VAL honest split-half
+0.14; TEST shrinkage expected), FPR up by at most about +0.01 and staying under RF raw's 0.288.

Prior VAL results that frame the expectation:
- S-focused width × count, 15 pairs per point: +0.13 to +0.16 at W 120-160, q 64, 15/15. Split-half +0.06 / +0.20 /
  +0.16 per genome, draw SD about 0.07, mean FPR 0.26-0.27, worst draws 0.289-0.297.
- S+T at 80b: +0.139, 9/9.
- E500 precedent: VAL deltas −0.015 / +0.084 became TEST +0.15 / −0.07. Per-seed VAL-to-TEST sign agreement was 0/2,
  so a per-seed TEST delta carries about 0.1 pp of noise independent of VAL.

## 2. Frozen configuration (placeholders until the fine sweep closes)

| item | value |
|---|---|
| host genome | E's GA `best_f1` final genome of the flow (cut E, BINARY, `ids_write_rule=vote`, θ 0.02, rate 0.25, 2 clusters, ≤250 neurons, fixed 80b) |
| S-focused group | q_S = `<<q_S>>` neurons per cluster at W_S = `<<W_S>>` bits |
| T-focused group | q_T = `<<q_T, 32 proposed>>` neurons per cluster at 80 bits (or `0` if the frozen point is S-only) |
| S pool | `<<path + sha256 of the S sep-bit JSON>>` (205 bits, TRAIN-S only, IDS-85 p1d) + the 14 TTL bits |
| T pool | `<<path + sha256 of the T sep-bit JSON>>` (195 bits, TRAIN-T only, IDS-86 p1b) + the 14 TTL bits |
| neuron draw | clean draw: 2 distinct TTL bits, then W−2 distinct pool bits, uniform |
| replacement | variant `<<(a) equal count / (b) equal cells>>`; E neurons dropped in seeded random order (NOT impact-ranked, no VAL) |
| training | the grafted genome is retrained from scratch on the full 80 % TRAIN by the production Rust trainer, same params as the host flow |
| calibration | all 7 threshold modes recomputed on VAL (protocol v2), as for E |
| graft seed | `graft_seed = <<fixed function of the flow seed, e.g. flow_seed * 1000 + 86>>`, draw index 0 is primary |
| worker | ABI ≥ 32 (mixed widths > 64 bits inside one cluster are scored correctly only from ABI 32, 8c03b72d) |

Freeze criteria for (W, q), all on VAL, chosen before this doc is frozen:
1. The point's worst VAL draw FPR (over all genome × draw pairs) is ≤ 0.288. On the existing grid this excludes
   (a) W128 q64 (worst 0.293) and keeps e.g. (a) W160 q64 (max 0.284) and (a) W120 q64 (max 0.285).
2. If T neurons are included, the exact S+T combination at the frozen W was measured on VAL (wide S + T was not
   measured as of 30/11).
3. The two mechanism controls of §3 were measured on VAL at the frozen point.

## 3. Arms

All arms are post-GA grafts on the **same host genome** per seed. No extra GA is flown for any arm.

| arm | content | role |
|---|---|---|
| **E** | host genome as flown (existing TEST cells for r20421-23, the new flows' cells for r20424+) | control |
| **G** | frozen focused graft, draw 0 | primary arm; the only arm the adopt decision reads |
| R-anchor | same W, q, replacement and seed as G, but the non-TTL bits drawn uniformly from all non-TTL input bits (≥ 2 TTL bits kept) | mechanism control: "TTL conditioning with any bits" |
| R-wide | same W, q, replacement and seed as G, all W bits uniform over the full input (no anchor, no pool) | mechanism control: "width / replacement alone" |
| G draws 1-4 | frozen graft, draws 1-4 | secondary: spread of the recipe over draws |

Rules:
- R-anchor and R-wide are measured **on VAL first** (gate 3 above). They are scored on TEST alongside G only as
  information. No adopt or not-adopt decision reads them.
- A cut-only control (drop E neurons, retrain, no graft) already exists on VAL: −0.04 to −0.24, 0-1/3 wins
  (IDS-77 `cut_rand`). It is not repeated.
- The unanchored focused pool already lost on VAL (S 0/18, T 0/27). It is not repeated.
- If R-anchor is within one draw SD (about 0.07) of G on VAL, the hypothesis of §1 is rewritten as "TTL conditioning"
  before freeze, and G's pool claim is dropped.

## 4. Seeds, n and pairing

- **Pairing is exact.** Arm and control share the GA genome, so a delta varies only by the graft draw and its
  interaction with the genome.
- **n = 5 is the first look**: r20421-23 (hosts 7591-7593, not re-flown) + r20424, r20425 (two new E flows, the same
  params as 7591 verbatim except the seed).
- r20421-23 are the **tuning genomes**: (W, q) were chosen on their VAL. r20424-25 are fresh. Both groups are reported
  separately as well as pooled.
- **Extension to n = 10** (r20426-30, five new E flows) only under the §6 extend rule.
- **Reuse of 7591-7593 is valid.**
  - They ran on worker ABI 29, finishing 21-23/11, before the ABI-30 swap of 24/11 01:12 UTC.
  - Their search had `min_bits = max_bits = 80` and `bits_grid = [80]`, so no genome in search or report ever held a
    mixed-width cluster. IDS-83 cannot have touched them.
  - ABI 30 (fold rotation, off) and ABI 31 (vote cache, per-cluster caps, off) are pinned digest-identical. That
    includes the `7638-7641_binary_vote002_b80` E-recipe case in `ids81_live_pin_tests.rs`.
  - ABI 32 is a no-op without a leading pad (8c03b72d: fixed-width genomes bit-identical).
- **Reproduction gate before any graft is scored on TEST:**
  - Re-score the three stored host genomes on the deployed ABI-32 worker, with no search.
  - VAL F1 must equal 95.761 / 95.552 / 95.729. The stored TEST cells must equal 95.366 / 95.466 / 95.262 with FPR
    0.278 / 0.257 / 0.270.
  - Any mismatch stops the protocol until it is explained.
- **Graft-path parity gate:** on VAL, the in-cluster mixed-width graft (production path, ABI 32) must reproduce the
  separate-group combination that produced the IDS-86 VAL numbers, for the frozen point, draw 0, on all 3 tuning
  genomes, within float tolerance.

## 5. Primary metric and decision rule

- **Primary cell:** TEST, GA `best_f1` host · `margin_val_cal`, `test_point='final'`, macro F1. Draw 0 only.
- dF1_s = F1(G, s) − F1(E, s); dFPR_s likewise.
- **FPR cap:** mean TEST FPR of G ≤ 0.288 (RF raw TEST). Per-seed exceedances are reported. Two or more seeds above
  0.288 also fails the cap.
- Reported for every seed: all 7 threshold modes, acc, cells. The primary cell is never replaced by the best of them.

**At n = 5:**
- **ADOPT:** dF1 > 0 on ≥ 4/5 seeds, mean dF1 > 0, the FPR cap met, and mean acc not lower than E.
- **EXTEND to n = 10:**
  - 3/5 positive with mean dF1 > 0 and the cap met; or
  - 4/5 positive but both fresh seeds (r20424-25) negative.
- **NOT ADOPT:** anything else, including any cap failure.

**At n = 10:**
- **ADOPT:** dF1 > 0 on ≥ 8/10 seeds, mean dF1 > 0, and the cap met.
- **Luiz decides:** 7/10 with mean dF1 > 0 and the cap met.
- **NOT ADOPT:** anything else.

Magnitude is reported against the §1 expectation as information. It is not the gate.

Error rates of the sign part, with σ_d ≈ 0.10 per seed:
- If there is no effect, ≥ 4/5 passes with probability 0.19, and ≥ 8/10 with probability 0.055.
- At a true +0.08 (p ≈ 0.79 per seed), ≥ 4/5 passes with probability 0.71.
- At a true +0.14 (p ≈ 0.92), ≥ 4/5 passes with probability 0.95.

That is why a 4/5 that rests only on the tuning genomes goes to extension, not to adoption.

## 6. Stop / extend

- No flow is stopped (IDS is never stopped). "Stop" means the readout closes.
- Readout order is fixed:
  1. reproduction gate;
  2. graft-path parity gate;
  3. TEST for r20421-23 and r20424-25, scored once each, all arms;
  4. the decision at n = 5.
- There is **no interim decision at n = 3**. The n = 3 TEST read is provisional and labelled so.
- Extension to n = 10 happens only under the EXTEND branch. It uses r20426-30 with the frozen config unchanged, and no
  re-tuning on VAL in between.

## 7. What will NOT be claimed

- Not a GA result. The arm is "E + a post-GA, TRAIN-pooled, VAL-tuned graft". The GA never saw the focused neurons.
- Not that S/T-focused bits are the active ingredient, unless G beats R-anchor on VAL and on TEST. Otherwise the
  claim is TTL conditioning.
- No VAL number as a result. No graft draw other than draw 0 as the result. Never the best of draws 0-4, and never
  the best of the 50 TEST cells.
- Not "beats RF raw". That separate statement needs mean TEST F1 > 95.81 at FPR ≤ 0.288, and it is not expected.
- Not "beats E500". E500 was not adopted, and only two of its seeds are paired.
- No transfer to cicids, ciciot or unswt.
- At n = 3, no ordering of G against E is claimed.

## 8. Selection and leakage notes

- **TRAIN only:**
  - the S/T sep-bit pools (bucket-RF split gain on TRAIN-S / TRAIN-T);
  - the drop order (seeded);
  - the retrain.
  - If the pool is recomputed inside a flow, its hash must equal the frozen pool's.
- **VAL tuning, frozen before TEST:** W, q, q_T, the TTL-anchor rule, the (a)/(b) variant, and the choice of strata
  (S and T were located from VAL error decompositions). This is recipe-level tuning, applied identically to every
  seed with no per-genome choice.
- **Luiz's 22/11 rule** (no VAL in genome selection or stopping) is not violated per genome. Recipe tuning on VAL is a
  grey zone that Luiz has to accept explicitly at freeze. The fresh seeds r20424+ are clean either way.
- **No selection among graft draws.** Draw 0 is fixed by the seed formula before TEST exists.
