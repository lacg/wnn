# CTRL-156: the hover write rule — vote share 0.1 -> plain majority on TWTM — preregistration (14/12/2026)

**Status: FROZEN 14/12/2026 20:30 EST — Luiz 14/12 ~19:30 EST: "let's try all of these" (the four CTRL-154 levers).**
Plane CTRL-156 (0c50c617-779b-4787-9ed1-a5cb6d91324b). Spec `experiments/controller/ctrl156.toml`, 'C156Q' lines.
Diagnosis: CTRL-154 P1 (`logs/controller/ctrl154/data/p15/imitation_*.yaml`: in hold the RAM's decode is far below the
per-address majority oracle). Parent TWTM sN.

## What the write rule does today

`--write-rule vote --vote-share 0.1` (the IDS min-share rule, `ms01`): a cell's tally gains +0.9 per TRUE visit and -0.1 per
FALSE visit and commits TRUE when the net is > 0, i.e. **ON whenever >= 10 % of its visits want ON**. On the BINARY
antagonist E/I thermometer the decoded value is then ~ q90(label) + q10(label) - 1 (in thermometer units) instead of the
median: for symmetric noisy hover labels that is ~2x the label spread around the median, for one-signed labels it is the
q90. Hover is exactly the regime where labels at one address disagree most (P1 conflict rate) — the rule amplifies the
noise into the table. Plain majority (share 0.5) was NEVER flown on the controller (ms01 came over from IDS directly).

## Arm (n=3, s1..s3, vs TWTM sN)

| arm | registry arm | flags vs TWTM | hypothesis |
|---|---|---|---|
| TWTMV | `l2bnmp_mocap_trpl2h5otb10twtmv` | `--vote-share 0.5` (**pure flag change**; memory stays BINARY E/I, never TERNARY) | The 10 % share commits the minority side of every disagreeing hover address, so the table's hover output is a dispersion (q90 + q10), not a centre; the majority (median) commits the centre and the hold steady / err fall without costing tracking (tracking addresses are visited more one-sidedly). |

QUAD_WEIGHTED is not the controller's memory here (BINARY E/I pairs, `reference_binary_mode_ids_vs_controller.md`); the
arm changes only the share of the existing vote rule. No new code.

**Not on top of CTRL-155's winner.** CTRL-155/156/157 are single-factor arms against the SAME parent (TWTM sN), flown back to
back: each is readable alone, nothing waits for a ruling, and a winner pair is combined afterwards (one combination run,
n=3) once Luiz rules. Stacking 156 on 155 would make 156 wait ~12 h and confound the two.

**Pre-check (optional, zero retrain, report-only).** The ABI 101 imitation probe gains `vote_shares=[10, 30, 50]`:
`wnn.control_bench.probes.imitation_ladder` reports `share10 / share30 / share50` beside `majority` = the decode each share
commits on the record set itself. It is in-sample (optimistic, like P1's oracle) and on the TWTM winner's addresses, so it
bounds the effect; it does not replace the run.

## Decision rule

ADOPT = consistently better in the expected direction on the whole vector (hold all-in + mocap: err / stable / steady,
succ %; track all + nom T = 15 / 5.5 / 3.5: succ %, RMSExy), no magnitude bar, judged by Luiz; a T=3.5 loss decides
against. n=3 first, n=5 if ambiguous.

**Predictions:** hold steady and err down 3/3 (TWTM 0.738 / 1.211 / 1.209 and 1.053 / 1.468 / 1.509); hold_trace 1-10 Hz
tilt term down; track held. **Would refute:** hold unchanged or worse on >= 2/3 seeds — then the hover gap is not the
write rule's dispersion but the address aliasing itself (P1's minority fraction), and CTRL-157 (resolution) is the lever.

## Setup

As CTRL-155 (n=3, folds 5, no memory stage, lineage determinism gate on ABI 101, the same stages / periods / mocap).
**ETA** 3 runs x ~1.95 h = ~6 h.

## Amendment 1 — conditional re-parent on TWTMM (Luiz 16/12/2026 ~11:05 EST; before any run of this story)

Asked "if TWTMM becomes the base, should TWTMV, TWTMP, TWTMG and TWTMF be rebuilt on it?", Luiz ruled: "yes".
TWTMM is at n=4 of 5 here and NOT adopted yet, so the rule is evaluated at launch from the ruling marker:

- `logs/controller/ctrl157/TWTMM_ADOPTED` exists -> `experiments/controller/ctrl156_twtmm.toml`: parent TWTMM sN, arm TWTMMV, judged paired
  vs TWTMM sN (flown s1..s3, ABI 101).
- no marker -> `experiments/controller/ctrl156.toml`, unchanged (parent TWTM sN).

Exactly one of the two flies, on 'C156Q' lines. Flag delta as before: `--vote-share 0.5`.
Seeds, scoring, predictions and decision rule are unchanged. Lineage: the parent ABI is the flying ABI; the determinism gate
replays TWTMM s1 against the tree it flew from (c0ea9c0a0).

## Clarification — the T=3.5 line (Luiz 16/12/2026 ~13:20 EST, before any data)

"A T=3.5 loss decides against" is not a hard rule. A T=3.5 loss is weighed in the whole vector: its size, its consistency
over the seeds, and what improves against it (CTRL-157 ruling). Luiz judges.

## Amendment 2 — n=5 (Luiz 16/12/2026 ~20:23 EST; s1, s2 scored, s3 still training)

Luiz: "to me, it is already ambiguous, let's go to n=5". Decided at n=2, before s3 was read, so the extension does not
depend on s3. Read so far, paired vs TWTMM sN: hold err / steady / pos worse 2/2 (err 1.120 / 1.191 vs 1.040 / 0.945);
T=5.5 err and steady better 2/2 (err 2.897 / 2.907 vs 3.443 / 3.326); T=3.5 mixed.

TWTMMV s4, s5 fly `experiments/controller/ctrl156_n5.toml` on 'C156X' lines, right after C156Q and before C158Q. TWTMM s4, s5
exist (C157X). Flags, ABI, lineage, scoring and decision rule unchanged; the ruling is on the whole vector at n=5.

## RULING — NOT ADOPTED at n=5 (Luiz 17/12/2026 ~09:29 EST)

Luiz: "their pos are pretty good, but I agree" (with the recommendation not to adopt). Paired vs TWTMM sN, seeds better: hold err 2/5,
steady 2/5, pos 2/5; T=5.5 err 4/5, steady 4/5, RMSExyz 3/5; T=3.5 succ 1/5, RMSExyz 3/5, err 2/5. Means TWTMMV vs TWTMM: hold err
1.050 vs 1.094 deg, steady 0.754 vs 0.864 deg, pos 0.174 vs 0.164 m; T=3.5 RMSExyz 0.332 vs 0.345 m. TWTMM stays the base.
