# CTRL-145: T/W-tail thrust failures — hybrid FSN T bank + T/W-tail training oversample, on TRPL2H5OTB10 — preregistration (draft 10/12/2026)

**Status: FROZEN (11/12/2026 ~10:00 EST, on Luiz's 10/12 ~22:05 EST agreement of arms 2a + 2b and their flags, and his standing rule "don't leave idle if we have something to run"; arm 1 dropped).** Was DRAFT: Luiz 10/12/2026 ~20:10 EST: "draft the story and start lever 2"; ~22:05 EST arms 2a + 2b
agreed (flags below). Arm 1 is DROPPED (11/12 ~06:10 EST): the response sweep (10/12 21:08) argued against the narrow-T-bank hybrid
(FSM12's T bank carries its climb), and FSM12's T=3.5 'win' did not replicate at n=3 (s1 46 / s2 20 / s3 529 track-fails vs
base 240 / 44 / 104; μ 5.67 % vs 3.70 %), so there is no T=3.5 mechanism to transplant; the bank-splice probe is not run. Luiz freezes before launch.

- Plane CTRL-145 (56e04630-1649-4915-a159-a8522d0722e2).
- Parent: TRPL2H5OTB10 (`l2bnmp_mocap_trpl2h5otb10`, CTRL-136, ADOPTED 08/12 n=3; stays the base after CTRL-144 NOT
  ADOPTED 10/12).
- Model-free (Luiz's standing rule): no observer, no MPCOF part. Arm 1 = connectivity, arm 2 = training distribution.
- n=3 (s1..s3, seed-major, interleaved arms), paired vs TRPL2H5OTB10 sN, `--num-eval-folds 5`, queued right after W11Q.
  Read in the standard table (all-in 10 s mocap, 35 TEST units x 100 eps, MPCOF eq-info row), the figure-8 track reads
  T = 15 / 5.5 / 3.5, and the crash-onset read with fail rate by T/W band.

## Evidence (why these two levers)

- CTRL-144 crash-onset read (T=3.5, base s1-s3, `logs/controller/ctrl144/onset/report_base.txt`): 388 traced failures,
  283 climbs / 105 sinks, onset Δv_z thrust share median 0.90-0.97 per seed, z-dominated 379/388. Fail rate by T/W (s1):
  [0,1.6) 68 % · [1.6,1.9) 4 % · [1.9,2.2) 0 % · [2.2,2.5) 2 % · [2.5,2.8) 18 % · [2.8,∞) 67 %. The tails are rare in
  the unit population (TEST: 47 and 97 of 3500 episodes in the two extreme bands).
- Arms A / B(a) / B(c) (input ranges) left the mechanism unchanged and moved failures between the tails (A: sinks
  105 -> 215; B: high-T/W climbs 271 -> 466 / 378). Range extension is therefore NOT re-tried here.
- WNN-11 FSM12 s1: T=3.5 fails 46 vs base s1 240 (0 launch crashes vs 97; its narrow, fully trained neurons do not run
  away), but T=15 435 vs 75 (slow climbs on T/W >= 2.5: its T neurons see coll_cmd / acc_z in only 23 / 29 of 64 vs 62
  in the base, and its T output is flat in alt_err past the cut) and hold worse (2.1-2.7 Hz roll oscillation).

## Arm 1: hybrid FSN T bank — DROPPED 11/12 (see Status; kept for the record)

FSN wiring (WNN-11) in the T bank ONLY, with coll_cmd and acc_z forced into every T specialist; the p / q / r banks keep
the base wiring. Hypothesis: the narrow, fully trained T specialists remove the high-T/W fast-lobe runaways (as in
FSM12), the forced coll_cmd + acc_z context restores the T=15 altitude recovery, and base-wired attitude banks keep the
hold. Exact flags: TO BE FILLED after the response sweep (if the sweep does not show FSM12's near-sign step + flat T
response, this arm is re-designed before freezing).

## Arm 2a: T/W-tail training oversample inside the training spread (`trpl2h5otb10twt`)

Luiz 10/12/2026 ~22:05 EST: "Fly it within the training spread — agree". Flag `--train-tw-tail-mix 0:1.7:0.3:2.5`
(branch `ctrl-twtail` cf76169d, controller ABI 89; flag off = ABI 88 byte-identical). Per training episode a coin sends
30 % of episodes to the HIGH T/W tail (> 2.5), rejection-sampled from the trainer's own prior (mass ±15 %, wear ±20 %),
so every other marginal is unchanged; no low-tail share (13 % of training is already < 1.6). Measured training T/W
histogram (20 000 draws): [2.5, 2.8) 0.3 % -> 30.2 %. Validation, TEST, GA-search pools and every scorer are untouched.
Limit (measured): the training prior tops out at T/W 2.93 / anchor surplus +0.39, while most TEST climbs sit at
surplus >= +0.45 (87 % fail) — so 2a tests whether near-tail training GENERALISES to the harder TEST units; the TEST
cell stays out-of-distribution (the golden-cell claim is unchanged). Hypothesis: the T bank has few addresses for
strong units; near-tail episodes give it them.

## Arm 2b: 2a + training mass ±38 % (`trpl2h5otb10twtm`)

Luiz 10/12/2026 ~22:05 EST: "Also widen training mass to ±38 % — and let's also do this". Flags 2a +
`--train-mass-jitter 0.38` (an existing ABI-70 flag: training + GA-search pools fly mass x (1 + U(-0.38, 0.38));
TEST / VAL stage-select / held-out keep `--mass-jitter` 0.15). With it the high tail reaches the TEST climb regime
(surplus >= +0.45). **Claim change, stated up front:** for 2b the TEST cell is no longer out-of-distribution on MASS
(TEST draws mass ±38 %, as training now does); wear, lag, noise, inertia and latency stay beyond training. 2b's rows
are labelled "train mass ±38 %" in every table and never put next to the golden-cell OOD claim without that label.
Hypothesis: the tail fails are a coverage gap, so covering the TEST mass range cuts them (expected the largest
T=3.5 / high-T/W drop of the three arms); falsified if 2b ≈ 2a.

## Predictions (each arm vs TRPL2H5OTB10, same seed; direction, not magnitude)

- T=3.5 track-fails DOWN, with the reduction concentrated in the T/W tails (crash-onset fail rate by band).
- T=15 / 5.5 track-fails NOT worse; hold triple (att-fail, err, steady) and pos NOT worse.
- Arm 1 only: cells and wall-clock reported; the T bank's coll_cmd / acc_z coverage = every T neuron.
- Arms 2a / 2b: middle-band (T/W 1.9-2.5) results NOT worse (the oversample takes training episodes from there);
  2b's drop in the high-T/W band >= 2a's (coverage), reported with its 'train mass ±38 %' label.

## Decision rule

As CTRL-144: ADOPT = consistently better in the expected direction (T=3.5 fails down on the paired seeds, the rest of the
vector held). No magnitude bar. Luiz rules on the whole vector. n=3 first; n=5 (s4, s5 via the driver's `[parent] seed`
pin) if ambiguous.

## Falsifiers

- Arm 1: T=3.5 fails NOT down -> the runaway cure in FSM12 came from its tiny memory / full coverage, not from the T
  specialists' wiring. T=15 still worse -> forcing coll_cmd + acc_z does not restore the altitude recovery.
- Arm 2: tail fail rates unchanged -> the tails are not a data-coverage problem (the T bank cannot represent them at
  this width / these cuts). Middle bands worse -> the oversample costs the common case.

## What will not be claimed

No claim about the optimal tail mix or the optimal T-specialist width from one setting each; no claim on units outside
the CF2.1 TEST population.
