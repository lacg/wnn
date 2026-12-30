# CTRL-216, part 1: where the finer-cuts arms lose their holds, and what keeps their steadier flight

Sections 1 to 4 written 29/12/2026, before any flight of this story. No training, no change to production code, nothing chosen on TEST. Part 2 (a training arm with these cuts on the new base) is another agent's.

## 1. The facts to explain

Standard TEST hold, 35 drones x 100 flights, flights that got more than 1 m from the target (column `track_fail` of the stored reads), counted again here:

| arm (R3-B, 15 000 it) | s1 | s2 | s3 | drones 999901NN |
|---|---|---|---|---|
| CTRL-198: finer tilt and heading cuts, 10 s flights, 32 starts | 6 | 4 | 5 | 18: 2, 21: 2, 23: 4, 34: 6, 27: 1 |
| CTRL-200: the same cuts, 128 starts | 6 | 13 | 8 | 18: 5, 21: 6, 23: 11, 12: 3, 11: 1, 34: 1 |
| CTRL-208: finer sideways position cuts, 5 s flights, 128 starts | – | 36 | – | 34: 12, 23: 9, 21: 7, 18: 5, 12: 3 |
| CTRL-190, the parent of CTRL-198 | 0 | 0 | 0 | s4: 12 (15: 8, 32: 4), s7: 1 (18); s5, s6, s8, s9: 0 |
| CTRL-196 A, the parent of CTRL-208 | 0 | 0 | 0 | – |

So the coarse recipe is not immune: one CTRL-190 seed of nine loses 12 holds, on two OTHER drones. Its s1 to s3, the ones compared with CTRL-198, lose none.

The improvement: tilt vs path 0.69 / 1.73 / 3.89 deg against CTRL-190's 1.15 / 2.76 / 4.21 at T = 15 / 5.5 / 3.5 s (s1 to s3), and heading.

## 2. Questions and how each is answered

| question | measure |
|---|---|
| Does it happen outside TEST? | 200 new drones x 100 holds, seeds 99770101 to 99770300 (not TEST, the reserved block, VAL or training), CTRL-198 s1 to s3, CTRL-200 s1 to s3, CTRL-208 s2 and the parents CTRL-190 s1 to s4, CTRL-196 A s1 to s3. These drones are used up by it |
| What do the drones share? | per drone the wear of each motor, its imbalance about roll, pitch and yaw, the weakest motor, the mean; per flight mass, lag, delay, inertia, thrust error, start. How well each one alone separates lost from kept flights (area under the curve, 0.5 = nothing), against drones, not only flights |
| Which one does a loss NEED? | the same lost flight again with ONE property made nominal at a time, everything else and every random draw unchanged: is it still lost? |
| What happens in the flight? | traces of the lost flights, on TEST (already scored, development evidence) and on the new drones: when it leaves, which direction, tilt, motors at a limit, steady growth or one large move from the start |
| Why does the parent survive? | the parent's trace on the same flight; the size of its commands for the same tilt error |
| Little-trained cells? | the share of written cells read by flights that end badly, on the training simulator's recordings (the scorer's traces hold no input bits) |
| Where does the steadier flight come from? | how large the response is to a tilt error inside the old gap (0.45 to 11.5 deg), finer cuts against parent |

## 3. Read as

- A property is a cause only if making it nominal keeps most of the lost flights; a property that merely differs on the lost drones is a hint.
- *Motors out of thrust* needs motors at a limit BEFORE the drone leaves, not after it has tipped.
- What is seen on TEST counts only when the new drones show it too.
- Section 1's drones were seen first, so any rule that fits those five drones is a guess until it separates the new ones.

## 4. Files

`mismatch/lost_holds.py` (flights, repairs, traces), output `logs/controller/ctrl216/`; wheel `wnn7/site118_path`, CPU, nice 15, one process, 4 threads.

### 4.1 Added 29/12/2026, after the first traces, before its own flights

The traces suggest two parts: a larger first turn, and a weak return from a large tilt. In the traces the second is mixed with the first, so one more test: both policies start AT the target, not rotating, tilted by 0 to 60 deg (`mismatch/tilted_holds.py`, 20 of the new drones x 100 flights per tilt), CTRL-198, CTRL-200, CTRL-208, their parents, and CTRL-207 (more varied training drones).
If the finer cuts lose more of them from the same tilt, the weak return is a cause of its own; if not, only the first turn is.

### 4.2 Added 29/12/2026, after the repairs, before its own flights

Without the command delay almost no lost flight stays lost, and these arms never saw a delay in training (TEST: 8 to 12 ms). So: the losses against the delay itself, 0 to 16 ms, the same for every flight, on the 40 of the 200 new drones with the most uneven wear about roll and pitch (chosen by wear alone, `tilted_holds --sweep delay`).

### 4.3 Added 29/12/2026 15:30 EST, asked by the coordinator, before its own flights

The next arms train and are read on CTRL-219's ordinary day: a delay of 8 to 12 ms in training too, wear of 0 to 15 % per motor, a centre of gravity up to 2 mm off. Two questions: how large is the constant roll and pitch push there, and do the memories we HAVE, trained without a delay, still lose holds under it?
`mismatch/day_push_holds.py`: the 200 new drones again, with the ordinary day's push, mass and exact hover command; the parts it does not carry are named in the file.
If they lose none, the milder drones alone remove the losses, and the hold there cannot tell whether the delay in training was needed.

## 5. Result (29/12/2026)

**The answer:** the finer cuts let the policy react harder to a tilt error of 7 to 18 deg. That gives the steadier flight, and it also makes the first turn towards the target too strong for a drone whose command arrives 8 to 12 ms late and whose motors push it to one side. The tilt overshoots to about 45 to 58 deg in the first 0.3 s, and the drone is more than 1 m away before it is level again.
None of these arms ever flew with a delay in training.

### 5.1 It happens outside TEST too

200 new drones x 100 holds, flights lost: CTRL-198 s1 to s3 26 / 39 / 11; CTRL-200 s1 to s3 36 / 48 / 23; CTRL-208 s2 210. Parents: CTRL-190 s1 to s3 4 / 1 / 1, CTRL-196 A s1 to s3 0 / 0 / 1. CTRL-190 s4 146, for another reason (5.6).
On TEST CTRL-198 loses 14 of its 15 on drones 18, 21, 23 and 34.

### 5.2 What the drones share

How well one property alone separates lost from kept flights (0.5 = nothing, 1 = perfectly), lowest and highest of the seven finer-cuts memories:

| property | |
|---|---|
| size of the roll and pitch push of the wear | **0.83 to 0.90** |
| motor lag, longer is worse | 0.73 to 0.78 |
| push along the first turn, not against it | 0.62 to 0.86 |
| command delay, longer is worse | 0.58 to 0.75 |
| distance of the start | 0.59 to 0.70 |
| starts already rotating AWAY from the target | 0.58 to 0.78 |
| inertia, lower is worse | 0.53 to 0.64 |
| wear about heading, either sign | 0.36 to 0.50 on the 0-to-1 scale: not a cause |
| mass | 0.40 to 0.55: nothing |
| thrust error | 0.52 to 0.68: little |

- The push = what uneven motors do to the balance, as a share of the thrust. Of 393 losses, 348 fall on the quarter of the drones with the largest push. The TEST drones 12, 18, 21, 23 and 34 have 0.116 to 0.160 (median of all drones 0.083).
- The weakest motor alone separates less well (0.69 to 0.81): what counts is the imbalance. Weak motors on opposite corners cancel about roll and pitch, two on one side add up.

### 5.3 What a loss needs

The 243 lost flights again (CTRL-208: 60 of its 210), one property nominal at a time, everything else unchanged. Still lost:

| changed | of 243 | on TEST, of 78 |
|---|---|---|
| even wear | **1** | 1 |
| no command delay | **6** | 5 |
| start on the target | **12** | 2 |
| start level and not rotating | 40 | 27 |
| nominal lag | 141 | 52 |
| nominal inertia | 195 | 69 |
| nominal torque per motor | 194 | 64 |
| no thrust error | 201 | 70 |
| no sensor noise | 224 | 69 |
| nominal mass | 240 | 77 |

A loss therefore needs three things together: a push, a delay and a first turn. The noise row shows what a change that does not matter does: about one flight in ten is a narrow case and is kept after any change.

**The delay itself** (4.2): every flight with the same delay, the 40 most unevenly worn of the 200 drones, flights lost of 4 000:

| memory | 0 ms | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|
| CTRL-198 s1 / s2 / s3 | 0 / 1 / 1 | 3 / 6 / 1 | 13 / 21 / 4 | 33 / 42 / 16 | 69 / 94 / 40 |
| CTRL-190 s1 / s2 / s3 (parent) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 4 / 2 / 1 | 12 / 5 / 4 |
| CTRL-208 s2 | 11 | 51 | 118 | 232 | 435 |
| CTRL-196 A s2 (parent) | 0 | 0 | 0 | 1 | 7 |
| **CTRL-207 s1 / s2** (coarse cuts, trained with 0 to 24 ms, slower motors, wider mass) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | **0 / 0** |

The parents have the same fault, further out: they begin to lose at 12 ms. The arm trained on varied drones loses none up to 16 ms, and it shows how: on 60 flights that CTRL-208 s2 loses, its first 60 ms order 41 and 44 deg/s against CTRL-196 A's 78 and CTRL-208's 153, and its tilt after 8 s is the same as the parent's (0.69 and 0.58 against 0.70 deg).
**So training can teach a softer first turn without giving up the steady hold, at least with the coarse cuts.** Which part of CTRL-207 does it, the delay, the slower motors or the mass, was not separated.

### 5.4 What happens in a lost flight

- **When:** more than 1 m away after 0.6 to 1.0 s; nearly every loss is decided in the first 0.2 s. It is ONE large first move, not a slow oscillation.
- **How:** at the start the policy orders a turn towards the target. Median of the first 60 ms: 83 to 153 deg/s, against 44 to 78 for the parent on the same flights. Because of delay and lag the drone still speeds up when the order falls; peak tilt in the first 0.3 s 46 to 58 deg, parent 19 to 24.
- **Motors at their limit are not the rule:** in 69 of the 243 traced lost flights a motor is near full command for more than a quarter of the first 0.2 s; in the other 174 none is for that long. Nominal mass saves almost none. The older reading of SF-PPO's losses ("motors running out of thrust") does not carry over; three of its five drones (18, 21, 23) are the same, so it may be the same mechanism, but SF-PPO was not flown here.
- **Afterwards:** 39 to 79 % of them (by memory) are not back within 0.5 m after 10 s; the largest distance is 6 to 45 m in the median.
- **The parent survives** because its first order is weaker: on the same 243 flights it is lost 3 times and its largest distance is about 0.5 m, which is the start itself.

**Weak return from a large tilt: ruled out as a cause.** In the traces the return order looked weaker than the parent's. Tested alone (start on the target, not rotating, tilted; 2 000 flights per tilt), both recover everything up to 40 deg, and from 50 and 60 deg the finer cuts are as good or better:

| flights lost from | CTRL-198 s1 / s2 / s3 | CTRL-190 s1 / s2 / s3 | CTRL-208 s2 | CTRL-196 A s2 |
|---|---|---|---|---|
| 40 deg | 0 / 1 / 0 | 0 / 0 / 0 | 0 | 0 |
| 50 deg | 19 / 130 / 10 | 73 / 138 / 35 | 168 | 47 |
| 60 deg | 701 / 1282 / 915 | 971 / 1285 / 1191 | 1123 | 951 |

**Little-trained cells: no sign of it.** On the training simulator, reads of the roll and pitch neurons hit written cells as often as in the parent (hold 15 to 29 % against 18 to 27 %), and MORE often at larger errors (33 to 44 % above 12 deg). The lost flights themselves could not be checked: that simulator has no delay, and there almost none is lost.

### 5.5 Where the steadier flight comes from

Mean turn rate ordered against the tilt error, deg/s, roll, hold, training simulator (s1 / s2 / s3):

| tilt error, deg | CTRL-198 | CTRL-190 |
|---|---|---|
| 0.8 to 1.3 | 2 / 1 / 1 | 1 / 3 / 2 |
| 2.3 to 3.9 | 7 / 7 / 4 | 4 / 7 / 7 |
| 3.9 to 6.7 | 14 / 15 / 15 | 7 / 12 / 10 |
| 6.7 to 11.5 | **49 / 48 / 36** | 18 / 24 / 21 |
| 11.5 to 17.8 | **81 / 66 / 78** | 52 / 56 / 61 |

- The parent has no cut between 0.45 and 11.5 deg, so it cannot tell 1 from 10 deg by this input and gives one middling order. With ten cuts in the gap the order grows with the error: 1.7 to 2.7 times the parent's at 7 to 12 deg, 1.2 to 1.6 times at 12 to 18.
- So a tilt error is cut down sooner. Rms tilt error on the hold 2.3 to 2.8 deg against 2.7 to 3.7, on the slow figure-8 2.5 to 3.4 against 3.0 to 4.1. At T = 3.5 s most errors are above the gap, which fits the smaller gain there (3.89 against 4.21 deg).
- Heading the same way: rms 0.8 to 0.9 against 1.1 to 1.2 deg on the hold, and the order follows the heading error more closely (correlation 0.65 to 0.72 against 0.57 to 0.60).
- **The two effects have one cause.** The stronger order between 7 and 18 deg is what steadies the flight and what makes the first turn too strong. A fix must keep it and add the slowing down, not take it away.

CTRL-208 is different: its attitude response is about the parent's, and the finer SIDEWAYS cuts make it order the first turn harder (153 against 78 deg/s). It loses the most.

### 5.6 CTRL-190 s4: another fault

Its losses come at 4.6 to 8 s, on drones whose wear turns them about HEADING. The heading order falls to zero while the drone keeps turning at about 20 to 40 deg/s; past 100 to 130 deg of heading the sideways correction points the wrong way and the drone leaves. It is a heading failure of one seed, with nothing to do with the cuts.

### 5.7 On the ordinary day (CTRL-219)

The constant push there is milder: median 0.054 of the thrust against 0.083, 2 % of the drones above 0.11 against 25 %. Our memories, trained WITHOUT a delay, on 200 drones x 100 holds with that push (4.3), flights lost, and on the standard drones for comparison:

| memory | ordinary-day push | standard drones |
|---|---|---|
| CTRL-198 s1 / s2 / s3 | 8 / 7 / 9 | 26 / 39 / 11 |
| CTRL-200 s2 | 24 | 48 |
| CTRL-208 s2 | 43 | 210 |
| CTRL-190 s2, CTRL-196 A s2 | 0, 0 | 1, 0 |
| CTRL-190 s4 | 1 | 146 |

- The milder drones cut the losses but do not remove them. The rest falls on few drones, nearly all with a push of 0.10 to 0.15.
- **TEST is too small to see it:** 8 of 20 000 is 1.4 flights of 3 500. An arm can read 99.97 or 100 % there and still have the fault.
- Not carried here: battery, attitude and velocity error, drag, the motors' own lag and torque spread. They can only be read with CTRL-219's own flyer.

## 6. Suggestions, ranked for training on the ordinary day (none built, none run)

1. **Finer tilt and heading cuts trained on the ordinary day as it is (delay and wear in training), nothing else changed.** The delay is what the losses need and what these arms never saw. This keeps the cause of the steadier flight. Then the check of section 7.
2. **If losses remain: a longer delay in training than in the read, for example 0 to 24 ms, with some slower motors (CTRL-207's draw).** The only change with direct evidence: 0 losses up to 16 ms and a first turn half as strong. An arm trained on exactly 8 to 12 ms has no margin beyond 12. This would leave the rule "training and TEST from the same ranges", so it is Luiz's decision.
3. **Hold back finer SIDEWAYS cuts (CTRL-208) until 1 has passed the check.** They double the first order and lose about five times more than the tilt and heading cuts on the ordinary-day push. If they fly, not in the same arm as 1.
4. **A softer order far from the target,** as a cost on the turn rate ordered in the first moments or on tilt above about 30 deg. Reasonable from the mechanism, but not tested, and it can take away the strong order at 7 to 18 deg that gives the improvement. Only if 1 and 2 fail.
5. **Not for this problem: more flights per iteration.** CTRL-200 (128 starts) loses 107 where CTRL-198 (32 starts) loses 76, over three seeds each.
6. **Not for this problem: tilted starts (CTRL-211).** All memories already recover from 40 deg. It may help something else.

## 7. A cheap check: is the gap closed?

No training, private drones only, one process with 4 threads, about 10 minutes per memory. For a finer-cuts memory trained on the ordinary day and its coarse twin (the CTRL-219 base, seeds 1 and 2):

1. `tilted_holds --sweep delay`: **0 lost of 4 000 at 8 and 12 ms, and at 16 ms no more than its coarse twin.** Today the finer cuts read 13 / 21 / 4, 33 / 42 / 16 and 69 / 94 / 40 there. This is the sharp test: the drones are chosen by their wear and the losses are frequent enough to count.
2. `day_push_holds`: **0 or 1 lost of 20 000**, against 8 / 7 / 9 today.

- The coarse twins alone cannot answer it: they lose nothing at 8 ms even without a delay in training.
- Passing says that training on the ordinary day closes the gap. It does not say that the DELAY alone does, because that training has milder wear too. That would need a second training without the delay; not worth a run unless the paper wants to claim it.
- These drones (99770101 to 99770300) have now been seen. For choosing between arms they stay usable; not for the final 35.
- Both probes fly the standard simulator of wheel 118 and expect the old inputs. The new base has no hover-command input, so first check that the probe repeats that memory's standard read.

## 8. Measured, inferred, not settled

- **Measured:** the losses and where they fall, the repairs, the delay sweep, the tilted starts, the orders in the traces, the orders by tilt error.
- **Inferred:** that the stronger order at 7 to 18 deg causes BOTH the steadier flight and the losses. The size of the response, its place and the first turn agree on all three seeds, but the cut was not changed inside one memory. For CTRL-207, that the softer first turn is why it loses none.
- **Not settled:** whether finer cuts keep their gain once they learn the softer first turn (all CTRL-207 evidence is with coarse cuts); which part of CTRL-207 matters; losses on the figure-8, not looked at; whether SF-PPO's losses are the same mechanism.
- CTRL-208, and CTRL-200 and CTRL-190 s4 on the ordinary-day push, are one seed.


## 9. The check on the first ordinary-day pair, seed 2 (29/12/2026 21:40 EST; private drones, not TEST)

Before the probes, each memory was flown through the probe's own loader on one drone of its TEST read: all 11 columns identical, so the probes fly the published memory.

| probe | CTRL-216 `r3bfd` s2 | CTRL-219 `r3bd` s2 | rule of section 7 |
|---|---|---|---|
| delay sweep, lost of 4 000 at 0 / 4 / 8 / 12 / 16 ms | 7 / 15 / 29 / 41 / 68 | 12 / 12 / 20 / 29 / 40 | not passed |
| ordinary-day push, lost of 20 000 | 4 | 1 | not passed |
| **the full ordinary day** (`ordinary_day.read --task hold --private 200`), lost of 20 000 | **0** | **1** | added after the two results above |

- **The check as written is not passed.** The finer cuts lose more than their coarse twin in both probes.
- **The delay sweep no longer asks the right question.** It flies the old standard cell (motor wear up to 36 %, picked for the most uneven drones, thrust error and wider mass), and these memories trained on wear up to 15 %. The coarse twin loses 12 without any delay, where the old coarse memory of the same seed (CTRL-190) lost none: this is wear outside the training range, not the delay.
- The push probe carries the day's wear and centre of gravity on the old cell's other draws; it is nearer, and still not the day.
- **On the full ordinary day, the condition that is trained and read, the finer cuts lose none of 20 000 holds.** Tilt stable 100 % against 99.95 %. This test was added after the first two were seen, and it is one seed.
- So: inside the ruled ranges no lost-hold fault is seen on this seed; outside them the finer cuts are still the weaker of the two.

### Seed 1 (30/12/2026 07:40 EST; private drones, not TEST)

Same three tests, same order. Both memories repeat their TEST read on one drone (11 columns identical).

| probe | CTRL-216 `r3bfd` s1 | CTRL-219 `r3bd` s1 | rule of section 7 |
|---|---|---|---|
| delay sweep, lost of 4 000 at 0 / 4 / 8 / 12 / 16 ms | 3 / 6 / 11 / 18 / 37 | 10 / 14 / 17 / 24 / 32 | not passed |
| ordinary-day push, lost of 20 000 | 4 | 1 | not passed |
| the full ordinary day, lost of 20 000 | **0** | **1** | added after seed 2's first two results |

- As written, the check is not passed on this seed either. In the delay sweep the finer cuts lose fewer than the coarse twin up to 12 ms and more at 16 ms; on seed 2 they lost more from 4 ms on.
- On the full ordinary day both seeds lose none of 20 000, the coarse twins one each. One hold in 20 000 is not a difference.
- **Ruled (Luiz, 30/12/2026): the full ordinary day decides**, 200 private drones, at most 1 lost hold of 20 000 on each seed. The two probes stay on record, and we do not claim the finer cuts are safe on more worn drones. Seeds 1 and 2 pass. Seed 3 passes as well (below), so CTRL-208 is released.

### Seed 3 (30/12/2026; private drones, not TEST)

| probe | CTRL-216 `r3bfd` s3 | CTRL-219 `r3bd` s3 | |
|---|---|---|---|
| **the full ordinary day, lost of 20 000 (decides)** | **0** | **1** | passed |
| delay sweep, lost of 4 000 at 0 / 4 / 8 / 12 / 16 ms | 9 / 12 / 17 / 29 / 57 | 12 / 16 / 18 / 21 / 35 | on record |
| ordinary-day push, lost of 20 000 | 7 | 0 | on record |

- **The check is passed on all three seeds.** Tilt stable 99.45 % against 99.39 %.
- On all three seeds the finer cuts lose more than the base in the push probe and at 16 ms of the delay sweep. Both fly drones outside the trained ranges. The paper must not call the finer cuts safer there.
