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
