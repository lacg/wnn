# IDS-96: is CIC-IoT capacity-bound? E host with a 500-per-class neuron cap — preregistration (08/12/2026)

**Status: FROZEN 08/12/2026 ~08:20 EST.** Approved by Luiz 08/12/2026 ~08:15 EST ("ok" to the proposal "a prereg for a
ciciot capacity arm, E with a 500-per-class cap (max500) on r20421 ... one flow of ~22 h, queued after the hosts").
Plane IDS-96. Script `scripts/ids96_queue_capacity.py`.

## Why
The first IDS-95 ciciot host (flow 7741, E recipe ported verbatim, r20421) reads TEST best_f1 · margin_val_cal
F1 91.37 / FPR 9.46 (fixed 0.5: 91.02 / 3.46) against the 5-seed trees RF 95.82 / 6.01 (raw, TRAIN-only top-20) and
RF 94.93 / 7.08 on the WNN's own 64b cut-E input (IDS-12 comment 07/12). Gap ~3.5-4.5 pp F1. Grid and GA both sit at
the neuron cap (grid 500 = 2 x 250, GA final 486) with 13.8 M cells over 1.14 M TRAIN rows; unswr's E (7593) uses
1.29 M cells over ~10x fewer rows. GW gave +0.29 pp on unswr, which cannot close a 3.5 pp gap alone.

## Arm
- Template: flow 7741 (IDS95-E-ciciot-...-max250-...-r20421). Exactly one key changes: `max_neurons` 250 -> 500.
- Same seed r20421, same split (random_3way, Protocol v2), same experiments (grid_search -> ga_neurons), worker ABI 34.
- FIFO behind the IDS-95 hosts (never reordered). Est ~22-30 h (more neurons per genome).

## Hypothesis and expected direction
H-cap: ciciot is capacity-bound at 250 neurons per class. Expected, paired vs 7741 on the same seed: TEST best_f1
F1 up (val_cal and fixed0), FPR not worse at fixed0; grid/GA neurons above 500 total (the cap no longer binds). If the
new run also sits at its cap (~1000), capacity is still binding (-> next step a larger cap or more bits). If F1 does
not move while neurons stay below the cap, capacity is NOT the bottleneck (-> look at encoding / features / threshold).

## What will not be claimed
n=1, one seed: a direction signal to decide where the next ciciot effort goes, not a result. Any adoption needs the
standard n=3 on r20421-23. Risk, watched: memory (~2x cells of 7741); the worker is watched for RSS climb.
