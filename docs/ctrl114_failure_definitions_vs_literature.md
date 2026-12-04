# CTRL-114: failure and error definitions vs the literature, and what we report as primary

Experiment-design audit and ruling, 04/12/2026 13:45 ET. Plane: CTRL-114 (b932ba65). Read only: no code, cache or
run was changed. Code was read on `main` @ 16ff11d5 (the side worktree). The live tree (ABI 83) has the same
definitions, minus the track-fail column. Literature: the "Policy selection & result counting (04/12/2026)" sections
of the 10 records in `docs/papers/`, and the CTRL-110 ruling `docs/ctrl110_ppo_selection_ruling.md` §1. Every
number below is read from a cache or log that is named beside it. None is estimated.

**Luiz's question:** are we harsher with ourselves than the literature, and should we rethink it?

**Short answer.**
- **Yes, on the all-in hold TEST and in err°.** Three choices there have no precedent in the 10 papers:
  - the "stable" failure rule: mean attitude error > 5° against the teacher-law reference;
  - heading inside err°;
  - pos charged over every episode.
- **No, on the tracking TEST.** It already follows the literature: a fail is loss of track at 1 m or a diverged sim,
  and RMSE is computed over the successful episodes only.
- **The strict rule costs the WNN almost nothing.** On the all-in it costs TRL2 2 fails out of 17 500 episodes.
- **It changes how other controller families read.** It does not measure the same thing for a learner that is not
  the teacher, so it is not neutral across rows. Example: mlptrc5 shows 1 956–3 189 "fails" per 3 500 episodes, but
  only 1–26 of them diverged.
- **The ruling:** make the literature-aligned columns primary and keep the strict ones next to them. This is a
  change of definition, so it needs Luiz's sign-off.

---

## 1. Inventory: where each definition acts

### (a) GA fitness during search

TRL2's argv, `logs/controller/ctrl48/C-S2-d_wposx2_a83_..._trl2_full_s1.out`, `[argv]` line 14:

```
--fit-aggregation zscore  --fit-weight-err-sq 0.2557  --fit-weight-steady 0.3580  --fit-weight-stable 0.2045
--fit-weight-pos 0.1818   --gate-stable 0.70  --gate-err 8.0  --att-err-ref tilt  --track fig8  --track-crash-m 1.0
```

- **Calculator.** The calculator is `src/wnn/ram/fitness/FitnessCalculatorControllerHarmonic.py`: the class is at
  :63, the gates at :111–165 and the stable term at :337. Its input row comes from `cpu_score.rs` and its Metal
  twin.
- **Attitude terms.** err², steady and stable carry 0.818 of the weight. All three are measured against `AttErrRef`.
- **Position term.** pos carries 0.182.
- **Gates.** stable ≥ 0.70 and err ≤ 8° are both attitude criteria.
- **No track-loss term.** Nothing in the fitness counts loss of track. CTRL-104's a2 term would be the first.

### (b) Stage-select and VAL hyperparameter selection

- **Stage-select.** `phased_ga.py:2546` `_stage_select_calculator` scores the union top-K on 20 VAL units
  (`--val-units 20`) with the run's own fitness, so the weights in (a) apply. It then adds a rank, `phased_ga.py:2442`
  `tail_rank_winner`, in which `select_tail.py` p99 is the 99th percentile of the per-episode mean attitude error. A
  diverged episode counts as +inf. `STABLE_BOUND_DEG = 5.0`.
- **VAL figure.** On tracking runs it is fig-8 at T = 5.5 s (runs.log START line 1917).
- **HP choices.** These are made by the same readout.
- **Summary.** Selection is attitude-referenced. Position is about 18 % of one of the two ranks.

### (c) All-in 10 s TEST

The cell is described in `ctrl83/cells.py:29–54`: wear U(0.64, 1.00) per motor, mass ±38 %, lag U(0.16, 0.24) s,
noise ×1.2, inertia ±20 %, latency 8–12 ms, a T/W ≥ 1.44 floor, and 35 units × 100 episodes.

- **err.** `controller.rs:1641` gives the geodesic angle `2·acos|q·q_ref|`, a full 3-axis rotation.
- **Reference.** `att_err_ref.rs` `ref_quat` sets the reference. On hold it is the classical position loop's
  commanded roll and pitch with **yaw target 0**. On tracking it is the G5 tracking law, which is the DAgger teacher's
  law.
- **diverged.** `controller.rs:1652` flags |ω| > 50 rad/s or a non-finite state. **There is no ground plane.**
- **stable and fails.** `cpu_score.rs:300,843` defines `stable = !diverged && mean_err ≤ 5°`.
  `fails = (1 − stable)·n` (`score_cell.py:220`, `long_score.py:158`).
- **pos.** `cpu_score.rs:700,781` averages each episode over the steps it actually flew. An episode that drifts away
  without diverging is charged its full drift. A diverged episode is charged its mean up to the divergence, with no
  penalty sentinel.
- **pos_ok.** `ctrl83/allin_pos.py` computes pos over the episodes that are **stable** in the 5° sense (Luiz,
  29/11).
- **Table.** `scripts/ctrl_seed_table.py:59` gives the columns stable, err, steady, pos, pos_ok, fails and
  track_fail. stable % is floored, so a single fail never prints 100 (`:150`).

### (d) Track TEST

`logs/controller/ctrl101/track.py` and `src/wnn/control/tracking.py:150` `summarize_sink`:

- **Crash rule.** `ref_table.rs:291–345` `TrackEpisode`: crash = D7, meaning the 3-D error is > 1.0 m or
  non-finite at any step, ramp included, or the sim diverges.
- **Success and fails.** success = not crashed and the metric window was reached. fails = n − successes.
- **Errors.** RMSE3, RMSExy and MEDxy are computed **over the successful episodes only**, which is SimpleFlight's
  rule.
- **fails equals track-fail.** A non-crashed episode always reaches the window, because the window starts after the
  ramp. So on this read **fails ≡ track-fail exactly**, and the 5° attitude rule plays no part.
- **Caption wording.** The caption at `ctrl_seed_table.py:783` says "fails = lost track (D7 1.0 m) or unstable". In
  the code, "unstable" means `is_unstable()` (sim divergence), not the 5° stable rule. The wording should say
  "or sim diverged".

### (e) In-run TEST line in runs.log

`ctrl101/queue_track.sh:266` writes the END line. It is labelled "[in-run TEST at 2 s on the VAL figure, NOT the
read]". It uses 2 s episodes on the tracking figure and the same stable rule as (c).

Example, TRL2 s1 (runs.log:1926): stable 78.9 %, `stable_fail=739/3500`. The same genome's read gives **0** hold
fails (all-in) and **382** track losses at T = 5.5 (runs.log:1928). The END line counts attitude disagreement, not
loss of track. It is a run-health line, and it must never be quoted as a result.

### (f) The new track-fail column (16ff11d5, not deployed)

- **Rule.** `controller/track_fail.rs`: lost = sim diverged, or the TRUE 3-D distance from the reference (track row
  or hold setpoint) is non-finite or > 1 m at any step. It is the same rule as D7 (pinned by a test).
- **Scope.** It is measurement only and applies to every row: WNN, MLP, PPO, rivals and row B.
- **Where it is wired.** It feeds `long_score.py` column 9, `allin.py`, `summarize_sink` and `ctrl_seed_table.py`.
- **Current state.** Live wheel ABI 83, so every cache prints "?".

---

## 2. Side-by-side with the literature

How to read it: "stricter" means the same controller would score worse under our rule.

- **Cross-row fair = yes** means every row is judged by the same yardstick, and the yardstick does not favour one
  controller family.
- **Cross-row fair = biased** means the rule is the same for every row, but it measures closeness to one particular
  law.

```
Definition              | Ours                                | Literature (papers)                                | vs lit       | Cross-row fair?
------------------------+-------------------------------------+----------------------------------------------------+--------------+--------------------------------
Episode failure (hold)  | diverged OR mean att err > 5 deg    | crash / ground / leave box or track: SimpleFlight   | STRICTER     | BIASED: the reference is the
                        | vs teacher-law tilt, yaw 0          | (z<0.1, d>1.0 m), OmniDrones (z<0.1, d>0.5 m),     |              | teacher's law, so a learner that
                        | (cpu_score.rs:843)                  | Kaufmann 22 (z<=0), Eschmann 24/25, Swift, Song,   |              | tracks by another attitude path
                        |                                     | Hwangbo (ground), DATT. No tilt limit in any of    |              | (MLP, PPO, MPCOF) is charged.
                        |                                     | the 10.                                            |              | WNN vs WNN: fair
Episode failure (track) | D7: > 1.0 m or diverged             | SimpleFlight 1.0 m (same); OmniDrones 0.5 m        | SAME         | yes
                        |                                     | (stricter); Kaufmann 22: any crash -> whole cell   |              |
                        |                                     | "crash" (stricter)                                 |              |
Attitude error metric   | geodesic, 3 axes, vs teacher-law    | not an evaluation metric in any of the 10. Reward   | STRICTER     | BIASED (as above), plus heading:
                        | reference, heading vs fixed 0 deg   | only: SimpleFlight/OmniDrones uprightness + yaw-   | (report)     | yaw share WNN TRL2 0.42-0.62 deg
                        |                                     | RATE bonus; Eschmann 24 -(1-q_w^2) (full rotation  |              | of 0.87-1.33 err; MPCOF-A 0.17,
                        |                                     | vs identity); Kaufmann 22 rotation block 0.02;     |              | PID 0.69, LQI 0.52 (radians
                        |                                     | DATT 0.5|psi| (yaw angle); RAPTOR orientation term |              | converted, see §2.1)
Heading                 | in err, steady, stable, p99 select  | evaluation: not stated anywhere. Training: DATT     | STRICTER     | absolute + ordering vs MPCOF
                        |                                     | penalises yaw angle; SimpleFlight yaw rate only    | (eval)       | (see §2.1)
Position error (hold)   | pos: every episode, a drifted one   | success-only: SimpleFlight (MED), Eschmann 24       | STRICTER than| yes (same rule) - but large for
                        | fully charged; pos_ok conditions on | (inferred from the table), Song (inferred);        | most, LOOSER | rows with many losses
                        | the 5-deg stable rule               | Kaufmann 22: cell -> "crash"                       | than K22     |
Tracking error          | RMSE3 / RMSExy / MEDxy over success | same (SimpleFlight MED successful-only, Eschmann   | SAME         | yes
                        | episodes + succ %                   | RMSE + #success)                                   |              |
Crash rate              | no ground plane; diverged count     | crash count / success fraction (Eschmann 9/10,     | n/a, maps to | yes
                        | lives inside track-fail             | Song %, Swift completion %)                        | track-fail   |
TEST disturbance        | every perturbation at once, 10 s,   | not stated as a joint cell in any of the 10        | not          | yes (absolute only)
                        | 35 units x 100 eps                  | protocol records                                   | comparable   |
Final policy selection  | stage winner on 20 VAL units by the | fixed budget, final checkpoint (all 10; RAPTOR's    | different    | yes for WNN arms; was NOT for
                        | attitude fitness + p99 att tail     | "best ckpt" criterion not stated)                  | (not a leak) | PPO (fixed in CTRL-110)
Seeds reported          | all seeds, mean, fails summed;      | Kaufmann 22 all 10/5; Eschmann 50 sim / first 10    | STRICTER     | yes
                        | stable % floored                    | real; SimpleFlight 1 random of 3; Molchanov picked |              |
                        |                                     | by eye                                             |              |
```

### 2.1 What the existing caches already show

All values are read from `logs/controller/ctrl83/data/*__all+pos-mocap-087307d6__10s.{json,npz}` (the all-in 10 s
read with the mocap sensor). The npz column 7 is err_yaw and column 5 is diverged.

```
Row (all-in 10 s, mocap) | stable % | fails/3500 | diverged | err deg | err_yaw deg | pos m (all) | pos_ok m
-------------------------+----------+------------+----------+---------+-------------+-------------+---------
TRL2 s1                  |   100.00 |          0 |        0 |   1.084 |       0.467 |       0.262 |   0.262
TRL2 s2                  |   100.00 |          0 |        0 |   1.021 |       0.473 |       0.395 |   0.395
TRL2 s3                  |   100.00 |          0 |        0 |   1.016 |       0.470 |       0.224 |   0.224
TRL2 s4                  |    99.94 |          2 |        0 |   0.867 |       0.415 |       0.179 |   0.163
TRL2 s5                  |   100.00 |          0 |        0 |   1.328 |       0.618 |       0.198 |   0.198
mpcofA                   |   100.00 |          0 |      n/a |   0.606 | 0.003 rad (0.17)|     0.347 |   0.347
pid                      |   100.00 |          0 |      n/a |   1.155 | 0.012 rad (0.69)|     0.348 |   0.348
lqi                      |    75.51 |        857 |      n/a |   4.317 | 0.009 rad (0.52)|     1.274 |   1.031
mlptrc5 s1               |    40.08 |       2097 |        1 |   8.594 |       2.098 |       0.430 |       ?
mlptrc5 s2               |    26.65 |       2567 |       24 |  14.769 |       5.278 |       1.053 |       ?
mlptrc5 s3               |    11.22 |       3107 |       26 |  14.298 |       4.744 |       0.987 |       ?
mlptrc5 s4               |    44.11 |       1956 |       22 |   9.460 |       2.575 |       0.681 |       ?
mlptrc5 s5               |     8.88 |       3189 |        7 |  12.028 |       3.870 |       0.659 |       ?
```

What this shows:

1. **For the WNN the strict failure rule is nearly free.** TRL2 has 2 fails in 17 500 episodes, and none diverged.
   Harshness is not what holds the WNN back on hold.
2. **For the MLP the rule does most of the work.** mlptrc5 has 1 956–3 189 "fails" per seed, and only 1–26 of them
   diverged. Whether the rest are real losses (> 1 m) is **unknown until the track-fail re-score**. The MLP rows are
   where the literature reading and ours may disagree most, and the same will hold for PPO arm r.
3. **Heading is a large share of err° for every row.** The geodesic does not add up axis by axis, so these are
   comparable shares, not exact parts.
   - WNN TRL2: yaw 0.42–0.62° within an err of 0.87–1.33°.
   - MPCOF-A: 0.17°. PID: 0.69°.
   - The yaw gap between WNN and MPCOF (~0.3°) is of the same order as the whole err gap (0.61 vs ~1.06°). That is
     a **provisional** reading: whether MPCOF's err lead is mostly heading needs the roll/pitch-only column (§3).
4. **On the track read the definitions are already the literature's.** TRL2's T = 3.5 losses (s1 3312, s2 2849,
   s3 1857, s4 1686, s5 1727 of 3 500, `ctrl101/data/*trl2*_T3.5.json`) are real D7 losses of track. They are not a
   by-product of a harsh definition.

**Latent bug found (raised, not fixed: logs/controller is read-only for this audit).** `ctrl93/long_score.py:159`
stores the RIVAL `err_yaw` in **radians** (`ax["err_yaw"]` straight from `classical_baseline.AXIS_FIELDS`). Line 123
stores the WNN/MLP value in **degrees**. The only marker is `meta.err_yaw_units = "scorer-native"`. No current
consumer reads column 7, but the first table that does will mix units across rows. Fix: convert at :159 (or record
`deg` for every row), with a cache-version bump.

---

## 3. Ruling: what is primary and what is secondary

The principle is that **failure means loss of the vehicle or the task**, as in all 10 papers. Error is reported over
the episodes that succeeded, beside the failure rate. The teacher-referenced attitude criterion stays as a house
column in every table. It is renamed so that nobody can read it as a crash rate. Nothing is dropped.

### 3.1 All-in standard table (the ctrl-seed-table EXPERIMENT block, the tick table, the paper)

```
PRIMARY (literature-aligned)                      | SECONDARY (house, strict, teacher-referenced)
--------------------------------------------------+------------------------------------------------------------------
track-fail %   lost > 1 m from setpoint or sim    | att-fail %    (today's "stable"/"fails": diverged or mean
               diverged (track_fail.rs)           |               attitude err > 5 deg vs the teacher-law reference)
pos m (succ)   pos over episodes NOT track-failed | err deg       geodesic incl. heading
tilt err deg   roll/pitch only: angle between the | steady deg    hold-window err, incl. heading
               reference and true thrust axes     | pos m (all)   every episode, drifted ones fully charged
               (heading-invariant)                | (tie-breakers cells M / min unchanged)
```

Proposed caption:

> "track-fail % = episodes that lost the setpoint by more than 1 m or whose simulation diverged. This is the
> literature's failure (SimpleFlight's 1.0 m reset threshold; there is no ground plane in our sim, so a fall trips
> the same rule). pos (succ) and tilt err are over the episodes that did not track-fail, as in SimpleFlight and
> Eschmann 2024. tilt err ignores heading. House columns: att-fail % counts an episode whose mean attitude error
> exceeds 5° against the classical position loop's commanded attitude (heading 0°). No paper we compare with uses
> such a criterion. err and steady include heading. pos (all) charges every episode. All columns use the same rule
> for every row. Means are over all seeds, with no seed selection."

### 3.2 Track table

The definitions are kept. Primary: succ % (= 100 − track-fail %), RMSExy (success), MEDxy (success). Secondary:
RMSE3, max, err°, steady°. Two changes:

1. The caption should read "fails = lost track (D7, 1.0 m) or sim diverged", not "or unstable".
2. Pre-column caches should print `track-fail` = `fails`, because the two are identical on this read (§1d). This
   is a display fallback, not a re-score.

### 3.3 Crash rate

There is no separate primary column for it. Our sim has no ground contact, and SimpleFlight's z < 0.1 m and
distance > 1 m both land inside our 1 m rule. If a diverged % is wanted, it must exist for every row first. The
rival scorer has no per-episode divergence today (`long_score.py` writes −1), so it stays out until it does.

### 3.4 Changes of definition mid-programme (need Luiz's sign-off)

1. **The headline failure moves from stable/fails to track-fail %.** That changes the paper's primary metric and the
   ADOPT readout (feedback: "adopt on the golden cell", judged on stable/err/steady/pos/fails).
   **No retroactive re-judging.** Arms already preregistered (CTRL-107, CTRL-109, CTRL-110, CTRL-108) keep their
   preregistered endpoints. The new primary applies to preregistrations written after sign-off.
2. **pos (succ) conditions on track-fail, not on the 29/11 "non-failed = stable" set.** Today's `pos_ok` is renamed
   `pos m (att-ok)` and moved to secondary, or retired.
3. **tilt err° is a new metric.** It needs a measurement-only Rust column in both scorers and the GPU twin, and a
   flag-off identity test. It is not derivable from the cached axis split: |v_x|, |v_y| are rotation-vector parts,
   not the thrust-axis angle.
4. **The rename stable → att-fail** in printed tables. Until 1–3 land, the table only gets the track-fail column
   (already merged) and the caption fix.

---

## 4. Ruling on training: do fitness and selection steer towards copying the teacher's attitude?

**Verdict: plausible by construction, unmeasured as a cost. Provisional.**

**The case for the steer.** Everything that ranks a genome is attitude agreement with the teacher law, heading
included:
- the fitness puts 82 % of its weight on attitude (err², steady, stable);
- both gates are attitude gates;
- the stage-select tail is the p99 attitude error.

Position is 18 % of one rank. Loss of track appears nowhere.

**The case against a large effect.** Under DAgger the memory is written with the teacher's labels. Imitation is the
learning target whatever the fitness says. The fitness only picks connectivity and the stage winner. So removing the
attitude or heading terms changes the **selection pressure**, not the imitation target. Expect a modest effect.

**Evidence that would settle it, cheapest first:**
1. **Free: offline re-rank of the existing stage-select pools.** The VAL HELD-OUT blocks in every run's `.out`
   carry each candidate's metrics. Re-rank each pool by pos only. If the winner changes rarely, or changes with
   TEST deltas inside seed noise, selection is not steering, and no arm is needed for selection.
   - Caveat: VAL has no track-fail on ABI 83, so pos stands in for it.
2. **Cheap: per-episode association on TEST.** Among TRL2's track-lost episodes, did the attitude error versus the
   teacher law rise before the loss (track trace col 36 has the verdict)? If it did, attitude agreement is a valid
   proxy for tracking and the steer is harmless. If losses occur with low attitude error, the proxy misses them, and
   that argues for CTRL-104's loss-of-track term.
3. **Decisive: a preregistered arm** (sketch below).

**Is CTRL-104 the right vehicle? No, not as one bundle.** CTRL-104 *adds* a time-weighted loss-of-track term (a2,
weight 0.20) and a 4–5 s horizon. Taking heading and attitude out of the fitness is a *different factor*. Bundling
the two would make any change unattributable. Run them as two arms, each paired against TRL2. Then if CTRL-104
passes, the second arm is re-tested on the CTRL-104 winner.

**Arm sketch: TY ("tilt-only selection").** Not preregistered or launched.
- **Hypothesis.** Does dropping heading from the attitude terms of the GA fitness, the gates and the stage-select
  p99 tail (roll/pitch thrust-axis error replaces the geodesic) cut track-fail at T = 5.5 and 3.5 without raising
  hold track-fail?
- **Change.** Only the err/steady/stable/p99 inputs become tilt err. The weights, labels, recipe and seeds are TRL2's.
- **Pairing and n.** Paired against TRL2 s1–s3, whose TEST caches exist, so only 3 new runs at ~1 h each. n = 3
  first, and n = 5 (s4, s5) if the result is ambiguous.
- **Primary endpoint.** track-fail Σ per seed at T = 5.5 and at T = 3.5 (track, all + mocap).
- **Supported** if the count is lower on 3/3 paired seeds at both periods. If 2/3, go to n = 5, and supported needs
  ≥ 4/5. Note that 3/3 is only p = 0.125 one-sided, so n = 3 cannot be more than provisional. That is why the
  escalation is stated in advance.
- **Guard.** Hold all-in track-fail must not rise on any seed.
- **Secondary.** RMSExy (succ), pos (succ), tilt err. err° is **expected to rise** (heading is no longer selected).
  The preregistration must say that this rise is not a loss under the new primary. That depends on the §3.4 sign-off.
- **Falsifier.** track-fail not lower on ≥ 4/5 at n = 5.
- **Cost.** Code first: a tilt-err scorer row in Rust plus the Metal twin, an ABI bump and flag-off identity. Then
  about 3.5 h heavy at n = 3.
- **Order.** Run the free re-rank (step 1) first. If it shows that selection never moves, TY drops in priority below
  CTRL-104.

---

## 5. Re-score plan (track-fail on the existing all-in caches)

**No live install is needed.** `allin.py` reads `CTRL84_SITE`, an unpacked wheel prepended to the scorer's
PYTHONPATH, and `ALLIN_DATA`, a separate cache directory (`allin.py:19,41`).

1. **Build the ABI-84 controller wheel** in the side worktree with `maturin build --release -m controller/Cargo.toml`.
   Build only: no `develop`, nothing installed. Unpack it to `/Volumes/.../wnn/abi84_site/`.
2. **Score from the side worktree.** Its scripts carry 16ff11d5:
   ```
   cd /Users/lacg/wnn/.claude/worktrees/main-merge/logs/controller/ctrl83
   ALLIN_POS_SENSOR=mocap ALLIN_DATA=<new dir>/data_abi84 CTRL84_SITE=<abi84_site> \
     <venv>/bin/python allin.py run --controllers <list> --streams 1
   ```
   The new directory leaves every ABI-83 cache untouched.
3. **Which caches, in this order:**
   - TRL2 s1–s5 (~1 min each);
   - l2bnmp_mocap s1–s5 (the hold base);
   - mpcofA, pid, lqi (~12 s each);
   - mpcofB, which is row B via `rowb_long.py` (cost not recorded in the cache);
   - mlptrc5 s1–s5 (~14 min each);
   - mlptrc s1;
   - then PPO arm r when it exists.
4. **Gates.**
   - **Identity:** every re-scored row must reproduce its cached stable/err/steady/pos/fails exactly. The column is
     measurement-only and pinned bit-identical. Any mismatch stops the batch: it would mean wheel or source skew.
   - **Track rows:** no re-score. `track_fail = fails` (§1d).
5. **What the split shows.** For each row, fails splits into track-fail and "attitude-only" (att-fail minus
   track-fail).
   - If the MLP's ~2 000–3 200 fails are mostly attitude-only, the MLP holds position and is penalised by the house
     rule. Its literature-aligned reading improves a lot, and the paper must say so.
   - If they are mostly track-fail, the MLP really loses the setpoint and the strict rule changed nothing.
   - For the WNN, expect track-fail ≈ 0–2 per seed. Confirming that is the point.
6. **Cost.** About 80 min of compute at one stream: WNN 10 × ~1 min, rivals under 1 min, MLP 6 × ~14 min.
   - It runs on the CPU scorer, as a light job beside one heavy run, never as a third heavy runner.
   - Schedule it when the CTRL-108/C109Q queue has a single heavy runner, or after C109Q ends.
   - It touches no live import, because it runs from the side worktree with a separate site and data dir.
   - Adding the roll/pitch columns needs a `long_score.py` change: save `err_roll` and `err_pitch` beside `err_yaw`,
     in degrees for every row (which fixes the §2.1 bug). If that change lands first, the same pass also gives the
     axis split. True tilt err° (§3.4 item 3) still needs the Rust column.
