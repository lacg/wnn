# CTRL-110 arm r (PPO): checkpoint selection, TEST counting and seeds — ruling

Experiment-design ruling, 04/12/2026 11:45 ET. Plane: CTRL-110 (ab53959a). Code read (not changed):
branch `worktree-agent-a70a0f53a81e3e88b` @ 2d175345: `src/wnn/control/ppo_trainer.py`,
`logs/controller/ctrl110/ppo_sf.py`, `controller/ppo_env.rs`, `controller/cpu_score.rs`, `controller/att_err_ref.rs`,
`logs/controller/ctrl84/mlp_baseline.py`. The literature was read from the PDFs and the authors' code by paper-scout.
The per-paper records are in `docs/papers/` (section "Policy selection & result counting (04/12/2026)").

## 1. What the literature does

```
Paper                  | Final policy             | Seeds / reporting              | Failure def (tilt limit?)        | Tracking metric (crashes)        | Attitude term in reward
-----------------------+--------------------------+--------------------------------+----------------------------------+----------------------------------+-------------------------------
SimpleFlight (Chen 25) | fixed 15k epochs, final  | 3 seeds; ONE random seed flown;| code: z<0.1 or dist>1.0 m; NO    | xy MED, whole traj, 3-10 trials; | CODE: pose-gated uprightness
                       | ckpt; no best-ckpt code  | mean(SD) over flights, not seeds| tilt limit                       | crashes OUT (successful only),∞  | + yaw-RATE ("spin") bonus; not
                       |                          |                                |                                  |                                  | in the paper
OmniDrones (Xu 23)     | not stated; final ckpt   | not stated                     | code: z<0.1, dist>0.5, NaN; NO   | return only; code logs mean dist | pose-gated uprightness + spin
                       | in code                  |                                | tilt limit                       |                                  | bonus; no heading
Swift (Kaufmann 23)    | fixed 1e8 + 2e7 finetune | not stated                     | gate collision / box; no tilt    | racing; crashed laps invalid     | perception term only
Song 23                | "until fully converged"  | not stated                     | collision; no tilt               | lap time, successful runs        | none
Hwangbo 17             | not stated               | 5 runs (curves); flown: n.s.   | ground contact; 4% of 100 fail   | no numeric real error            | none
Molchanov 19           | fixed 3000/6000 it       | 5 seeds -> best 2 by train cost| not stated; no tilt              | mean |e_p| one fig-8; crashes n.s.| angle term, weight 0 in base
                       |                          | -> 1 picked by eye             |                                  |                                  |
Eschmann 24            | fixed 300k / 3M steps    | 50 sim seeds mu+-sigma; real:  | crash / leave box; no tilt       | xy err, RMSE; crashes OUT        | yes, -C(1-q_w^2)
                       |                          | first 10, "no cherry-picking"  |                                  | (fraction shown, e.g. 9/10)      |
DATT (Huang 23)        | fixed 20M steps          | main n.s.; ablations 5 runs    | "crash"; no tilt                 | 3-D mean err; partial crash n.s. | yaw only
Kaufmann 22 (benchmark)| fixed 50M interactions   | ALL 10 sim / 5 real, mean+-SD  | z<=0; no tilt                    | mean pos err; any crash -> cell  | yes (rotation block, 0.02)
                       |                          |                                |                                  | reads "crash"                    |
RAPTOR (Eschmann 25)   | teachers "best ckpt"     | 1 shared seed                  | box/vel/rate bounds; no tilt     | RMSE, 5 loops x 12 vehicles      | yes
                       | (criterion n.s.)         |                                |                                  |                                  |
```
n.s. = not stated.

What this means:
- **Nobody selects the final policy on a validation set.** The norm is a fixed training budget and its final
  checkpoint. RAPTOR's "best checkpoint" does not say what it is best on.
- **No paper fails an episode for tilt or attitude error.** Failure means a crash, ground contact, or losing the
  box or track. Attitude appears only as a reward *bonus* (SimpleFlight and OmniDrones in code, Eschmann, RAPTOR).
- **Tracking error is a position metric** (xy MED, 3-D mean, RMSE). Crashes are kept apart from it. They are
  dropped and reported as a count (SimpleFlight, Eschmann), or the whole cell becomes "crash" (Kaufmann 22).
- **Seeds are under-reported.** SimpleFlight flies one random seed out of 3. Only Kaufmann 22 and Eschmann (sim)
  report the mean over all seeds.

## 2. Why our VAL rule is the wrong selector for arm r

`stable` is defined in `cpu_score.rs:826` as `!diverged && mean_err <= 5 deg`. Here `err` is the geodesic angle to
`AttErrRef`. On tracking runs that reference is the classical position loop's commanded tilt with **yaw 0**. That is
the DAgger teacher's attitude law. So stable%, err° and steady° measure **agreement with the teacher's attitude
path, heading included**. The DAgger arms imitate that path. PPO never sees it. The smoke head held 0.13 m and
scored about 16° err. Because the reference pins yaw to 0, that number cannot tell a wobble apart from an
uncontrolled heading.

**Finding: arm r's reward is not SimpleFlight's.** SimpleFlight's code reward, rescaled by the
distance scale 5, is `e^-d (1 + r_up + r_spin) + 0.4 r_smooth`. Here `r_up = 0.5/(1+|1-up_z|^2)` and
`r_spin = 0.5/(1+yawrate^4)`, so the paper's λ = 0.4 matches 2.0/5.0. `ppo_env.rs` implements `exp(-1.2 d) + 0.4 r_smooth`.
That leaves out the uprightness and yaw-rate bonuses, and its 1.2 is the unverified constant that the file's own
docstring flags. The missing spin term is the most likely cause of the 16°. Restoring the code reward is a
**fidelity fix, not a change to the replication** (Rule 6b): fix it, with a flag-off identity test.

## 3. Ruling

1. **Selection: final checkpoint at a pre-declared iteration budget. No checkpoint selection.** This follows the
   literature and is trivially leak-free.
   - The VAL rule as is: **rejected**. It selects on a teacher-referenced criterion PPO was never trained on.
   - VAL position error with a stability gate: **rejected as the selector**. No paper does it, and it adds a
     selection degree of freedom.
   - Keep `--select-last 4` VAL scoring as a **logged diagnostic only**. It detects late collapse and goes into
     `__val.json`. It never picks the head.
   - Any change to the budget must be declared before the seeds launch, never after VAL has been seen. The HP
     choices for arm r (lr, iterations) may be tuned on VAL: the DAgger arms tune HPs on VAL too, so this is
     like with like.
2. **Reward: restore SimpleFlight's code reward** before any arm-r cohort run. That means `reward_pos` with exp(−d)
   and the pose-gated `r_up` and `r_spin`. Do **not** add a teacher-attitude or heading term. That would be our
   invention, and it would need its own labelled arm (r-att) if anyone wants it.
3. **Cheap diagnostic before launch.** Re-score the smoke head on VAL with the existing axis split
   (`axis_split::AxisAcc`) to split the 16° into tilt and yaw. This tells us whether the err column is measuring
   heading.
4. **TEST counting must be identical for every arm.** That means the same scorer on the 35-unit all-in (100 eps)
   and the fig-8 cell, with every column (stable, err°, steady°, pos, fails) for every arm. Add one column to every
   row: **track-fail %**, meaning D7 loss of track (> 1 m) or sim divergence. That keeps a PPO crash apart from a
   "teacher-attitude" non-stable episode. Our pos error charges crashed episodes for all arms, which is stricter
   than SimpleFlight's successful-only MED. State this in the table caption. Do not drop crashes for PPO alone.
   For arm r, report the pos and track-fail pair as the like-for-like comparison with the literature, and
   stable/err as the house criterion, labelled teacher-referenced.

## 4. Seeds

The literature implies nothing stricter than our rule. Its practice is weaker (one random seed of 3, or a seed
picked by eye). Ruling: **n=3 first (s1-s3), n=5 if ambiguous**, as for every arm. Report the mean±SD over **all**
seeds and never a best or picked seed. A collapsed PPO seed counts in the mean and is not re-run. Because PPO's seed
variance is higher, the chance of escalating to n=5 is higher, but the threshold is the same.

The smoke numbers above are plumbing checks only. They are not results.
