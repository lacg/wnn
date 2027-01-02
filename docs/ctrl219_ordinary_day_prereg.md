# CTRL-219: the ordinary day, one set of flight conditions for every row (prereg)

**Status: FROZEN** (29/12/2026 14:45 EST, Luiz approved the plan of section 7). Nothing had been trained on these conditions, and no VAL or TEST drone flown on them, when it froze.

**Written 29/12/2026, before any training on these conditions and before any VAL or TEST flight on them.** Every number in sections 4 and 5 comes from
private drones (seeds from 219500001 on) that no training, VAL or TEST pool uses. Luiz ruled the points marked "ruled" on 29/12/2026.

The ordinary day replaces the present stress condition as the paper's result. There is no separate stress test. Nothing moves unless it is asked for: with the option
off, every trainer and scorer gives the same bits as before.

## 1. The conditions

Sources: **KTH** = Sanchez Roncero 2026, arXiv 2609.37316, Table II. **Graefe** = arXiv 2603.05944, section VI. Both flew a brushless Crazyflie. The rule is the wider range of
the two, unless ruled otherwise. "+-x %" is an even draw. "Shared" is one draw for the four motors, "per motor" is four draws on top of it.

| item | value | source | drawn |
|---|---|---|---|
| mass | +-10 % | Graefe (KTH 5 %) | per flight |
| inertia | +-20 % | both | per flight |
| thrust error, shared; per motor | +-5 %; +-3 % | KTH, ruled (Graefe 20 %) | per flight |
| motor wear, loss of thrust | 0 to 15 % per motor, even | **our assumption, no source**, ruled | training per flight, reading per drone |
| motor speed per command, shared; per motor | +-3 %; +-2 % | KTH | per flight |
| reaction torque, shared; per motor | +-20 %; +-5 % | Graefe; KTH | per flight |
| motor lag (nominal 0.20 s to settle), shared; per motor | +-20 %; +-5 % | Graefe; KTH (KTH's shared is 15 %) | per flight |
| centre of gravity, forward and sideways | +-2 mm each | Graefe's check on his real drone, ruled (section 2) | per flight |
| drag, forward; sideways | +-13.6 %; +-14.3 % | KTH | per flight |
| command delay | 8 to 12 ms | Graefe 8 ms, KTH 10 ms | per flight |
| attitude error: roll, pitch, heading | mean 0.3, 0, 0; std 0.8, 0.6, 6; at most 1.8, 1.5, 10 deg | KTH, ruled (Graefe +-15 deg each) | constant through a flight |
| velocity error: forward, sideways, up | mean 0, 0, -0.051; std 0.02, 0.02, 0.005 m/s | KTH | constant through a flight |
| battery | on; starts at 3.45 to 4.20 V | KTH's model and training range | per flight |
| sensor noise | today's, x1.0 | neither paper varies it | per step |
| hover command | nominal, no error | CTRL-218 | - |

- **The battery is simulated on its own.** The charge and the current pull the voltage down, and the firmware's voltage compensation is in the loop. At hover a start at 3.45, 3.70 or
  4.20 V gives 3.20, 3.46 and 3.98 V under load, and the compensation holds the motor speed within 0.2 %.
- **The attitude error is for every row**, the classical ones included, in training and on TEST.
- **Training and TEST use the same ranges** (ruled), with other drones and other seeds. **The result therefore holds for drones inside these ranges; it says nothing about drones outside them.**
- No controller is told any of these draws, and every model keeps its design values.
- There is no floor on thrust to weight. In 200 000 draws a full battery gives at least 1.38 (median 1.81) and a tired one at least 1.21 (median 1.59), so every drawn drone can hover.
- The older per-axis torque error is off: the errors of the single motors take its place.

## 2. Graefe gives some numbers twice

He uses two sets for two purposes. The small set is his check of the model against a real drone (section V: 4096 simulated drones around a measured flight). The large set is what
he trains with (section VI).

| item | check against his drone | training |
|---|---|---|
| centre of gravity | at most 2 mm | +-1 cm |
| inertia | at most 2 % | +-20 % |
| motor thrust and torque | at most 2 % | +-20 % |
| mass | at most 2 % (only in the caption of his Fig. 3) | +-10 % |
| motor dynamics | - | +-20 % |
| attitude | noise of 0.001 rad/s per 4 ms step | +-15 deg, constant |
| velocity | noise of 0.001 m/s per 4 ms step | - |

- Luiz ruled 2 mm for the centre of gravity. For inertia, mass and reaction torque we keep the training numbers. That is a choice: with his small set they would be 2 %.
- "Motor dynamics" may mean the lag, the speed per command, or both. We read it as the lag; the speed per command is KTH's.
- He does not say why he chose 20 %. He recommends +-10 to 20 % for mass, inertia and the motor model.
- He does not name the axes of the centre of gravity. We draw forward and sideways.

## 3. Today's conditions, for comparison

Read from the runs' own command lines.

| item | R3-B training (CTRL-196 / 218) | DWC, MLP, SF-PPO training (paper set) | TEST today |
|---|---|---|---|
| mass | +-38 % | +-38 %, and 30 % of the flights at thrust to weight above 2.5 | +-38 % |
| motors | x0.80 to 1.20 each | the same | x0.64 to 1.00, per drone |
| lag; inertia; delay | 0.20 s; nominal; none | the same | 0.16 to 0.24 s; +-20 %; 8 to 12 ms |
| noise; torque error per axis | x1.0; +-20 % | the same | x1.2; +-20 % |
| hover command error | +-10 % (none in CTRL-218) | +-10 % | +-10 % |
| least thrust to weight | none | none | 1.44 |

The day replaces all of it for every row. The high thrust-to-weight share of the learned rivals goes too, so all rows train on the same draws.

What the simulator had before: mass, joint inertia, shared lag, delay, wear per drone. The per-axis torque error existed with another meaning. New (Rust, CPU and Metal bit-identical):
lag per motor, speed per command, thrust, reaction torque, centre of gravity, drag, attitude and velocity errors, battery.

## 4. What the conditions do to the classical rows

The ordinary day with today's gains, 35 private drones x 100 flights. Tuning has not been repeated.

| row | hold succ % | stable % | tilt stable % | pos, m | tilt, deg | heading, deg | figure-8 succ % T = 15 / 5.5 / 3.5 s | RMSExyz, m |
|---|---|---|---|---|---|---|---|---|
| MPCOF tuned | 100.00 | 59.0 | 100.00 | 0.205 | 0.16 | 4.61 | 100.00 / 100.00 / 100.00 | 0.175 / 0.188 / 0.211 |
| PID + tilt correction | 100.00 | 58.5 | 100.00 | 0.206 | 0.08 | 4.65 | 100.00 / 100.00 / 100.00 | 0.174 / 0.189 / 0.201 |
| geometric tuned | 100.00 | 58.3 | 100.00 | 0.054 | 0.20 | 4.68 | 100.00 / 100.00 / 99.97 | 0.029 / 0.037 / 0.050 |
| LQI | 50.57 | 43.1 | 84.91 | 1.032 | 3.85 | 4.88 | 46.83 / 0.00 / 0.00 | 0.299 / none / none |

LQI has no correction of the tilt sensor's own error, which the other three rows have (CTRL-204, section 1).

**One item at a time** (20 private drones x 100 flights). Every flight is kept in every line of this table. Hold pos ; RMSExyz at T = 3.5 s, m:

| conditions | MPCOF tuned | PID + tilt correction |
|---|---|---|
| the ordinary day | 0.206 ; 0.211 | 0.207 ; 0.201 |
| without the attitude error | 0.141 ; 0.147 | 0.142 ; 0.137 |
| without the velocity error | 0.205 ; 0.208 | 0.205 ; 0.198 |
| without the battery | 0.206 ; 0.211 | 0.206 ; 0.200 |
| without the wear | 0.201 ; 0.210 | 0.201 ; 0.199 |
| without the thrust error | 0.205 ; 0.209 | 0.206 ; 0.199 |
| without the centre-of-gravity error | 0.206 ; 0.209 | 0.206 ; 0.200 |
| without the mass error | 0.201 ; 0.206 | 0.202 ; 0.196 |
| without the delay | 0.206 ; 0.210 | 0.207 ; 0.201 |
| without the lag error | 0.206 ; 0.210 | 0.207 ; 0.201 |
| without speed, torque, drag and inertia errors | 0.203 ; 0.206 | 0.205 ; 0.197 |
| none of the errors | 0.107 ; 0.121 | 0.109 ; 0.110 |

**The decided points, and what the other choice would have done** (same drones; succ % hold ; T = 3.5 s, then pos ; RMSExyz):

| choice | MPCOF tuned | PID + tilt correction |
|---|---|---|
| **as ruled** | 100.00 ; 100.00, 0.206 ; 0.211 | 100.00 ; 100.00, 0.207 ; 0.201 |
| shared thrust error +-20 % (Graefe) | 100.00 ; 99.90, 0.223 ; 0.230 | 100.00 ; 99.90, 0.222 ; 0.218 |
| wear up to 10 % | 100.00 ; 100.00, 0.203 ; 0.208 | 100.00 ; 100.00, 0.203 ; 0.198 |
| attitude error +-15 deg (Graefe) | 11.65 ; 7.60, 1.507 ; 0.574 | 11.55 ; 8.75, 1.507 ; 0.597 |
| no attitude error | 100.00 ; 100.00, 0.141 ; 0.147 | 100.00 ; 100.00, 0.142 ; 0.137 |
| centre of gravity +-5 mm | 100.00 ; 99.90, 0.207 ; 0.219 | 100.00 ; 100.00, 0.209 ; 0.203 |
| centre of gravity +-1 cm (Graefe's training) | 98.30 ; 92.80, 0.330 ; 0.234 | 98.70 ; 96.45, 0.241 ; 0.226 |
| battery starts at 3.70 V or more (KTH's evaluation) | 100.00 ; 100.00, 0.206 ; 0.211 | 100.00 ; 100.00, 0.207 ; 0.201 |

- Only the attitude error moves the classical rows much. **The day is mild for a corrected classical controller:** succ % will hardly separate the rows, the distances will.
- **stable % falls for every row because of the heading error alone** (without the attitude error it is 100 %). No row can see it, and it counts in the 5 deg bar. Its mean size is 4.7 deg. The column stays as it is. Beside it
  stands **tilt stable %**: the same rule on the tilt alone (mean tilt of the last 2 s at most 5 deg, and not diverged).
- The geometric row stands closer to the target because its position loop is three times faster. The offset of section 5 shrinks with the square of that speed.

## 5. The drift of an R3-B that was not trained for the day

CTRL-196's memories (s1, s2, s3; trained on today's conditions) on the hold, 20 private drones x 100 flights, 10 s. All flights are kept in every line. Mean distance from the target, m:

| conditions | R3-B s1 | s2 | s3 | PID + tilt correction |
|---|---|---|---|---|
| the ordinary day | 0.132 | 0.158 | 0.145 | 0.207 |
| without the attitude error | 0.108 | 0.130 | 0.111 | 0.142 |
| without the velocity error | 0.131 | 0.159 | 0.145 | 0.205 |
| without the centre-of-gravity error | 0.131 | 0.158 | 0.145 | 0.206 |
| without the battery | 0.132 | 0.157 | 0.145 | 0.206 |
| without the thrust error | 0.131 | 0.158 | 0.145 | 0.206 |
| without the wear | 0.130 | 0.156 | 0.145 | 0.201 |
| none of the errors | 0.108 | 0.127 | 0.120 | 0.109 |
| only the attitude error | 0.129 | 0.163 | 0.147 | 0.187 |

- **The attitude error causes it.** Every other item taken out alone changes R3-B by 0.002 m or less.
- An earlier look showed R3-B metres away. That was an average over a few lost flights that flew off about 100 m, all of them with the +-1 cm centre of gravity (hold succ 93.30, 91.00, 92.70 %;
  100 % for all three without it).
- **It is a standing offset, not a drift.** A wrong level is a constant sideways push. A 1 rad/s position law stops where its own pull equals it, about 0.17 m away per degree.
  In 20 s flights (60 per seed) R3-B's offset at 8 to 10 s and at 18 to 20 s agree: 0.105 and 0.102 m for s1 (correlation 0.96), 0.131 and 0.133 m for s2 (0.90).

**Would a plain integral carry the information?** The integral here is the measured sideways position minus the path, summed over time and clamped. No observer.

- Yes for the offset. It is constant within a flight and visible in the measured position. A controller without memory of it can only cancel the push by standing off. The sum keeps the
  value once the position error is gone.
- Checked on the PID + tilt correction, whose firmware-style position law has such a term (gain 0.2 against 0): with only the attitude error the offset at 18 to 20 s goes from 0.148 to 0.007 m.

| PID + tilt correction on the day, 10 private drones, every flight kept | hold pos, m | RMSExyz T = 15 | 5.5 | 3.5 |
|---|---|---|---|---|
| no integral | 0.205 | 0.173 | 0.188 | 0.200 |
| integral, gain 0.1 | 0.181 | 0.081 | 0.135 | 0.163 |
| integral, gain 0.2 | 0.175 | 0.076 | 0.124 | 0.152 |

- The limit: the sum also collects the way in from the start, about 1 m s. So it settles in 10 to 20 s and helps a 10 s hold only partly. A clamp near +-2 m s covers the values seen (95 % below 1.4 m s with the
  loop closed).
- What is not shown: that R3-B learns to use such an input. Without it a base trained on the day should keep its flights and carry this offset.

## 6. What must be tuned or trained again

A row tuned or trained on the old conditions is not a fair row on the new ones.

| row | tuned or trained on | needed for the day | program | time |
|---|---|---|---|---|
| R3-B | today's training conditions | train s1, s2, s3 | `scripts/ctrl219_ordinary_day.sh a`, `b` | 151 to 175 min per seed at 15 000 it before; about 1.25 times that (0.164 against 0.131 s/it at the start) |
| MPCOF tuned | CTRL-88, old conditions | tune | `fair.tune --controller mpcof --cell day` | about 65 min with 2 processes (estimate: 7.1 s per setting and drone) |
| PID tuned | CTRL-204, old conditions | tune | `fair.tune --controller pid --cell day` | about 50 min (5.6 s per setting and drone) |
| geometric tuned | CTRL-204, old conditions | tune | `fair.tune --controller geometric --cell day` | 41 min measured on the old conditions |
| PID + tilt correction | shipped gains, never tuned | nothing | - | - |
| LQI | never tuned; has no tilt correction | nothing | - | - |
| MLP (`c5`) | paper set | train s1, s2, s3, 8 settings each, pick on VAL | `rivals.mlp_trainer --pair day --arm c5` | 44 to 47 min per seed |
| SF-PPO (`r`) | paper set | train s1, s2, s3 | `rivals.ppo_trainer --pair day --arm r --iterations 15000` | 1.8 to 2.3 h per seed |
| DWC, largest circuit (`b1x`) | paper set | train s1, s2, s3 | `rivals.dwc_trainer dagger --pair day --arm b1x --device mps` | 241 and 246 min per seed, on the GPU |

- The learned rivals' times are from the old conditions; the day adds at most a quarter.
- `b1x` needs about 100 GB for its snapshots (`--snapshot-root`). The smaller DWC (`b1`, 636 min and more) and SAC (`b2`, 678 to 770 min) are wired too and not needed for one row per rival.
- The MLP and the DWC learn from the MPCOF teacher that reads the true drone. That teacher now also reads the true motors of the day. The centre of gravity and the battery are left to its own observer.
- **Tuning:** CTRL-204's procedure and score, unchanged: 160 settings, 5 then 20 of the tuning drones 1761778187 to 1761778206, the same four tasks. MPCOF gets the same procedure over the ranges of its
  CTRL-88 grid, starting from its present gains. That score takes 1 % of lost flights for 1 cm; CTRL-204's result says so and it stays.
- The input ladders of the learned controllers are fitted before the day is applied and are not refitted.

## 7. The runs and the reads, exactly

Site for all: `/Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site219_day2` (ABI 118). `PYTHONPATH=<site>:<repo>/src WNN_CTRL_SITE=<site> ALLIN_POS_SENSOR=mocap`.

1. **R3-B base.** `scripts/detach_launch.py /dev/null REPO -- scripts/ctrl219_ordinary_day.sh a PID...` (s1, s3) and `b` (s2). The spec is CTRL-218's without `--train-mass-jitter 0.38` and with
   `--ordinary-day day`. Each 15 000 it memory is read once on TEST. The launcher does it. No VAL read.
2. **The waiting R3-B arms** (CTRL-208, 216, 212, 211, 209). In `experiments/controller/r3b_arms.toml`: `spec = "ctrl219_ordinary_day"`, `site` = the site above,
   `reader = "wnn.control_bench.ordinary_day.read"`, `read_tag = "day"`. The reader writes the names that launcher waits for, attitude columns included. CTRL-211 brings its own wheel for training; that wheel must be
   rebuilt with this code first.
3. **Three tunings** (since CTRL-220 done by `scripts/ctrl220_sideways_integral.sh`, with and without a sideways integral; docs/ctrl220_sideways_integral_prereg.md), each `python -m wnn.control_bench.fair.tune --controller C --cell day --out logs/controller/ctrl219/tune_C.yaml`. The choice is frozen in a commit before its TEST read.
4. **Learned rivals**, nine trainings, as in section 6.
5. **The TEST read**, once per row and task, 35 drones x 100 flights: `python -m wnn.control_bench.ordinary_day.read --task hold|15|5.5|3.5 --out-dir logs/controller/ctrl219/data/test` with
   - `--id pidabp`, `--id lqi`;
   - `--name mpcof_day --tuned .../tune_mpcof.yaml`, `--name fpid_day --tuned .../tune_pid.yaml`, `--name fgeo_day --tuned .../tune_geometric.yaml`;
   - `--id mlpdayc5_sN`, `mlpdayr_sN`, `mlpdayb1x_sN`.

   That is 5 classical rows and 9 learned heads: 56 reads, about 1 to 5 min each on one core, besides R3-B's 12.
   The reader refuses a second read, a row trained or tuned elsewhere, and on TEST every condition but this one.

One paper row per rival kind (ruled 29/12). **Ruled 29/12:** which of the two PID rows stands in the table is decided on the tuning drones, not on TEST, by the lower tuning score; the number printed is its TEST read.
The final paper numbers follow the standing rule: freeze the winner, then one read on 35 fresh drones.

## 8. Limits

- Our mocap gives no heading. The heading is set at the start and carried by the gyro, so KTH's heading error is a wrong start heading that nobody can see. It stays (ruled).
- The simulator has no drag along the vertical, so KTH's +-40 % there has no place. Its thrust is a square law; Graefe's is a cubic (about 5 % in motor speed at hover).
- An offset centre of gravity acts from the first instant of an in-air start, with an untrimmed integral. A real drone trims on the ground and in the climb.
- In training the wear is drawn per flight, on TEST once per drone.
- KTH flew its own evaluation from 3.70 V. We use its training range for both. It makes no difference (section 4).
- The check in the second simulator (Crazyflow) does not carry the day yet, and refuses it.

## 9. Checks

- Rust: 978 tests, 939 passed, 0 failed, 39 ignored (the same 39 as before). They include the flag-off pins (off = the earlier bits) and CPU against Metal, bit for bit, for the day and for the new tilt values.
- Python: the 404 tests of `tests/control_bench_*` pass, 16 of them for the day.
- `src/wnn/control` is untouched (tree 355feb44), so the running queues' pin holds.
- A two-round MLP and an SF-PPO environment were built on the day as plumbing, on private seeds, and thrown away. No training was launched; no VAL or TEST drone was flown.

## 10. CTRL-216 on this base (added 29/12/2026 17:30 EST, before its first run)

Luiz, 29/12: CTRL-216 flies on the ordinary day, s1 to s3, in the place of CTRL-218, which is dropped (this base already flies without the hover input). CTRL-211 is dropped. CTRL-208 waits for CTRL-216's check.

- **One change against `r3bd`:** `--finer-cuts tilt_heading`, ten more cuts on each of the roll, pitch and heading error inputs. Run names `ctrl216r3bfd_s1` to `s3`, specs `experiments/controller/ctrl216r3bfd_a.toml` and `_b.toml`, launcher `scripts/r3b_arms.sh 216 a|b`.
- **Why:** on the old conditions these cuts flew steadier and closer but lost holds: a too strong first turn on drones with uneven wear and a command delay the arm had never trained with (docs/ctrl216_finer_cuts_holds.md). This base trains with that delay.
- **Expected:** tilt vs path, heading and RMSExyz better at every figure-8 period. **Guard:** hold success, tilt stable % and hold position not worse.
- **The check TEST is too small for,** on private drones, for each memory and its base of the same seed: `mismatch.tilted_holds --sweep delay` (0 lost at 8 and 12 ms, at 16 ms no more than the base) and `mismatch.day_push_holds` (at most 1 lost of 20 000).
- Read against `r3bd` of the same seed at 15 000 it, on the whole row. No VAL read.

## 11. CTRL-208 on this base (FROZEN 30/12/2026, before its first run)

Luiz, 29/12: CTRL-208 is held until CTRL-216 passes its check on private drones. It passed on all three seeds (docs/ctrl216_finer_cuts_holds.md, section 9).

- **One change against `r3bd`:** `--finer-cuts position`, ten more cuts on each of the two sideways position-error inputs, at +-0.0096, 0.0184, 0.0354, 0.0679 and 0.1303 m. CTRL-216's cuts are NOT in it. Run names `ctrl208r3bqd_s1` to `s3`,
  specs `experiments/controller/ctrl208r3bqd_a.toml` and `_b.toml`, launcher `scripts/r3b_arms.sh 208 a|b`.
- **The places are those of docs/ctrl170_prereg.md section 43,** chosen on recordings of the old conditions and not chosen again. The base's hold position on this day, 0.12 to 0.15 m, sits at their outer end.
- **Expected:** RMSExyz at T = 15 and 5.5 s and hold position better. **Guard:** hold success, T = 3.5 s success and tilt stable % not worse.
- **A limit known beforehand:** part of the offset comes from the constant attitude error, which finer position cuts cannot see. They can only make the drone answer to a smaller offset.
- Read against `r3bd` of the same seed at 15 000 it, on the whole row. No VAL read.
- **Trial:** 200 iterations of s1 ran; the memory has the base's 36 rows unchanged plus the two new ones. Its numbers are discarded.

## 12. Rulings of 30/12/2026 (Luiz)

- **CTRL-216 is ADOPTED** (ten more cuts on each of the roll, pitch and heading error inputs), on its three TEST seeds against `r3bd`: hold position 0.125 against 0.135 m, RMSExyz 0.126 / 0.122 / 0.115 against 0.129 / 0.115 / 0.127 m at
  T = 15 / 5.5 / 3.5 s, hold tilt 1.00 against 1.46 deg, hold success 100 % for both. It is further off at T = 5.5 s, and outside the trained ranges it lost more holds in two private probes (docs/ctrl216_finer_cuts_holds.md, section 9).
  **It is the R3-B base from here on.** CTRL-208 was already flying on the base before it (section 11) and is still read against `r3bd`.
- The DWC on the ordinary day is held until closer to the paper. Seed 1 was stopped after 3 of 5 folds and never read. (Lifted by Luiz on 31/12/2026: section 18.)
- Zhang's wider ranges: once, after the winner is chosen.
- IDS flows 7777 and 7778 are released once CTRL-208 is done and no controller run is flying or queued (`scripts/ids_release_after_ctrl208.sh`).
- **Hold length:** the 10 s hold stays the standard. Once the winner is frozen, the final paper rows also fly one 20 s hold, on the final run's fresh drones, because at 10 s MPCOF is still on its way in (docs/ctrl222_error_split.md,
  sections 5 and 11). No table changes; showing the 20 s numbers in a table needs Luiz's yes first.

## 13. CTRL-223: both sets of cuts together (FROZEN 30/12/2026, before its first run)

Luiz, 30/12, after CTRL-208 s1 was read: "yes, fly both sets of cuts together". Asked for before s2 and s3 of CTRL-208 were in.

- **One change against the base, `ctrl216r3bfd`:** CTRL-208's ten more cuts on each of the two sideways position-error inputs, on top of CTRL-216's (`--finer-cuts tilt_heading_position`). Same cut places as in each arm alone. The wiring
  starts from CTRL-216's of the same seed, and only the wires that go to the two new position rows differ from it. Neurons and address bits stay.
- **Run names** `ctrl223r3bfqd_s1` to `s3`, specs `experiments/controller/ctrl223r3bfqd_a.toml` and `_b.toml`, launcher `scripts/r3b_arms.sh 223 a|b`.
- **Expected:** RMSExyz and hold position near CTRL-208's, tilt vs path and hold tilt near CTRL-216's. **Guard:** hold success, T = 3.5 s success and tilt stable % not worse than CTRL-216's.
- **A risk known beforehand:** the neurons keep 24 address bits, so the two sets of new cuts share the same wires and each gets fewer than it did alone.
- Read against `ctrl216r3bfd` (the base) and `ctrl208r3bqd` of the same seed at 15 000 it, on the whole row. No VAL read.

## 14. CTRL-224: finer turn-rate cuts on CTRL-223 (FROZEN 30/12/2026, before its first run)

Luiz, 30/12, after CTRL-223 s1 and s2 were read: yes to the turn-rate cuts on CTRL-223, three seeds, alone.

- **Why:** the roll and pitch turn-rate inputs have no cut between 0.026 and 0.80 rad/s. On private drones CTRL-223 s1 and s2 spend about two thirds of the hold in that gap, on one side or the other, so the memory knows which way it turns but not
  how fast. CTRL-222 found that most of the hold's tilt is R3-B's own slow swinging, not sensor noise. That the coarse turn rate causes it is inferred; this arm tests it.
- **One change against `ctrl223r3bfqd`:** ten more cuts on each of the two inputs, five per side, in log steps inside the gap: +-0.046, 0.082, 0.144, 0.255, 0.452 rad/s (`--finer-cuts tilt_heading_position_rate`). Every old cut stays. The wiring starts
  from CTRL-223's of the same seed, and only the wires that go to the two new rows differ. Neurons and address bits stay.
- **Run names** `ctrl224r3bfqgd_s1` to `s3`, launcher `scripts/r3b_arms.sh 224 a|b`. One run at a time, lane b after lane a (Luiz, 30/12: IDS may fly beside one controller run, never beside two).
- **Expected:** lower tilt in the hold and at T = 15 s, less gain at T = 5.5 and 3.5 s, where much of the tilt error repeats with the path. **Guard:** hold success, T = 3.5 s success, hold position and RMSExyz not worse than CTRL-223's.
- **A risk known beforehand:** finer cuts spread the same flights over more cells, and the neurons keep 24 address bits, so the new cuts take wires from the old inputs.
- Read against `ctrl223r3bfqd` of the same seed at 15 000 it, on the whole row. No VAL read. The slow swinging is then measured on private drones with CTRL-222's probes.

**IDS beside the controller (Luiz, 30/12/2026, evening):** IDS may fly beside ONE controller run; with two controller runs IDS waits. This replaces the last line of section 12. Flows 7777 and 7778 were released at 18:21 EST beside CTRL-223 s3, and
`scripts/ids_release_after_ctrl208.sh` is removed. The other paused flows stay paused.

## 15. CTRL-225: a stricter calm reward on CTRL-223 (FROZEN 31/12/2026, before its first run)

Luiz, 31/12, after CTRL-223 and CTRL-224 were read on three seeds: yes, fly it.

**Ruling (Luiz, 31/12/2026): CTRL-223 is adopted = the R3-B base**, in place of CTRL-216. **CTRL-224 is not adopted** (Luiz, 31/12/2026): more tilt in the hold than CTRL-223 (2.15 against 1.57 deg, three seeds) and no closer at any speed.

- **Why:** most of the hold's tilt is a slow sway below 1 Hz (CTRL-222), and CTRL-224 showed that seeing slow turns better does not calm it. The turn-rate reward pays half at 0.3 rad/s from the rate the path needs. A sway that slow turns at only
  a few hundredths of a rad/s, where the reward still pays most of its value, so there is little to gain from stopping it. That this is why it sways is inferred; this arm tests it.
- **One change against `ctrl223r3bfqd`:** `--rate-half 0.1` instead of 0.3. The weight stays 1, the inputs, cuts, wiring and starts stay CTRL-223's. The value 0.1 is chosen by reasoning, not tuned.
- **Run names** `ctrl225r3bfqcd_s1` to `s3`, launcher `scripts/r3b_arms.sh 225 a|b`. One run at a time, lane b after lane a, so IDS flies beside it.
- **Expected:** lower tilt in the hold and lower tilt against the path at T = 15 s. **Guard:** hold success, T = 3.5 s success, hold position and RMSExyz not worse than CTRL-223's.
- **A risk known beforehand:** a steeper reward pays almost nothing for fast turns, so early in training, and at T = 3.5 s, it may guide less than the wide one; and turning less can mean correcting the position later.
- Read against `ctrl223r3bfqd` of the same seed at 15 000 it, on the whole row. No VAL read. The slow sway is then measured on private drones with CTRL-222's probes.

**Ruling (Luiz, 31/12/2026): CTRL-225 is not adopted; CTRL-223 stays the R3-B base.** TEST, three seeds, CTRL-225 | CTRL-223: hold tilt 1.30 | 1.57 deg; tilt vs path 1.59, 2.84, 5.90 | 1.62, 2.44, 4.75 deg (worse at T = 5.5 and 3.5 s on every seed);
RMSExyz .045, .045, .066 | .047, .048, .068 m; hold success 99.99 | 99.98 %.

## 16. CTRL-226: calm reward weight 3 on CTRL-223 (FROZEN 31/12/2026, before its first run)

Luiz, 31/12, after CTRL-225 s1 and s3 were read: yes, queue it behind CTRL-225 s2.

- **Why:** CTRL-225 s1 and s3 tilt more against the path than CTRL-223 at T = 5.5 and 3.5 s (s1 3.01 and 6.43 against 2.37 and 4.81 deg, s3 2.88 and 5.60 against 2.53 and 4.80). In the hold s1 leans the same (1.52 against 1.53 deg) and s3 less
  (0.99 against 1.52). Inferred: its reward, half at 0.1 rad/s, pays almost nothing once the turn rate is far from what the path needs, so it guides little at speed.
- **One change against `ctrl223r3bfqd`:** `--rate-weight 3` instead of 1; `--rate-half` stays 0.3. The term is weight * 2^(-|error| / half), so its slope near zero equals CTRL-225's, and at every rate it is three times CTRL-223's. The value 3 is
  chosen by this reasoning, not tuned. No R3-B arm has flown a weight other than 0 or 1.
- **Run names** `ctrl226r3bfqwd_s1` to `s3`, launcher `scripts/r3b_arms.sh 226 a|b`. One run at a time, after CTRL-227 (Luiz, 31/12, 16:30: CTRL-227 flies first), so IDS flies beside it.
- **Expected:** lower tilt in the hold and lower tilt against the path at all three speeds. **Guard:** hold success, T = 3.5 s success, hold position and RMSExyz not worse than CTRL-223's.
- **A risk known beforehand:** position and heading count for less beside a calm term of weight 3, so the drone may hold and follow the path less closely.
- Read against `ctrl223r3bfqd` of the same seed at 15 000 it, on the whole row. No VAL read. The slow sway is then measured on private drones with CTRL-222's probes.
- **TEST, seed 1 (read 01/01/2027, 04:31), CTRL-226 | CTRL-223, one pair, direction only:** hold succ 100.00 | 99.97 %, tilt stable 100 | 100 %, hold tilt 1.91 | 1.53 deg, hold position 0.103 | 0.068 m. Figure-8 at T = 15, 5.5, 3.5 s:
  succ 100, 100, 99.89 | 100, 100, 99.94 %; tilt vs path 1.73, 2.55, 5.29 | 1.53, 2.37, 4.81 deg; RMSExyz 0.073, 0.073, 0.109 | 0.048, 0.052, 0.076 m. Worse on tilt and on position.
- **TEST, seed 3 (read 01/01/2027, 07:16), CTRL-226 | CTRL-223:** hold succ 100.00 | 100.00 %, tilt stable 100 | 100 %, hold position 0.087 | 0.058 m. Figure-8 at T = 15, 5.5, 3.5 s: succ 100, 100, 99.97 | 100, 100, 99.86 %;
  tilt vs path 1.67, 2.26, 4.80 | 1.75, 2.53, 4.80 deg; RMSExyz 0.062, 0.060, 0.107 | 0.039, 0.040, 0.058 m. Tilt equal or a little better, position worse.
- **TEST, seed 2 (read 01/01/2027, 10:11), CTRL-226 | CTRL-223:** hold succ 100.00 | 99.97 %, tilt stable 100 | 100 %, hold position 0.101 | 0.068 m. Figure-8 at T = 15, 5.5, 3.5 s: succ 99.97, 99.97, 99.77 | 99.94, 99.94, 99.83 %;
  tilt vs path 1.54, 2.15, 4.60 | 1.58, 2.40, 4.64 deg; RMSExyz 0.078, 0.066, 0.101 | 0.053, 0.052, 0.068 m. Tilt a little better, position worse.
- **Three-seed means, CTRL-226 | CTRL-223:** hold succ 100.00 | 99.98 %, tilt stable 100 | 100 %, hold tilt 1.70 | 1.57 deg, hold position 0.097 | 0.065 m; tilt vs path 1.65, 2.32, 4.89 | 1.62, 2.44, 4.75 deg; RMSExyz 0.071, 0.066, 0.106 |
  0.047, 0.048, 0.068 m. The expected lower tilt did not come, and the guard on position fails in all three seeds. CTRL-227, the base since 01/01, is better on tilt and on position. **NOT ADOPTED (Luiz, 01/01/2027); its row is out of the table, its dashboard pages stay.**

## 17. CTRL-227: a reward for the lean the path needs, on CTRL-223 (FROZEN 31/12/2026, before its first run)

Luiz, 31/12: focus on the tilt vs path gap to MPCOF; yes, build and queue it after CTRL-226.

- **Why:** no term of the training reward pays for the lean the path needs (`docs/ctrl222_error_split.md` section 14). In the TEST table CTRL-223 is 1.62, 2.44 and 4.75 deg off it, MPCOF 0.32, 0.80 and 2.42.
- **One change against `ctrl223r3bfqd`:** `--lean-weight 1 --lean-half-deg 3`: weight * 2^(-angle / half), under the position term like the other terms. The angle is between the true thrust axis and the one the path's acceleration, the nominal drag and
  gravity ask for (`lean_term.rs`), the angle the tilt vs path column scores. In a hold it is the tilt from level. No controller, no teacher and no new input. Weight and half are chosen by reasoning, not tuned.
- **Wheel:** trained on `wnn7/site227_lean`, built from this commit's Rust, ABI 118. With the term off, 250 iterations of seed 1 give the same memory as `site219_day2`, bit for bit. TEST is read on `site219_day2`, like CTRL-223.
- **Run names** `ctrl227r3bfqld_s1` to `s3`, launcher `scripts/r3b_arms.sh 227 a|b`. One run at a time, after CTRL-225 and before CTRL-226 (Luiz, 31/12, 16:30), so IDS flies beside it.
- **Expected:** lower tilt against the path at all three speeds and lower tilt in the hold. **Guard:** hold success and T = 3.5 s success not worse than CTRL-223's.
- **A cost known beforehand:** CTRL-223 leans to correct its position, so less tilt may mean more position error. Hold position and RMSExyz are read beside the tilt, and Luiz weighs the two.
- Read against `ctrl223r3bfqd` of the same seed at 15 000 it, on the whole row. No VAL read. The split of section 14 is then repeated on private drones.
- **TEST, seed 1 (read 31/12, 19:51), CTRL-227 | CTRL-223, one pair, direction only:** hold succ 100.00 | 99.97 %, tilt stable 100 | 100 %, hold tilt 1.14 | 1.53 deg, hold position 0.075 | 0.068 m. Figure-8 at T = 15, 5.5, 3.5 s:
  succ 100, 100, 100 | 100, 100, 99.94 %; tilt vs path 1.25, 1.84, 3.01 | 1.53, 2.37, 4.81 deg; RMSExyz 0.055, 0.059, 0.078 | 0.048, 0.052, 0.076 m. Less tilt everywhere, 2 to 7 mm more position error.
- **TEST, seed 3 (read 31/12, 22:40), CTRL-227 | CTRL-223:** hold succ 100.00 | 100.00 %, tilt stable 100 | 100 %, hold tilt 0.71 | 1.52 deg, hold position 0.060 | 0.058 m. Figure-8 at T = 15, 5.5, 3.5 s:
  succ 100, 100, 99.97 | 100, 100, 99.86 %; tilt vs path 0.88, 1.89, 3.30 | 1.75, 2.53, 4.80 deg; RMSExyz 0.039, 0.044, 0.067 | 0.039, 0.040, 0.058 m. Same direction as seed 1.
- **TEST, seed 2 (read 01/01/2027, 01:37), CTRL-227 | CTRL-223:** hold succ 99.97 | 99.97 %, tilt stable 100 | 100 %, hold tilt 1.05 | 1.65 deg, hold position 0.071 | 0.068 m. Figure-8 at T = 15, 5.5, 3.5 s:
  succ 100, 100, 100 | 99.94, 99.94, 99.83 %; tilt vs path 1.03, 1.74, 3.08 | 1.58, 2.40, 4.64 deg; RMSExyz 0.052, 0.053, 0.075 | 0.053, 0.052, 0.068 m.
- **Three seeds, means, CTRL-227 | CTRL-223:** hold succ 99.99 | 99.98 %, hold tilt 0.97 | 1.57 deg, hold heading 3.59 | 3.37 deg, stable 71.6 | 72.6 %, hold position 0.069 | 0.065 m; tilt vs path 1.06, 1.82, 3.13 | 1.62, 2.44, 4.75 deg;
  RMSExyz 0.048, 0.052, 0.073 | 0.047, 0.048, 0.068 m. Tilt is lower on all three seeds in the hold and at all three speeds; the guard holds. **ADOPTED as the R3-B base (Luiz, 01/01/2027)**, in place of CTRL-223. Split: `docs/ctrl222_error_split.md` section 16.

**CTRL-228 (finer cuts on the path's acceleration input) is not built and not queued:** the check before it, on private drones, did not support its reason (`docs/ctrl222_error_split.md` section 14).

## 18. CTRL-229 and CTRL-230: the DWC on the ordinary day, both sizes (FROZEN 31/12/2026, before their first run)

Luiz, 31/12: queue the 1024 and the 16k, the 16k with lower priority, one story each. This lifts the hold of section 12.

- **Why both:** on the old conditions the 1024 did better overall than the 16k, so showing only the 16k could look like picking the weaker DWC.
- **CTRL-229, DWC 2x1024** (`mlpdayb1_s1` to `s3`): `rivals.dwc_trainer dagger --pair day --arm b1 --device cpu`, the four settings per seed, then `pick` (private VAL, pooled over the three seeds), as on the old conditions, which also ran on the CPU. TEST is read after the pick.
- **CTRL-230, DWC 2x16384** (`mlpdayb1x_s1` to `s3`): the one declared setting, on the GPU. It starts after CTRL-229 and only when no IDS flow is running or queued and 28 GB are free. The stopped seed of 30/12 starts again from zero.
- **Reads:** once per seed, hold and figure-8 at T = 15, 5.5 and 3.5 s, `site219_day2`, same drones and flights as every row. Launcher `scripts/dwc_ordinary_day.sh 229|230`.
- **Order:** after CTRL-227 and CTRL-226, one controller run at a time beside IDS. New R3-B runs go between two DWC seeds (Luiz, 31/12): the launcher starts no seed while an R3-B lane is flying or armed.
- **For the paper:** one DWC row, as for every rival. My recommendation to Luiz is the better of the two; not ruled yet.

## 19. CTRL-231: calm reward weight 2 on CTRL-227 (FROZEN 01/01/2027, before its first run)

Luiz, 01/01/2027: agreed, test the mix. CTRL-227 is the R3-B base since the same day.

- **Why:** on private drones CTRL-227 shrinks the error that repeats with the path (`docs/ctrl222_error_split.md` section 16). CTRL-226 seed 1 (calm weight 3, no lean reward) shakes less than CTRL-223 above 1 Hz at T = 5.5 and 3.5 s (1.04 and 1.45 against 1.29 and 2.30 deg),
  but its path-shaped error and its position error grow. Inferred: the lean reward may hold the path error down while the calm reward takes the shaking out. Written with only seed 1 of CTRL-226 read.
- **One change against `ctrl227r3bfqld`:** `--rate-weight 2` instead of 1; half stays 0.3 rad/s. The value 2 lies between CTRL-227's 1 and CTRL-226's 3; it is chosen by this reasoning, not tuned.
- **Wheel:** trained on `wnn7/site227_lean`, TEST read on `site219_day2`, both as CTRL-227.
- **Run names** `ctrl231r3bfqmd_s1` to `s3`, launcher `scripts/r3b_arms.sh 231 a|b`. One run at a time, after CTRL-226, so IDS flies beside it. The DWC of section 18 has no seed in the air then and waits for it, by its launcher's rule (R3-B first).
- **Expected:** lower tilt against the path than CTRL-227 at T = 5.5 and 3.5 s. **Guard:** hold success, T = 3.5 s success and hold tilt not worse than CTRL-227's.
- **A risk known beforehand:** CTRL-226 seed 1 lost 21 to 35 mm of position. Hold position and RMSExyz are read beside the tilt, and Luiz weighs them.
- Read against `ctrl227r3bfqld` of the same seed at 15 000 it, on the whole row. No VAL read. The split is then repeated on private drones.
- **TEST, seed 1 (read 01/01/2027, 13:05), CTRL-231 | CTRL-227, one pair, direction only:** hold succ 100.00 | 100.00 %, tilt stable 100 | 100 %, hold tilt 0.66 | 1.14 deg, hold position 0.097 | 0.075 m. Figure-8 at T = 15, 5.5, 3.5 s:
  succ 100 | 100 % at all three; tilt vs path 0.98, 1.92, 3.22 | 1.25, 1.84, 3.01 deg; RMSExyz 0.069, 0.064, 0.089 | 0.055, 0.059, 0.078 m. Less tilt in the hold and at T = 15 s, a little more at speed, position worse.
- **TEST, seed 3 (read 01/01/2027, 15:50), CTRL-231 | CTRL-227:** hold succ 99.97 | 100.00 %, tilt stable 100 | 100 %, hold tilt 1.04 | 0.71 deg, hold position 0.078 | 0.060 m. Figure-8 at T = 15, 5.5, 3.5 s: succ 100, 100, 100 | 100, 100, 99.97 %;
  tilt vs path 1.05, 1.98, 3.27 | 0.88, 1.89, 3.30 deg; RMSExyz 0.051, 0.054, 0.079 | 0.039, 0.044, 0.067 m. More tilt in the hold, unlike seed 1; position worse again.
- **TEST, seed 2 (read 01/01/2027, 18:44), CTRL-231 | CTRL-227:** hold succ 99.97 | 99.97 %, tilt stable 100 | 100 %, hold tilt 1.67 | 1.05 deg, hold position 0.102 | 0.071 m. Figure-8 at T = 15, 5.5, 3.5 s: succ 100, 100, 99.97 | 100, 100, 100 %;
  tilt vs path 1.39, 1.87, 3.17 | 1.03, 1.74, 3.08 deg; RMSExyz 0.075, 0.062, 0.084 | 0.052, 0.053, 0.075 m. Worse on tilt and on position.
- **Three-seed means, CTRL-231 | CTRL-227:** hold succ 99.98 | 99.99 %, hold tilt 1.12 | 0.97 deg, stable 69.7 | 71.6 %, hold position 0.092 | 0.069 m; tilt vs path 1.14, 1.92, 3.22 | 1.06, 1.82, 3.13 deg; RMSExyz 0.065, 0.060, 0.084 |
  0.048, 0.052, 0.073 m. The expected lower tilt at speed did not come, the guard on hold tilt fails on two of three seeds, and position is worse on all three. **NOT ADOPTED (Luiz, 01/01/2027); its row is out of the table, its dashboard pages stay.** Split: `docs/ctrl222_error_split.md` section 18.

## 20. CTRL-232 and CTRL-233: the lean reward at weight 1.5 and 2 on CTRL-227 (FROZEN 01/01/2027, before their first run)

Luiz, 01/01/2027: yes, weights 1.5 and 2, three seeds each, one story each.

- **Why:** CTRL-227's reward for the lean the path needs lowered the tilt in the hold and at all three speeds on all three seeds, for about 4 mm of position (section 17). Its weight, 1, was chosen by reasoning and never tuned. The calm rewards
  (CTRL-225, 226 and seeds 1 and 3 of 231) did not lower the tilt reliably. The weight is raised, not the half made stricter: CTRL-225's stricter calm reward shook more at speed.
- **One change each against `ctrl227r3bfqld`:** `--lean-weight 1.5` (CTRL-232) and `--lean-weight 2` (CTRL-233) instead of 1; half stays 3 deg. Both values are set beforehand, not tuned.
- **Wheel:** trained on `wnn7/site227_lean`, TEST read on `site219_day2`, both as CTRL-227.
- **Run names** `ctrl232r3bfqlhd_s1` to `s3` and `ctrl233r3bfqltd_s1` to `s3`, launcher `scripts/r3b_arms.sh 232|233 a|b`. One run at a time beside IDS, in the order 233 s2, 232 s2, 233 s1, 233 s3, 232 s1, 232 s3, so both weights have a seed early. The DWC of section 18 waits for
  them, by its launcher's rule.
- **Expected:** lower tilt against the path than CTRL-227 at all three speeds and lower tilt in the hold, more so at weight 2. **Guard:** hold success and T = 3.5 s success not worse than CTRL-227's.
- **A cost known beforehand:** correcting the position needs some lean, so hold position and RMSExyz may get worse. They are read beside the tilt, and Luiz weighs them.
- Read against `ctrl227r3bfqld` of the same seed at 15 000 it, on the whole row, and against each other. No VAL read. The split is then repeated on private drones.
- **TEST, CTRL-233 (weight 2) seed 2 (read 01/01/2027, 21:40), CTRL-233 | CTRL-227, one pair, direction only:** hold succ 99.97 | 99.97 %, tilt stable 100 | 100 %, hold tilt 0.49 | 1.05 deg, stable 70.3 | 69.9 %, err 3.86 | 4.01 deg, hold position
  0.083 | 0.071 m. Figure-8 at T = 15, 5.5, 3.5 s: succ 100, 99.97, 99.97 | 100, 100, 100 %; tilt vs path 0.70, 1.75, 2.76 | 1.03, 1.74, 3.08 deg; RMSExyz 0.059, 0.064, 0.083 | 0.052, 0.053, 0.075 m. Less tilt in the hold and at T = 15 and
  3.5 s, the same at T = 5.5 s; position 7 to 12 mm worse. Private-drone split of this seed (all / path-shaped / slow / fast, deg): hold 0.65 / - / 0.58 / 0.28 against 1.19 / - / 1.13 / 0.37; T = 15: 0.77 / 0.42 / 0.55 / 0.32 against
  1.10 / 0.51 / 0.89 / 0.39; T = 5.5: 1.81 / 1.33 / 0.73 / 0.97 against 1.78 / 1.23 / 0.84 / 0.96; T = 3.5: 3.01 / 2.33 / 1.14 / 1.49 against 3.28 / 2.43 / 1.36 / 1.65. The slow sway shrinks in all four flights.
- **TEST, CTRL-232 (weight 1.5) seed 2 (read 02/01/2027, 00:35), CTRL-232 | CTRL-227, one pair, direction only:** hold succ 100.00 | 99.97 %, tilt stable 100 | 100 %, hold tilt 1.11 | 1.05 deg, stable 71.5 | 69.9 %, err 3.89 | 4.01 deg, hold
  position 0.076 | 0.071 m. Figure-8 at T = 15, 5.5, 3.5 s: succ 100, 99.97, 99.94 | 100, 100, 100 %; tilt vs path 0.98, 1.69, 2.89 | 1.03, 1.74, 3.08 deg; RMSExyz 0.057, 0.059, 0.082 | 0.052, 0.053, 0.075 m. A little less tilt against the
  path at all three speeds, no gain in the hold; position 5 to 7 mm worse. Private-drone split of this seed (all / path-shaped / slow / fast, deg): hold 1.28 / - / 1.23 / 0.36; T = 15: 1.06 / 0.51 / 0.87 / 0.35; T = 5.5: 1.75 / 1.22 / 0.77 / 0.97;
  T = 3.5: 2.98 / 2.17 / 1.24 / 1.56. CTRL-227's are in the line above.
- **TEST, CTRL-233 (weight 2) seed 1 (read 02/01/2027, 03:29), CTRL-233 | CTRL-227:** hold succ 100.00 | 100.00 %, tilt stable 100 | 100 %, hold tilt 0.63 | 1.14 deg, stable 75.3 | 72.6 %, err 3.60 | 3.76 deg, hold position 0.080 | 0.075 m.
  Figure-8 at T = 15, 5.5, 3.5 s: succ 100 | 100 % at all three; tilt vs path 0.75, 1.69, 2.89 | 1.25, 1.84, 3.01 deg; RMSExyz 0.058, 0.064, 0.090 | 0.055, 0.059, 0.078 m. Less tilt in the hold and at all three speeds, position 3 to 12 mm
  worse. The halved hold tilt of seed 2 repeats. Private-drone split of this seed (all / path-shaped / slow / fast, deg), CTRL-233 against CTRL-227: hold 0.81 / - / 0.50 / 0.64 against 1.31 / - / 1.22 / 0.46; T = 15: 0.84 / 0.37 / 0.55 / 0.51
  against 1.40 / 0.40 / 1.24 / 0.50; T = 5.5: 1.80 / 1.28 / 0.67 / 1.07 against 1.90 / 1.27 / 0.92 / 1.07; T = 3.5: 3.05 / 2.35 / 1.11 / 1.52 against 3.15 / 2.33 / 1.30 / 1.59. Only the slow sway shrinks; the path-shaped error does not.
- **TEST, CTRL-233 (weight 2) seed 3 (read 02/01/2027, 06:16), CTRL-233 | CTRL-227:** hold succ 100.00 | 100.00 %, tilt stable 100 | 100 %, hold tilt 0.81 | 0.71 deg, stable 69.6 | 72.1 %, err 3.95 | 3.79 deg, hold position 0.074 | 0.060 m.
  Figure-8 at T = 15, 5.5, 3.5 s: succ 100, 100, 100 | 100, 100, 99.97 %; tilt vs path 0.77, 1.73, 3.07 | 0.88, 1.89, 3.30 deg; RMSExyz 0.048, 0.050, 0.082 | 0.039, 0.044, 0.067 m. Less tilt at all three speeds, a little more in the hold,
  position 6 to 15 mm worse.
- **CTRL-233 complete. Three-seed means, CTRL-233 | CTRL-227:** hold succ 99.99 | 99.99 %, tilt stable 100 | 100 %, hold tilt 0.64 | 0.97 deg (lower on two of three seeds), stable 71.7 | 71.6 %, hold position 0.079 | 0.069 m; tilt vs path
  0.74, 1.72, 2.91 | 1.06, 1.82, 3.13 deg (lower on 8 of 9 pairs, equal within 0.01 deg on the ninth); RMSExyz 0.055, 0.060, 0.085 | 0.048, 0.052, 0.073 m (worse on all nine). The expectation is met at speed on the mean, in the hold on two
  of three seeds; both guards hold. Heading at T = 3.5 s 3.22 | 2.91 deg. Ruling open, to be taken with CTRL-232's three seeds. Split: `docs/ctrl222_error_split.md` section 19.
