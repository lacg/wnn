# CTRL-146 — path tasks beside the figure-8 (SimpleFlight shapes + waypoint mission) — PREREG **RATIFIED**

Status: **RATIFIED 11/12/2026 ~21:15 EST by Luiz ("ratify all"): every open choice A1-A5 and B1-B6 in §4 is accepted as drafted.** No score has been computed before ratification. A3 (polynomial junction draw) and A5 (smoothstep ramp instead of the code's straight leg) are OUR choices and get a paper footnote.
Plane: CTRL-146. Code: branch `ctrl146-path-tasks` (controller ABI 90).

## 1. What is read (scoring only, no retraining)

Same as the figure-8 read (`wnn.control_bench.scoring.track`, CTRL-101): the 35 CF2.1 TEST units 99990101–135 × 100
episodes, cell `all` + the mocap position sensor (`ALLIN_POS_SENSOR=mocap`), the same scorers, the Amendment-1 tracking
law (lead 0.15 s, k_d), the D5 40° clamp, the D7 rule (> 1 m 3-D from the reference at any step, or diverged = lost),
the 7-float per-episode sink, the cargo row-B probe (rows A / B / B88, row A == mpcofA gate).
Every reference is built in Rust (`controller/ref_shape_spec.rs`, `ref_mission.rs`), as a reference KIND
(`RefTraj::Shape`) that a training host or the PPO env can read later. It uses the same C² ramp from hover (1 s) and the
same P(0) shift as the figure-8, so every path starts on the vehicle, at rest.

Rows: B88 MPCOF tuned (cargo probe), TRPL2H5OTB10 base s1–3, OTB10TWT (2a) s1–3, OTB10TWTM (2b) s1–3, mpcofA (est-fed),
PID (derived-outer diagnostic), LQI, MLP mlptrc5.

## 2. Part A: SimpleFlight's other shapes (Chen et al. 2025, RA-L, arXiv:2412.11764, §V-A.1 p. 4–5)

| read | definition | source |
|---|---|---|
| `pentagram:0.5` / `pentagram:1` (Slow / Fast) | 5 vertices on a 0.7 m circle, visited 0→2→4→1→3, straight edges at a constant 0.5 / 1.0 m/s (edge 1.331 m), **2 laps** | paper: the vertex order and speeds; no size → the reference code's eval `NPointedStar(radius=0.7)` |
| `zigzag` | per axis on its OWN knots: dt ~ U[1, 1.5] s, knot values alternate in sign (U[0,1], U[−1,0]), linear from the origin; **20 s** | paper: [−1,1] m, 1–1.5 s, 0–2 m/s; the code's eval `RandomZigzag(max_D=[1,1,0], diff_axis=True)` |
| `poly` | chained quintic Hermite segments (C²), h ~ U[1.5, 4] s, junction p ~ U[−1,1]², v, a ~ U[−0.5,0.5]² per axis, redrawn (≤ 256 times) until the segment's peak speed ≤ 1 m/s; **20 s** | paper: degree 5, 1.5–4 s, 0–1 m/s, "C1–C3"; junction distribution not given (see A3) |

The random shapes fly 100 per-episode paths from fixed TEST seeds (zigzag 146001, poly 146002): flown episode j flies
draw j, the same path for every unit and every controller.

## 3. Part B: waypoint mission (ratified rules)

Precedent: Eduardo & Caarls 2022 (reached = ≤ 0.15 m from the waypoint, plus attitude/rate RMSE < 0.15).

- **Course (TEST set, fixed):** WP0 (0, 0) → WP1 (0.8, 0) → WP2 (0.8, 0.6) → WP3 (0, 0) → WP4 (−0.6, −0.6) → WP5 (0, 0)
  (m, WORLD xy relative to the reference origin, at the task's constant target altitude). The legs are 0.8 / 0.6 / 1.0 /
  0.85 / 0.85 m in five directions. WP0 is the origin: the vehicle starts from its displaced IC draw and must settle there
  first (Eduardo's "fly to the origin from a random start").
- **Time-slotted:** waypoint i owns slot i = [5i, 5i + 5) s. The slot end is its **timeout**. In slot i ≥ 1 the
  reference moves WP_{i−1} → WP_i on a 2 s min-jerk (rest-to-rest quintic, peak ≤ 0.94 m/s) transfer, then holds WP_i.
  The episode lasts 30 s with no ramp.
- **Settled at WP_i, radius r:** the 3-D distance to WP_i stays ≤ r for a **0.5 s dwell continuously**, inside slot i.
  **Time-to-settle** = the start of the first such dwell run, measured from the slot start.
- **Per-episode success (radius r)** = no D7 loss AND every waypoint settled at r. Radii read in one pass: **0.15** (primary,
  Eduardo), 0.3, 0.5, 1 m.
- **Path error per waypoint** = the xy cross-track distance to the segment WP_{i−1}→WP_i over the transfer (mean and max).
- **Reported (success % only, higher = better):** mission success % at each radius; per waypoint reach % and mean
  time-to-settle (s, over the settled); mean / max path error (m); and the shared track columns (succ %, succ@d, RMSExy,
  MEDxy, err°). The raw per-episode records are kept in the cache (`ep_mission`).

## 4. Open choices (need ratification)

- **A1** Pentagram size 0.7 m comes from the code, not the paper. Alternative: 1.0 m (the code's `NPointedStar` default).
- **A2** Pentagram laps: 2 (ratified). The paper reports "three single-run trials" and prints no lap count. Alternative: 1.
- **A3** Polynomial: the paper says C1–C3. A quintic with free junction states gives C² (p, v, a); the code is C² too.
  The junction distribution and the 1 m/s rejection are my proposal. Neither the paper nor the code makes them
  reproducible (the code draws in [−2.5, 2.5] with no speed bound).
- **A4** Random-shape length: 20 s (+1 s ramp). SimpleFlight does not print one. Also: 100 distinct paths per read here,
  against 5 trajectories × 2 repeats in the paper.
- **A5** Ramp: the C² 1 s ramp from hover replaces the code's 1 s straight leg from the centre (pentagram) and its
  velocity step at t = 0. This is the same convention as our figure-8.
- **B1** Time-slotted versus event-driven advance. In the time-slotted version the next waypoint is released at the slot
  end, not at settle. Event-driven advance would need a state-dependent reference in every host, including Metal; that is
  not built. The per-waypoint time-to-settle is still measured.
- **B2** Min-jerk 2 s transfer versus a step reference (Eduardo's "go to the waypoint", clipped at 1 m). A step would
  meet the D7 1 m rule at once on a 1 m leg plus any overshoot.
- **B3** The course, slot 5 s, dwell 0.5 s, radii {0.15, 0.3, 0.5, 1}.
- **B4** Eduardo's attitude/rate RMSE < 0.15 condition is **not** in the settle rule. The dwell plays the
  stability role. Adding it needs the hosts to pass attitude to the record.
- **B5** The waypoints are 2-D at constant altitude. Eduardo's course is vertical. A z-reference column does not exist in
  any host.
- **B6** The D7 1 m loss applies during the mission too (against the moving reference).

## 5. Not in scope

Retraining on the shapes (CTRL-113), the Metal path for the mission record (CPU-only; Metal refuses a mission loudly),
and the event-driven mission.

*Addendum (11/12/2026, implementation only, no rule change):* the Metal path for the mission record has since landed —
the kernel traces the tracking sink's own operands under FC_MISSION(14) and the host replays them through the same
MissionRecord (`replay_trace`), so `score_controllers_metal` no longer refuses a mission
(controller/ctrl146_metal_mission_tests.rs).
