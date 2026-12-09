# CTRL-144: T-bank input ranges for the T=3.5 launch-thrust failures (spec)

Author: flight-dynamics specialist, 09/12/2026. DESIGN ONLY: no source edited, no process touched (C142Q PID 30399,
IDS worker 46831 left alone). Plane: CTRL-144 (d4ea8e7c-9451-480e-bcd3-b005dfbeff2d). Parent: TRPL2H5OTB10 (OTB10,
`experiments/controller/ctrl142.toml` `[parent]`, ABI 86, tree 59785b2b).

## 0. Diagnosis this spec acts on (all frames named)

From `docs/wnn11_crash_onset_decomposition.md` and `docs/wnn11_flight_dynamics_review.md`:

- The T=3.5 failures are a thrust-magnitude problem. The thrust term carries 0.84-0.93 (median) of the vertical-acceleration
  error at onset (WORLD z up), and the tilt term is about 0. Onset happens at launch (t < 1 s) in 66/88/98 % of failures.
- The cause is a per-episode thrust surplus the anchor cannot carry. The anchor is the nominal-mass hover times (1+c)
  (`l2bnmp`), so the surplus is (1+c)²·w̄·m_nom/m − 1. Climbs: T/W 2.8-3.0, surplus +0.27..+0.56. Sinks: T/W ≈ 1.6,
  surplus ≈ −0.25. In s1 the ≥ +0.45 surplus bin fails 87 %.
- **Observability: the information exists, the encoding hides it.** `acc_z` is BODY-z specific force, which is +g in hover.
  Rotor drag is purely BODY-xy (`controller.rs::step_translation`), so `acc_z` = f/m exactly, up to IMU noise. At launch,
  with pwm ≈ anchor, `acc_z − g ≈ surplus·g`, so the student could read the T/W error within about 2 motor-lag constants.
  But its quantile ladder tops out at 10.70-10.77 m/s² (satobs s1-s3), so +10 % and +60 % share one address: 69-91 % of
  climb onset windows are past the top cut.
  `vz` has the same problem. Its source ladder spans ±0.12 m/s and its twin ±0.7 m/s, while |vz| at onset is 0.5-0.8 m/s
  and `vz_o` is past ±0.7 in 35-60 % of onset windows.
- `alt_err` is not saturated at onset (0-14 %). Tilt rows do not drive the vertical channel at onset.

## 1. Encoding changes, each separately ablatable

### (a) `--obs-accz-twin LO_B:LO_C:HI_C:HI_B` — a g-centred outer twin of `acc_z` (NEW flag)

- **What.** One more outer-twin row, `acc_z_o`. It carries the same raw value as `acc_z` (BODY-z specific force, m/s²,
  never rescaled). The source row `acc_z` keeps all 10 fitted quantile cuts, so hover and lobe resolution are
  byte-identical. The twin is constant inside (LO_C, HI_C).
- **Recommended:** `--obs-accz-twin 6.91:9.56:10.81:14.71`. In deviation d = acc_z − g (g = 9.81, the plant constant),
  C_dn = 0.25, B_dn = 2.90, C_up = 1.00, B_up = 4.90. There are h = bpf/2 = 5 cuts per side, log-uniform in |d|:
  m_k = C·r^k with r = (B/C)^(1/5), and the last cut exactly at B.
  - Up (r = 1.374): **11.18, 11.70, 12.40, 13.37, 14.71 m/s²**.
  - Down (r = 1.633): **9.40, 9.14, 8.72, 8.03, 6.91 m/s²**.
- **Why these bounds.**
  - HI_C = 10.81 and LO_C = 9.56 sit just past the fitted source outer cuts (10.70-10.77 and 9.60-9.62 on s1-s3), so the
    twin never repeats a source cut. The builder must assert m_1 > the per-run fitted source top cut, and m_1 < the
    fitted bottom cut (review §5.1).
  - HI_B = 14.71 = g·(1 + 0.50): it covers the climb surplus tail (+0.45..+0.56) and the T=3.5 |a| p999 of 14.2-14.3.
  - LO_B = 6.91 = g·(1 − 0.30): it covers the heavy tail (T/W 1.56, surplus −0.35, transient-limited) and the hold p01
    of 7.7.
  - The two sides are asymmetric because the plant is: the climb surplus reaches +56 %, the sink deficit −35 %.
- **Why fixed log-spaced cuts and not quantile.** A quantile ladder is fitted on the flown regime, which is mostly hover
  and slow figures. That is exactly why the current top cut sits at 10.77. The onset tail is about 1 % of the calibration
  samples, so a quantile fit would put at most one cut there whatever the extension. That would be fitting thresholds on
  data that saturates.
  Log spacing in |d| gives equal relative resolution: about 0.37 m/s² (4 % g) just past the source, coarsening to
  1.3 m/s² at the top. That is where launch climbs separate: the onset medians 11.2 / 11.5 / 12.8 fall in three
  different bins. Uniform spacing over 10.8-14.7 (0.78 m/s² bins) would merge 11.2 with 11.5 and waste resolution
  past 13.4 (p99).
- **Code impact: Python only, no Rust, no ABI change.**
  - The Rust twin is a generic source-index copy (`tail_extra.rs`, `MAX_TWINS = 12`). OTB10 uses 9 twins, so this one
    makes 10.
  - The flag appends the `acc_z` index to `outer_twins_kw`.
  - The cuts come from a centred, asymmetric variant of `OuterTwins.cuts`.
  - `acc_z_o` must be **excluded from `ZERO_REFERENCED`**: `feature_layout.py:123` adds every twin name today.
  - Its FAMILY is T.

### (b) vz twin reach: `--obs-outer-twins ... vz=0.11:1.2` (VALUE change, no code)

- **What.** Only the twin bound B changes, from 0.7 to 1.2. The source `vz` row (10 quantile cuts, ±0.12 m/s at about
  2 σ_vz steps) is untouched, so hover resolution is identical. The twin is still constant inside ±0.177.
- **New `vz_o` cuts:** ±0.177, 0.286, 0.462, 0.745, 1.20 m/s (r = 1.613). The old cuts were 0.159, 0.231, 0.334,
  0.483, 0.70.
  - At onset (|vz| 0.5-0.8) the reading now falls between the 0.462, 0.745 and 1.2 cuts instead of being past 0.7.
  - At |e_z| = 0.3 m and vz = 0.8 m/s, the 1 m crash is less than 1 s away, so past 1.2 m/s the episode is committed and
    finer resolution there buys nothing.
  - Cost: the T=3.5 |vz| p99 (0.35-0.46) is now resolved by 3 twin cuts instead of 4.
- **Code impact:** none. It is a flag-value delta that flies under lineage `mode = "tree"`.

### (c) Thrust reference: NEEDED as a separate arm, and observable without privileged information

- **Why A cannot carry it.** `acc_z` (and its twin) measure the thrust surplus against g. On the lobe the correct thrust
  is f_ref/m = √(a_cmd,x² + a_cmd,y² + g²), which reaches 11.73 m/s² at T=3.5. The sinks are deficits *against f_ref*:
  f/m at onset is 9.2-10.2 vs f_ref 10.1-10.9 (s2: 25 of 44 failures). They are invisible relative to g. A RAM neuron
  would have to combine `acc_z`, `acc_z_o`, `ar_x` and `ar_y` inside one 24-bit address, and review §1 shows the outer
  `ar` cuts are rarely sampled.
- **Flag: `--obs-thrust-err`**, one row `fz_err = acc_z − √(a_cmd,x² + a_cmd,y² + g²)` [m/s², frame-invariant scalar:
  measured BODY-z specific force minus the commanded thrust-vector magnitude]. a_cmd (WORLD xy) is exactly the vector
  `tilt_ref_err.rs::tilt_ref_track` already forms: ar(t+lead) + ω²e + 2ζω·ev, with ω and ζ as there. Requires
  `--att-err-ref tilt`, which is on in OTB10.
- **No privileged information.** It uses only rows the student already reads (IMU `acc_z`, mocap e/ev, the reference
  ar) and the constant g. There is no mass, no thrust coefficient, no estimator state and no MPCOF part, which is the
  same precedent as `tilt_ref_track` (Amendment 2). A real Crazyflie with mocap computes it on board.
- **Ladder.** It is a ZERO_REFERENCED row: the centred quantile ladder (inner pairs) plus a fixed outer reach,
  K = 2 kept pairs, outer to −2.9 / +4.9 m/s² (the same physical bounds as (a)).
- **Cost.** It is a new computed row, so Rust + Metal + an ABI bump (§2).

### (d) `alt_err` range: NO change in this story

It is in range at onset (0-14 % past). Changing it would confound the attribution of (a)-(c). It does saturate later:
s1 drift onsets 44 %, and the s3 pi-integral share reaches −1.06 m (p01 at T=3.5). If B leaves drift-onset failures, an
`alt_err` twin (for example `alt=0.43:1.0`) is a follow-up story, not part of these arms.

## 2. Files that change together; ABI; flag-off identity

**(a) Python-only, ABI 86 unchanged:**

- `src/wnn/control/outer_twins.py`: the centred, asymmetric twin cuts and the `acc_z` source.
- `feature_layout.py`: `_tail_extra_block`, `outer_twins_kw`, FAMILY, and the `ZERO_REFERENCED` exclusion.
- `evaluator.py`: `_outer_twin_cuts` and the `ControllerSpec` field near line 356.
- `tracking.py`: argument and resolve, plus the twin-source ≥ fitted-cut assert.
- `phased_ga.py`: provenance token.
- `controller_grid_search.py`: spec forwarding.
- `wnn/ram/experiments/params.py` `KNOWN_PARAMS` (only if any flow reads it).
- `tests/controller_feature_layout.py`.

The other `outer_twins_kw` call sites (dagger, reward_gated, ga_memory, arch_adaptation, evaluator) need no edit,
because they read the spec. The sat/onset probes are generic over `feature_names`.

**(c) Rust + Metal, ABI 86 → 87:**

- `controller/tail_extra.rs`: the `fz_err` row, emitted after the twins.
- `controller.rs` `compute_features`.
- `cpu_score.rs` and the trainer feed (`dagger_train.rs` record path).
- `shaders/controller_rollout.metal` `xt_apply`, plus Params / TrainParams words.
- `metal_controller.rs`.
- `lib.rs`: ABI bump and the `obs_thrust_err` keyword.
- `_accel.py`: ABI assert and keyword.
- All of the (a) Python files.
- `cargo test`: a CPU/GPU parity sweep and flag-off pins (no "parity from Python").

**MCU exporter (`scripts/export_controller_c.py`).** OTB10 is already refused for its tracking rows. Add
`obs_outer_twins`, the acc_z twin and `obs_thrust_err` to `_feature_refusals`, so a future tracking export cannot drop
them silently.

**ABI collision.** The unmerged `wnn11-feature-specialisation` branch is also at ABI 87. Whichever merges second takes 88.
Its `fsn_tables/*.json` physics and NMI tables and `feature_quanta.py` must learn `acc_z_o` (FAMILY T; pair it with
`acc_z` as one merged unit, review §5.1) and `fz_err` (T group T2/T3).

**Flag-off bit identity (gate).** With every new flag off, the layout, the thresholds and the scores must be
byte-identical. The checks:

- (a)/(c) code with the flags off reproduces OTB10 s1 under the determinism gate. Use `[lineage] mode = "determinism"`
  even for (a): `src/wnn/control` moves, so the `tree` pin no longer holds. `ref_src` = tree 59785b2b, `ref_site` = the
  ABI-86 wheel.
- The `cargo test` flag-off pins.
- The cached rescore gate.

## 3. Arms (n=3, paired vs TRPL2H5OTB10 s1-s3, seed-major, folds 5)

| arm | delta vs OTB10 | hypothesis |
|---|---|---|
| **A** `trpl2h5otb10az` | `--obs-accz-twin 6.91:9.56:10.81:14.71` + replace `vz=0.11:0.7` → `vz=0.11:1.2` | Ranging the thrust-state rows lets the T bank see the launch surplus: T=3.5 climb failures down, hover kept. |
| **B** `trpl2h5otb10azf` | A + `--obs-thrust-err` | Thrust error against the lobe demand also fixes the lobe sinks and the drift onsets. |

An optional decomposition, flown only if A wins: an arm with `--obs-accz-twin` alone, to split acc_z from vz.

**Read.** All of these, scored as the stages in ctrl142.toml, plus a re-run of the crash-onset script on the new tags:

- the all-in 10 s mocap table (35 TEST units × 100 episodes, MPCOF eq-info row);
- the figure-8 T = 15, 5.5 and 3.5 runs;
- the T=3.5 track-fails;
- satobs;
- crash onset: fail rate by surplus bin, the onset thrust Δv_z, and the share of `acc_z_o` / `vz_o` samples past their
  outer cut.

**Predicted (A):**

- The T=3.5 fail rate falls, mostly in the ≥ +0.30 surplus bins. That is the s1 87 % bin and the s3 10-20 %.
- The climb share of failures falls.
- `acc_z_o` sits past its outer cut on less than 2 % of samples at T=3.5. The onset thrust Δv_z falls.
- Hold err/steady and T=15/5.5 stay unchanged within seed noise, because the source rows are untouched.
- The s2 sinks change little.

**Predicted (B):**

- All of A, plus fewer sinks (s2) and fewer s1 drift onsets.
- At T=3.5, tilt or lobe height error should not get worse.

**Falsifiers.** Each one checks a separate link in the diagnosis:

- **Wiring vs observability.** Suppose `acc_z_o` is in range and is sampled by the T-bank neurons (connectivity diagnostic
  on the winners), yet the ≥ +0.30 surplus fail rate does not move. Then observability was not the binding limit.
  Next, check whether pwm − anchor at onset reaches the `--delta-max` / T-range authority, and the 50 ms motor lag.
- **Dilution.** If T-bank neurons do not sample `acc_z_o`, that is a wiring null, not a physics null. It points to the
  FSN programme, not to dropping the lever.
- **Hover cost.** Hold worse with A means the extra row is diluting addresses, not that resolution was lost.

## 4. Risks

1. **Address dilution.** Each added row lowers the chance that a fixed 24-bit neuron samples any given row (the review's
   mixed-width and FSN concern). The source rows' resolution is untouched by construction.
2. **The thresholds must not be fitted on saturating data.** The twin and outer cuts are fixed physical numbers. The
   only per-run fit dependence is the m_1 > source-cut assert.
3. **Interaction with the pi alt integral.** A faster surplus correction means less integral wind-up and less of the
   ~2 s integral overshoot (the expected benefit). But `alt_err` includes the integral, so a T bank that reads both
   `acc_z_o` and `alt_err` can double-correct (P from acc_z, I from alt_err) on heavy units. Watch for vertical limit
   cycles at hold (hold_trace).
4. **Acceleration feedback in a lagged loop.** `acc_z` lags pwm by the 50 ms motor lag plus the 10 ms mocap delay; IMU
   noise is 0.126 m/s² per sample. The twin's first cut sits 1.37 m/s² above g on the climb side (about 11 σ) and
   0.41 m/s² below g on the sink side (about 3 σ), so it does not flicker in hover. A high-gain learned response could still ring; the
   teacher labels set the gain.
5. **ABI 87 collision** with wnn11 (§2). **MAX_TWINS** is 10 of 12 after (a); any further twin groups need the Metal
   array length raised.

## 5. Questions for Luiz

1. Should (c)'s a_cmd reuse `tilt_ref_track`'s full horizontal command (ar + ω²e + 2ζω·ev, the Amendment-2 precedent)?
   The alternative is ar only, a pure feed-forward with no feedback gains in the row. The default here is the full
   command, for consistency with the roll/pitch rows.
2. Fly A and B together, after C142Q, about 6 runs at ~2.5 h each? Or A first, with B, which needs the ABI 87 Rust
   work, built while A flies? If wnn11 merges first, B becomes ABI 88.
