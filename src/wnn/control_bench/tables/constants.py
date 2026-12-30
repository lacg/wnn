"""The controller tables' fixed vocabulary: experiments, arm lists, column sets, captions (moved verbatim from
scripts/ctrl_seed_table.py, CTRL-124). Paths come from BenchPaths; nothing here is mutable state."""
import re

UNITS_EPS = 3500
END_RE = re.compile(r"END (\S+) rc=0 .*?stable=[\d.]+±.*?err=([\d.]+).*?steady=([\d.]+).*? pos=([\d.]+).*stable_fail=(\d+)")
# CTRL-121: a headline re-picked from a flown run's checkpoints (phased_ga --recalc-headline --save-winner) ends with
# 'RECALC-END <tag> rc=0: [recalc] PICK ... report(35 units): stable=..% err=..°  steady=..° ... pos=..m ... fails=N/3500'
# instead of a queue END line; it is the run's finished TEST read, so the tables count it as an END.
RECALC_END_RE = re.compile(r"RECALC-END (\S+) rc=0: .*?report\(\d+ units\): stable=[\d.]+%.*?err=([\d.]+).*?steady=([\d.]+)"
	r".*? pos=([\d.]+).*?fails=(\d+)/")
START_RE = re.compile(r"START (\S+) ")
TS_RE = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) ")
METRICS = ("stable", "err", "steady", "pos", "fails")
TIEBREAK = ("cells", "min")
COLUMNS = METRICS + TIEBREAK
UNIT = {"stable": "%", "err": "°", "steady": "°", "pos": "m", "fails": f"/{UNITS_EPS}", "cells": "M (tb)", "min": "(tb)"}
# Experiment tables (Luiz 29/11): pos both ways — over ALL episodes and over the NON-FAILED ones (failed episodes
# drift metres away and inflate the all-episodes mean).
# CTRL-114: OURS (att-fail .. fails) then LITERATURE (track-fail, pos succ, tilt succ); pos_ok (29/11, conditioned on the
# 5° rule) is retired from the printed tables (still in the caches).
EXP_COLUMNS = ("att_fail", "err", "steady", "pos", "fails", "track_fail", "pos_succ", "tilt") + TIEBREAK
EXP_HEAD = {"att_fail": "OURS att-fail %", "pos": "pos m (all eps)", "track_fail": "LIT track-fail %",
	"pos_succ": "LIT pos m (succ)", "tilt": "LIT tilt ° (succ)"}
ENDURANCE_H = 50.0  # all-in at 50 s (RAPTOR 2025): the endurance check, FINAL WINNERS ONLY, never a normal arm
# Human-facing experiment names (Luiz 28/11): the internal cell id stays `all` (cells.py, the flying driver uses it);
# every label says "all-in", a variant "all-in + <what differs>". The default horizon is the experiment's own: 10 s
# (Luiz 28/11 ~22:00 EST; Molchanov 2019 10 s hover). 50 s = the endurance check (RAPTOR 2025), final winners only.
EXPERIMENTS = {"all-in": dict(cell="all", horizon=10.0, units=35, eps=100,
	desc="every perturbation drawn per episode: loss-only wear U(0.64,1.00) · mass ±38% · lag U(0.16,0.24) s · "
	"noise ×1.2 · inertia ±20% · latency 8–12 ms · T/W ≥ 1.44 (resampled)"),
	# CTRL-101 Phase A: the figure-8 TRACKING read (wnn.control_bench.scoring.track), one table per period T.
	"track": dict(cell="all", horizon=None, units=35, eps=100,
	desc="figure-8 2 m × 1 m, TEST reference (phase 0, +1, no rotation, 1 s ramp + 4 laps), per T; window (t_r, t_r + 4T]")}
TRACK_RIVALS = (("mpcofA", "row A: MPCOF est-fed"), ("pid", "PID (derived-outer DIAGNOSTIC; firmware position PID = Phase B)"),
	("lqi", "LQI est-fed"))
# CTRL-140 (Luiz 08/12): no tilt° on the track read (the literature tracking metrics are succ % / RMSExy / MEDxy; the
# all-in read keeps tilt, the attitude comparison across rivals); OURS err° / steady° carry attitude on the figure-8.
# CTRL-192 (Luiz 27/12/2026): tilt vs path ° and heading ° REPLACE trk-stbl %, err ° and steady ° on the figure-8. Those three compared
# the drone with the tilt a classical law asks for 0.15 s ahead (a drone exactly on the path read 0.25 / 3.63 / 12.14°), so they did not
# rank controllers. The new two read 0 on a perfect flight (scoring/path_attitude.py); '?' = that read has not been flown yet.
# Luiz 12/12/2026 (ABI 94): + MEDxyz m (mean 3-D distance, success-conditioned like MEDxy) BESIDE MEDxy; '?' = a cache
# scored before the sink carried Σe3 (never back-filled from other floats).
TRACK_COLS = ("succ %", "RMSE3 m", "RMSExy m", "MEDxy m", "MEDxyz m", "max m", "tilt vs path °", "heading °", "fails", "track-fail %")
TRACK_FAILS_I = TRACK_COLS.index("fails")
# CTRL-110 (experiment-design ruling 04/12/2026, docs/ctrl110_ppo_selection_ruling.md §3.4): ONE extra column for EVERY
# row (WNN, MLP, PPO, rivals): track-fail % = episodes that lost the track (> 1 m from the reference / hold setpoint at
# any step, the D7 rule) or whose sim diverged (controller/track_fail.rs). It sits beside stable / fails, which stay the
# house criterion (teacher-referenced attitude). "?" = a cache scored before the column existed.
TRACK_FAIL_NOTE = ("track-fail % = lost track (> 1 m from the reference, D7) or sim diverged — the same verdict for every "
	"row; pos keeps charging those episodes for EVERY arm, which is stricter than SimpleFlight's success-only error "
	"(crashed trials dropped); stable / fails = the house criterion (attitude vs the teacher's reference, heading incl.)")
# CTRL-114 (Luiz 04/12/2026, docs/ctrl114_failure_definitions_vs_literature.md §3.1, "two column blocks side by side for
# every row"): OURS (strict, house) | LITERATURE (SimpleFlight / Eschmann conventions). One caption line per block.
OURS_NOTE = ("OURS (strict): att-fail % = sim diverged OR mean attitude err > 5° vs the teacher-law reference (heading 0°) "
	"[= the old stable / fails]; err° / steady° = geodesic incl. heading (whole episode / hold window); pos m = EVERY "
	"episode, drifted ones fully charged. No paper we compare with is this strict.")
LEVEL_NOTE = ("ATTITUDE after arrival: measured from level flight with heading 0 over the last 2 s of the 10 s hold; a perfect hover scores 0, lower = "
	"better. err ° = the whole angle; tilt ° = its roll/pitch part; heading ° = its heading part. stable % = did not diverge and err ≤ 5°; att-fail % "
	"= the rest. pos m = every episode, whole flight, drifted ones fully charged. ? = not flown yet (scoring/level_attitude.py)")
LIT_COMPACT_NOTE = ("LITERATURE (SimpleFlight / Eschmann 2024 conventions): track-fail % = lost the setpoint by > 1 m at any step or sim diverged "
	"(SimpleFlight's 1.0 m reset; no ground plane, so a crash trips the same rule); succ % = the rest; pos m over the episodes that did NOT track-fail")
LIT_NOTE = ("LITERATURE (SimpleFlight / Eschmann 2024 conventions): track-fail % = lost the setpoint by > 1 m at any step "
	"or sim diverged (SimpleFlight's 1.0 m reset; no ground plane, so a crash trips the same rule); pos m and tilt° over "
	"the episodes that did NOT track-fail; tilt° = roll/pitch only (thrust-axis angle, heading ignored). Same rule for "
	"every row; '?' = a cache scored before the column (CTRL-114 re-score).")
# The CTRL-114 re-score writes the literature columns to a SEPARATE cache dir (allin.py ALLIN_DATA) and never touches the
# standard caches; load_experiment overlays them only where every existing column matches exactly.
LIT_FIELDS = ("track_fail", "n_succ", "tilt", "tilt_succ", "pos_succ", "err_roll", "err_pitch")
CORE_FIELDS = ("stable", "err", "steady", "pos", "fails", "episodes")
# Context only, unpaired (real flight, different hardware / sensing — never a comparison): T = 15 / 5.5 / 3.5.
TRACK_LITERATURE = (
	("Eschmann Table III RMSE e (m): RL", "0.08 / 0.17 / 0.24"),
	("Eschmann Table III RMSE e (m): PID", "0.23 / 0.72 / 0.88"),
	("Eschmann Table III RMSE e (m): geometric", "0.06 / 0.16 / 0.36"),
	("SimpleFlight MED (m, 100 Hz)", "0.016 / 0.028 / 0.051"),
	("RAPTOR RMSE (m)", "0.12 @ T=10, 0.19 @ T=5.5"))
# l2bnmi / l2bnmr: s1-s2 (i) / s1 (r) flown on ABI 70, the rest re-flown on ABI 73 (CTRL-94; v73 is flag-off
# identical), so both tag patterns pair as one arm.
# Order (Luiz 30/11, after CTRL-99 n=10): l2bnmp = THE BASE (l2bnm + privileged allocation teacher) first, then the
# previous base l2bnmi (29/11-30/11), l2bnmpi, the base before that l2bnm, and the not-adopted l2bnmr / l2bnmri.
DEFAULT_ARMS = (("l2bnmp (base)", r"_a7[34]_.*_gt_l2bnmp_full_s{s}$"), ("l2bnmi", r"_a7[034]_.*_gt_l2bnmi_full_s{s}$"),
	("l2bnmpi", r"_a73_.*_gt_l2bnmpi_full_s{s}$"), ("l2bnm", r"_a66_.*_gt_l2bnm_full_s{s}$"),
	("l2bnmr", r"_a7[03]_.*_gt_l2bnmr_full_s{s}$"), ("l2bnmri", r"_a73_.*_gt_l2bnmri_full_s{s}$"),
	("l2bnmiz (DR)", r"_a7[34]_.*_gt_l2bnmiz_full_s{s}$"), ("l2bnmpiz (DR+priv)", r"_a73_.*_gt_l2bnmpiz_full_s{s}$"))
# CTRL-100 (docs/ctrl100_mocap_retrain_prereg.md): the MOCAP read (--pos-sensor mocap). Each candidate twice, paired by
# seed: retrained AND scored under the lab-mocap sensor (cache <k>__all+pos-mocap-<hash>__<H>s.yaml), then the same
# arm's perfect-sensing run from the standard all-in cache (<k>__all__<H>s.yaml). Rivals / row B: the mocap cache only.
POS_ARMS = (("l2bnmp mocap", r"_a75_.*_gt_l2bnmp_mocap_full_s{s}$"), ("l2bnmp perfect", r"_a7[34]_.*_gt_l2bnmp_full_s{s}$"),
	("l2bnmiz mocap", r"_a75_.*_gt_l2bnmiz_mocap_full_s{s}$"), ("l2bnmiz perfect", r"_a7[34]_.*_gt_l2bnmiz_full_s{s}$"),
	# CTRL-116 / CTRL-121: the tracking base TRPL2H5 (ABI 84) and its T=3.5-aware re-pick TRPL2H5V (ABI 85, RECALC-END),
	# both trained and scored under mocap (no perfect-sensing twin).
	("TRPL2H5 mocap", r"_a8[0-9]_.*_gt_l2bnmp_mocap_trpl2h5_full_s{s}$"),
	("TRPL2H5V mocap", r"_a8[0-9]_.*_gt_l2bnmp_mocap_trpl2h5v_full_s{s}$"))
LEGACY_ARM = ("l2b (legacy)", r"_a63_.*_L1_yld_gt_l2b_full_s{s}$")
REF_ROW = ("mpcofB", "MPCOF eq-info (ref)")
# CTRL-88 (Luiz 01/12, D1 = yes): the TUNED MPCOF row B is THE comparator wherever it was scored (all-in 10 s mocap,
# cache mpcofBt__...); the untuned row stays as a history row. Perfect-sensing tables keep the untuned row (no tuned score).
TUNED_REF_ROW = ("mpcofBt", "MPCOF eq-info TUNED (ref)")
UNTUNED_HISTORY = "MPCOF untuned (history)"
# CTRL-148 (Luiz 12/12): the classical rows re-flown with the L3 altitude integrator (pi = the law the TWTM teacher
# flies, altitude_integrator.rs; nothing tuned): caches <k>+ai-pi__... (allin.py --alt-integral pi).
# Luiz 13/12 07:00 EST: "we just need one, the new one" — wherever the pi score exists it is THE row, under the plain
# label (no '(ref)' / '+ alt-I'); the no-integral rows (TUNED, untuned history) leave the table. A read with no pi score
# yet keeps the no-integral cache under the SAME label + NO_ALTI, never silently.
ALTI = "+ai-pi"
NO_ALTI = " (no alt-I)"
TUNED_LABEL = "MPCOF eq-info TUNED"
ALTI_LEGEND = ("MPCOF / est-fed / PID / LQI rows fly the L3 altitude integral (pi: k_i = ω³/4 over the unchanged altitude PD, "
	"the TWTM teacher's --alt-integral pi law; CTRL-148, Luiz 13/12); '(no alt-I)' = a read not yet re-scored with it")
RIVAL_ROWS = (("mpcofA", "est-fed"), ("pid", "PID"), ("lqi", "LQI"))
# CTRL-84 MLP baseline (wnn.control_bench.registry.mlp_ids ARMS): controller ids mlp<arm>_s<N>, seed N paired with
# l2bnm sN; scored on all-in by scoring/allin.py score mlp<arm>_sN (summary tag None, so it never shadows a WNN row).
MLP_ARMS = (("a", "MLP (a) 2×64"), ("b", "MLP (b) 2×574 (= WNN 4 B/key size)"),
	("c", "MLP (c) 2×366 (= WNN compact size)"),
	# CTRL-97 (docs/ctrl97_mlp_fairness_prereg.md): the same heads with hidden activations capped at their in-range
	# p99.5 (TRAIN features; same weights, exact doubled net), and retrained with domain randomisation over the
	# all-in ranges (HP grid selected on VAL). Ids mlp<arm>cap_sN / mlp<arm>dr_sN (registry/mlp_ids.py).
	("acap", "MLP (a) capped"), ("bcap", "MLP (b) capped"), ("ccap", "MLP (c) capped"),
	("adr", "MLP (a) DR"), ("bdr", "MLP (b) DR"), ("cdr", "MLP (c) DR"))
# CTRL-108 (Luiz 03/12: the MLP is a classical rival in the current tables, not "later"): the MLP baseline PAIRED with a
# sensor-trained base (registry/mlp_ids.py PAIRS), DAgger-trained under that run's own argv (sensor, tracking reference +
# rows, training conditions verbatim). Ids mlp<pair><arm>_s<N>. Shown in the --pos-sensor all-in read (rivals block) and
# in the track read (replacing the 'MLP (later)' slot). (c) = equal memory to the paired TR winners' compact pef64 size.
POS_MLP_ARMS = (("trc5", "MLP (c) 2×555 (= TR compact size)"),  # CTRL-108 c5 supersedes c (2×526, s1 only) — Luiz 03/12
	# CTRL-110: the SimpleFlight rival (3×256 ELU+LN, 0.5 s preview, DAgger), same pairing — CPU-scored
	("trsfa", "SF-MLP 3×256 (preview, DAgger)"), ("trsff28", "SF-MLP 3×256 (28 feat + preview)"),
	("trsfr", "SF-PPO 3×256 (SimpleFlight reward, final ckpt)"),
	# CTRL-168: the DWC rival (Kresse & Lampert ICML 2026), paired with the paper set (registry/mlp_ids.py PAIRS['dwc'])
	("dwcpb1", "DWC 2×1024 LUT-6 (DAgger, pilot)"), ("dwcpb2", "DWC 2×1024 LUT-6 (SAC, pilot)"),
	("dwcb1", "DWC 2×1024 LUT-6 (DAgger)"), ("dwcb1x", "DWC 2×16384 LUT-6 + robust scaling (DAgger)"),
	("dwcb2", "DWC 2×1024 LUT-6 (SAC, paper)"),
	# CTRL-167: the MLP (c) and SF-PPO recipes RETRAINED on the paper set's fresh seeds (paired with ps167_twtmmg_bin sN)
	("psc5", "MLP (c) 2×555 (paper set)"), ("pssfr", "SF-PPO 3×256 (paper set)"))
# CTRL-170 (Luiz 25/12): the teacher-free reward arms. All-in rows: tables/teacher_free_rows.py; figure-8 rows
# (the baseline read, prereg section 20): tables/track_read.py.
# Luiz 26/12: the hold-only 5 000 it arms (ctrl170r3qw / ctrl170r3bc, 0 % on the 5.5 and 3.5 s figure-8) left the tables; the 15 000 it
# runs trained on holds AND figure-8s are the teacher-free baselines (prereg 19, TEST read 21.1).
TEACHER_FREE_ARMS = (("ctrl170r3ql", "R3-Q 15k (CTRL-170; teacher-free, hold+fig-8)"),
	("ctrl170r3bl", "R3-B 15k (CTRL-170; teacher-free, hold+fig-8)"))
TEACHER_FREE_SENSOR, TEACHER_FREE_HORIZON = "mocap", 10.0
# --split val (Luiz 26/12): the reads on R3's VAL units while its gap to MPCOF is closed (file stem with the seed, label)
TEACHER_FREE_VAL_SEEDS, TEACHER_FREE_VAL_EPISODES = (1, 2, 3), 2000   # episodes = 20 VAL units × 100, per seed
# Seeds s4 to s9 (CTRL-187, CTRL-190) have no paired run in the other arms: they enter only the rows that say so (label -> seeds);
# every other row stays on s1 to s3, so any two arms compare on the same seeds in both tables.
TEACHER_FREE_VAL_ROW_SEEDS = {"R3-Q 15k + path calm, s1-s9 (CTRL-187)": tuple(range(1, 10)),
	"R3-B 15k + mass + calm, s1-s9 (CTRL-187)": tuple(range(1, 10)),
	"R3-Q 15k + path calm, 10 s, s1-s9 (CTRL-190)": tuple(range(1, 10)),
	"R3-B 15k + mass + calm, 10 s, s1-s9 (CTRL-190)": tuple(range(1, 10))}
TEACHER_FREE_VAL_ARMS = (("ctrl170r3ql_s{s}", "R3-Q 15k (reference)"), ("ctrl170r3bl_s{s}", "R3-B 15k (reference)"),
	("ctrl186r3qp_s{s}_final", "R3-Q patience (CTRL-186)"),
	("ctrl184r3qm_s{s}_15k", "R3-Q 15k + mass ±38 % (CTRL-184)"), ("ctrl184r3bm_s{s}_15k", "R3-B 15k + mass ±38 % (CTRL-184)"),
	("ctrl184r3qm_s{s}_final", "R3-Q patience + mass ±38 % (CTRL-184)"), ("ctrl184r3bm_s{s}_final", "R3-B patience + mass ±38 % (CTRL-184)"),
	("ctrl185r3qs_s{s}_15k", "R3-Q 15k + calm (CTRL-185)"), ("ctrl185r3bs_s{s}_15k", "R3-B 15k + mass ±38 % + calm (CTRL-185)"),
	("ctrl185r3qs_s{s}_final", "R3-Q patience + calm (CTRL-185)"), ("ctrl185r3bs_s{s}_final", "R3-B patience + mass ±38 % + calm (CTRL-185)"),
	("ctrl187r3qp_s{s}_15k", "R3-Q 15k + path calm (CTRL-187)"), ("ctrl187r3bp_s{s}_15k", "R3-B 15k + mass ±38 % + path calm (CTRL-187)"),
	("ctrl187r3qp_s{s}_final", "R3-Q patience + path calm (CTRL-187)"), ("ctrl187r3bp_s{s}_final", "R3-B pat. + mass ±38 % + path calm (CTRL-187)"),
	("ctrl187r3qp_s{s}_15k", "R3-Q 15k + path calm, s1-s9 (CTRL-187)"), ("ctrl187r3bp_s{s}_15k", "R3-B 15k + mass + calm, s1-s9 (CTRL-187)"),
	("ctrl189r3qb_s{s}_15k", "R3-Q 15k + mass ±38 % + path calm (CTRL-189)"), ("ctrl189r3qb_s{s}_final", "R3-Q pat. + mass ±38 % + path calm (CTRL-189)"),
	("ctrl188r3ql_s{s}_15k", "R3-Q 15k + path calm, level (CTRL-188)"), ("ctrl188r3bl_s{s}_15k", "R3-B 15k + mass + calm, level (CTRL-188)"),
	("ctrl188r3ql_s{s}_final", "R3-Q patience + path calm, level (CTRL-188)"), ("ctrl188r3bl_s{s}_final", "R3-B pat. + mass + calm, level (CTRL-188)"),
	("ctrl190r3qt_s{s}_15k", "R3-Q 15k + path calm, 10 s (CTRL-190)"), ("ctrl190r3bt_s{s}_15k", "R3-B 15k + mass + calm, 10 s (CTRL-190)"),
	("ctrl190r3qt_s{s}_15k", "R3-Q 15k + path calm, 10 s, s1-s9 (CTRL-190)"), ("ctrl190r3bt_s{s}_15k", "R3-B 15k + mass + calm, 10 s, s1-s9 (CTRL-190)"),
	("ctrl190r3qt_s{s}_final", "R3-Q patience + path calm, 10 s (CTRL-190)"), ("ctrl190r3bt_s{s}_final", "R3-B pat. + mass + calm, 10 s (CTRL-190)"),
	("ctrl191r3qa_s{s}_15k", "R3-Q 15k + path calm, plain alt (CTRL-191)"), ("ctrl191r3ba_s{s}_15k", "R3-B 15k + mass + calm, plain alt (CTRL-191)"),
	("ctrl191r3qa_s{s}_final", "R3-Q pat. + path calm, plain alt (CTRL-191)"), ("ctrl191r3ba_s{s}_final", "R3-B pat. + mass + calm, plain alt (CTRL-191)"),
	("ctrl194r3qh_s{s}_15k", "R3-Q 15k + path calm, head 10° (CTRL-194)"), ("ctrl194r3bh_s{s}_15k", "R3-B 15k + mass + calm, head 10° (CTRL-194)"),
	("ctrl194r3qh_s{s}_final", "R3-Q pat. + path calm, head 10° (CTRL-194)"), ("ctrl194r3bh_s{s}_final", "R3-B pat. + mass + calm, head 10° (CTRL-194)"))
# --split r3-test (Luiz 28/12: only TEST numbers are shown): one row per arm over ALL its seeds read (docs/ctrl170_prereg.md section 38). Stem
# _15k = the 15 000 it memory, _final = the one patience stopped. "height hint" = the altitude input with the classical law's integral.
R3_TEST_SEEDS, R3_TEST_PERIODS = tuple(range(1, 31)), (15.0, 5.5, 3.5)
R3_TEST_RUNS = (("ctrl187r3bp", "R3-B", "(CTRL-187)"), ("ctrl187r3qp", "R3-Q", "(CTRL-187)"),
	("ctrl190r3bt", "R3-B 10 s flights", "(CTRL-190)"), ("ctrl190r3qt", "R3-Q 10 s flights", "(CTRL-190)"),
	("ctrl191r3ba", "R3-B no height hint", "(CTRL-191)"), ("ctrl191r3qa", "R3-Q no height hint", "(CTRL-191)"),
	("ctrl194r3bh", "R3-B sharper heading", "(CTRL-194)"), ("ctrl194r3qh", "R3-Q sharper heading", "(CTRL-194)"),
	("ctrl196r3bn", "R3-B 128 starts", "(CTRL-196)"), ("ctrl196r3bnh", "R3-B 128 starts, no hints", "(CTRL-196)"),
	("ctrl198r3bf", "R3-B finer cuts", "(CTRL-198)"), ("ctrl200r3bfn", "R3-B finer cuts, 128 starts", "(CTRL-200)"),
	("ctrl207r3bv", "R3-B 128 starts, varied drones", "(CTRL-207)"), ("ctrl208r3bq", "R3-B position cuts, 128 starts", "(CTRL-208)"),
	("ctrl209r3bc", "R3-B 128 starts, near reward", "(CTRL-209)"), ("ctrl216r3bf", "R3-B 128 starts, tilt cuts", "(CTRL-216)"),
	("ctrl211r3bu", "R3-B 128 starts, tilted starts", "(CTRL-211)"),
	("ctrl212r3bz", "R3-B height cuts, 128 starts", "(CTRL-212)"), ("ctrl212r3bqz", "R3-B height+position cuts", "(CTRL-212)"),
	("ctrl218r3bo", "R3-B 128 starts, nominal hover", "(CTRL-218)"))   # its reads carry no hover thrust error (…__noerr…)
R3_TEST_ARMS = tuple((f"{run}_s{{s}}_{end}", f"{name}{more} {story}") for run, name, story in R3_TEST_RUNS for end, more in (("15k", ""), ("final", ", patience"))
	if end == "15k" or story not in ("(CTRL-196)", "(CTRL-198)", "(CTRL-200)", "(CTRL-207)", "(CTRL-208)", "(CTRL-209)", "(CTRL-211)", "(CTRL-212)", "(CTRL-216)", "(CTRL-218)"))   # these read their 15 000 it memories only (sections 37.1, 39, 40, 42 to 48)
R3_TEST_NOTE = "R3 rows: trained from the reward alone, no teacher; one TEST read per seed (docs/ctrl170_prereg.md section 38)"
R3_NO_ERROR_NOTE = R3_TEST_NOTE + "; read without the random hover thrust error (CTRL-217)"
TEACHER_FREE_VAL_NOTE = ("split VAL: tuning numbers, never reported and never beside a TEST row. 20 VAL units × 100 episodes per R3 seed; the "
	"classical rows fly the VAL units of all three seeds (60 units, 6 000 episodes; scoring/val_reference.py)")
TEACHER_FREE_NOTE = ("R3-Q / R3-B 15k (CTRL-170): trained from the reward alone, no teacher, at heading weight 3, 15 000 it on holds and "
	"figure-8s, as the arms above; R3-B credits every cell of a bank; one TEST read each (docs/ctrl170_prereg.md 21.1)")
TEACHER_FREE_TRACK_NOTE = ("R3-Q / R3-B 15k (CTRL-170): trained from the reward alone, no teacher, 15 000 it on holds and figure-8s, as the "
	"arms above; one TEST read each (docs/ctrl170_prereg.md 21.1)")
TRACK_MLP_ARMS = (("mlptrc5", "MLP (c) 2×555 (paired TR)"),
	("mlptrsfa", "SF-MLP 3×256 (preview, DAgger)"), ("mlptrsff28", "SF-MLP 3×256 (28 feat + preview)"),
	("mlptrsfr", "SF-PPO 3×256 (SimpleFlight reward, final ckpt)"),
	("mlpdwcpb1", "DWC 2×1024 LUT-6 (DAgger, pilot)"), ("mlpdwcpb2", "DWC 2×1024 LUT-6 (SAC, pilot)"),
	("mlpdwcb1", "DWC 2×1024 LUT-6 (DAgger)"), ("mlpdwcb1x", "DWC 2×16384 LUT-6 + robust scaling (DAgger)"),
	("mlpdwcb2", "DWC 2×1024 LUT-6 (SAC, paper)"),
	("mlppsc5", "MLP (c) 2×555 (paper set)"), ("mlppssfr", "SF-PPO 3×256 (paper set)"))

# COMPACT experiment view (Luiz 30/11: the 10-seed arms table wrapped and was unreadable). Two narrow tables:
#   1. SUMMARY  — one row per arm, each cell = the arm's mean over its finished seeds (fails = total / denominator);
#   2. PER SEED — only for the arms in the current read (--focus, default: the arms flying or with the most seeds),
#      one row per arm x metric (err, steady, pos, fails), columns = seeds. The wide table stays under --wide.
# CTRL-114: two blocks side by side (OURS | LITERATURE), then the tie-breakers; "│" columns separate the blocks.
# Luiz 11/12: stable % back in the OURS block, beside att-fail %. Luiz 21/12: succ % in the LITERATURE block, beside track-fail %.
# CTRL-193 (Luiz 27/12/2026): stable %, err, tilt and heading are read against level flight in the hold window (scoring/level_attitude.py, perfect = 0);
# the old err / steady / tilt against the classical position law left the compact tables (--wide, the history view, keeps them).
SUMMARY_KEYS = ("stable", "att_fail", "err", "tilt", "heading", "pos", "fails", "succ", "track_fail", "pos_succ", "cells", "kb", "params", "min")
SUMMARY_HEAD = {"stable": "stable %", "att_fail": "att-fail %", "err": "err °", "heading": "heading °", "pos": "pos m", "fails": "fails",
	"succ": "succ %", "track_fail": "track-fail %", "pos_succ": "pos m", "tilt": "tilt °", "cells": "cells M", "kb": "KB", "params": "params",
	"min": "min"}
SUMMARY_BLOCKS = (("ATTITUDE after arrival (perfect = 0) — every episode", "stable", "fails"), ("LITERATURE — succ eps", "succ", "pos_succ"),
	("size / cost (tie-break)", "cells", "min"))
SIZE_COLS = 4   # the size / cost block's columns at the end of a summary row (cells M, KB, params, min)
# 12/12 (CTRL-145 ruling, Luiz): sizes side by side. WNN KB = stored cells x 2 bits (the QUAD cell) / 8 / 1024; MLP KB =
# params x 4 B (fp32) / 1024, params = the payload's parameter count; min = wall training minutes (WNN: runs.log
# START..END; MLP: the trainer's 'TRAIN done (N min)' / 'train <id> END rc=0 (N min)' line) — '–' where unknown.
CELL_BITS = 2
MLP_MIN_RE = re.compile(r"(?:MLP (mlp\S+) TRAIN done|train (mlp\S+) END rc=0) \((\d+) min\)")
# CTRL-152 F-check (13/12): '+ref-<mode>' = a rival flown on ANOTHER reference (e.g. its own omega-2 position loop, or
# the row's own teacher law '+ref-own'), a different experiment from the standard read: never mixed in, and not a second
# sensor hash (stress_cells.err_ref_tag).
REF_TAG = "+ref-"
SEED_KEYS = (("fails", "att-fails", "%d"), ("err", "err °", "%.2f"), ("tilt", "tilt °", "%.2f"), ("heading", "heading °", "%.2f"),
	("pos", "pos m (all)", "%.3f"), ("track_fail", "LIT track-fails", "%d"), ("pos_succ", "LIT pos m (succ)", "%.3f"))
RAW_I = {"pos": 2, "track_fail": 5, "pos_succ": 8, "fails": 9, "err": 10, "tilt": 11, "heading": 12}   # raw_of's tuple

# Luiz 03/12: compact tracking table — one row per controller, seeds inline ("s1 | s2 | s3"), short labels.
TRACK_ARM_LABEL = (("l2bnmp_mocap_tri", "TRI (TR+pole3)"), ("l2bnmp_mocap_trp", "TRP (TR+pi)"), ("l2bnmp_mocap_trna", "TR-a (no ff)"),
	("l2bnmp_mocap_tr", "TR (tracking)"), ("l2bnmp_mocap", "T0 hold (clamp 40°)"),
	# CTRL-107 lever 1 (--track-input-range): TRL = TR + the physical-range tracking ladder, TRPL = TRP + the same.
	("l2bnmp_mocap_trl", "TRL (TR+range)"), ("l2bnmp_mocap_trpl", "TRPL (TRP+range)"),
	# CTRL-107 TRL2 amendment: TRL + --track-T-dist fastmix:0.3:3.5:4.5 (lever 2, ABI 83).
	("l2bnmp_mocap_trl2", "TRL2 (TRL+Tdist)"),
	# CTRL-109 (docs/ctrl109_trl2_levers_prereg.md): TRL2R = TRL2 with --track-input-range ar=0.1:17,ev=0.01:2;
	# TRPL2 = TRL2 + --alt-integral pi. Both paired by seed with TRL2.
	("l2bnmp_mocap_trl2r", "TRL2R (TRL2+ar17)"), ("l2bnmp_mocap_trpl2", "TRPL2 (TRL2+pi)"),
	# CTRL-116 (docs/ctrl116_trpl2h5_prereg.md): TRPL2H5 = TRPL2 (the adopted base, Luiz 04/12) with --steps 5000.
	("l2bnmp_mocap_trpl2h5", "TRPL2H5 (TRPL2+5s)"),
	# CTRL-121 (docs/ctrl121_t35_select_prereg.md): TRPL2H5V = TRPL2H5 + --track-val-T 3.5,5.5 (T=3.5-aware stage-select).
	("l2bnmp_mocap_trpl2h5v", "TRPL2H5V (H5+T3.5 sel)"),
	# CTRL-127 (06/12): L1 = CTRL-128 TRPL2H5O = TRPL2H5 + --input-outer-range (ADOPTED as the tracking base, Luiz 06/12 n=3);
	# L2 = CTRL-129 TRPL2H5B10 = TRPL2H5 + --bits-per-feature 10.
	("l2bnmp_mocap_trpl2h5o", "TRPL2H5O (H5+outer)"), ("l2bnmp_mocap_trpl2h5b10", "TRPL2H5B10 (H5+b10)"),
	# CTRL-130 TRPL2H5OF = O + --track-T-dist fastmix; CTRL-131 OI = O + --obs-pos-err-xy-i; CTRL-132 OT = O + --obs-outer-twins.
	("l2bnmp_mocap_trpl2h5of", "TRPL2H5OF (O+fastmix)"), ("l2bnmp_mocap_trpl2h5oi", "TRPL2H5OI (O+xy-i)"),
	("l2bnmp_mocap_trpl2h5ot", "TRPL2H5OT (O+twins)"),
	# CTRL-135 OTB28 = OT + --grid-bits 28; CTRL-136 OTB10 = OT + --bits-per-feature 10 (Luiz 07/12 21:20).
	("l2bnmp_mocap_trpl2h5otb28", "TRPL2H5OTB28 (OT+gb28)"), ("l2bnmp_mocap_trpl2h5otb10", "TRPL2H5OTB10 (OT+b10)"),
	# 08/12 (Luiz): OTB10 ADOPTED (tracking base). CTRL-137 N384 = OTB10 + --grid-output-neurons 384; CTRL-138 B26 = OTB10 + --grid-bits 26.
	("l2bnmp_mocap_trpl2h5otb10n384", "OTB10N384 (b10+384n)"), ("l2bnmp_mocap_trpl2h5otb10b26", "OTB10B26 (b10+gb26)"),
	# 08/12 17:10 (Luiz): CTRL-142 N512 = OTB10 + 512 neurons; CTRL-143 N384B26 = OTB10 + 384 neurons + grid-bits 26 (C142Q).
	("l2bnmp_mocap_trpl2h5otb10n512", "OTB10N512 (b10+512n)"), ("l2bnmp_mocap_trpl2h5otb10n384b26", "OTB10N384B26 (384n+gb26)"),
	# 09/12 (Luiz): CTRL-144 arm A OTB10AZ = OTB10 + --obs-accz-twin 6.91:9.56:10.81:14.71 + vz twin reach 1.2 (C144Q).
	("l2bnmp_mocap_trpl2h5otb10az", "OTB10AZ (b10+accz twin)"),
	# 09/12 17:40 (Luiz): C144B arm B OTB10AZF = A + --obs-thrust-err; W11Q FSN arms (feature-specialised neurons, ABI 88).
	("l2bnmp_mocap_trpl2h5otb10azfc", "OTB10AZFC (B fixed cuts)"),
	("l2bnmp_mocap_trpl2h5otb10azf", "OTB10AZF (A+thrust err)"), ("l2bnmp_mocap_trpl2h5otb10fsm12", "OTB10FSM12 (FSN floor 12)"),
	("l2bnmp_mocap_trpl2h5otb10fsdf", "OTB10FSDF (FSN deepen)"), ("l2bnmp_mocap_trpl2h5otb10fs", "OTB10FS (FSN spill)"),
	# 11/12 (Luiz): CTRL-145 2a OTB10TWT = OTB10 + --train-tw-tail-mix 0:1.7:0.3:2.5; 2b OTB10TWTM = 2a + --train-mass-jitter 0.38.
	# 12/12 (CTRL-145 ruling): OTB10TWTM ADOPTED = THE base; TRPL2H5OTB10 = the previous base.
	("l2bnmp_mocap_trpl2h5otb10twtm", "OTB10TWTM (prev base)"), ("l2bnmp_mocap_trpl2h5otb10twt", "OTB10TWT (2a, T/W tail)"),
	# 13/12 (Luiz): CTRL-148 A1 / A2 (ABI 94) and CTRL-149 TWTMC in the standard tables.
	("l2bnmp_mocap_trpl2h5otb10twtmd", "TWTMD (CTRL-148 A1 deadband)"), ("l2bnmp_mocap_trpl2h5otb10twtmi", "TWTMI (CTRL-148 A2 xy-I)"),
	("l2bnmp_mocap_trpl2h5otb10twtmc", "TWTMC (CTRL-149 A1 inner cuts)"),
	# 13/12 (Luiz): CTRL-151 A3 TWTMH (hold wobble in stage-select, ABI 98) under its short name.
	("l2bnmp_mocap_trpl2h5otb10twtmh", "TWTMH (CTRL-151 A3 hold select)"),
	# 14/12 (Luiz): CTRL-152 TWTMW2 = TWTM + --teacher-pos-omega 2 --train-err-ref teacher (stiffer teacher, ABI 99).
	("l2bnmp_mocap_trpl2h5otb10twtmw2", "TWTMW2 (CTRL-152 stiff teacher; prev contender)"),
	# 14/12 (Luiz): CTRL-150 A2 TWTMS = TWTM + --rf-twin-share R=0.5,P=0.5 (twin share, ABI 99); 14/12 21:05 PROVISIONALLY ADOPTED, n=5 (C150X s4/s5).
	("l2bnmp_mocap_trpl2h5otb10twtms", "TWTMS (CTRL-150 A2 twin share; not adopted)"),
	# 14/12 (Luiz "let's try all of these"): CTRL-155..158 hold levers, ABI 101.
	("l2bnmp_mocap_trpl2h5otb10twtma", "TWTMA (CTRL-155 A1 abs T/p/q; not adopted)"),
	("l2bnmp_mocap_trpl2h5otb10twtmu", "TWTMU (CTRL-155 A3 unity gain; not adopted)"),
	("l2bnmp_mocap_trpl2h5otb10twtml", "TWTML (CTRL-155 A2 delta label + sp; not adopted)"),
	# 16/12 (Luiz, CTRL-157 n=5): TWTMM = TWTM + --obs-mid-twins ADOPTED = THE base; CTRL-156 / 158 / 159 fly on it.
	("l2bnmp_mocap_trpl2h5otb10twtmm", "TWTMM (prev base)"),
	("l2bnmp_mocap_trpl2h5otb10twtmmv", "TWTMMV (CTRL-156 majority)"),
	("l2bnmp_mocap_trpl2h5otb10twtmw2p", "W2P (CTRL-158 pos mid twins)"),
	("l2bnmp_mocap_trpl2h5otb10twtmmp", "TWTMMP (CTRL-158 pos mid twins)"),
	# 14/12 (Luiz): CTRL-159 A1 TWTMMG = TWTMM + --select-hold gate (hold veto in stage-select). 19/12 (Luiz, n=5): ADOPTED = THE base; TWTMM = prev base.
	("l2bnmp_mocap_trpl2h5otb10twtmmg", "TWTMMG (base)"),
	("l2bnmp_mocap_trpl2h5otb10twtmmf", "TWTMMF (CTRL-159 A2 gate full pop)"),
	# 17/12 (Luiz): CTRL-161 TWTMMW2 = TWTMM + --teacher-pos-omega 2 --train-err-ref teacher (stiff teacher on the mid twins).
	("l2bnmp_mocap_trpl2h5otb10twtmmw2", "TWTMMW2 (CTRL-161 W2 + mid twins; contender)"),
	# 19/12 (Luiz): CTRL-164 TWTMMGW2 = TWTMMG + --teacher-pos-omega 2 --train-err-ref teacher (the CTRL-161 delta on the base).
	("l2bnmp_mocap_trpl2h5otb10twtmmgw2", "TWTMMGW2 (CTRL-164 base + W2)"),
	# 19/12 (Luiz): CTRL-166 hold-precision levers on TWTMMG (C166Q after C164Q): A1 --track-hold-frac 0.5, A2 att mid twin
	# 0.0035:0.0262, A3 --delta-max-yaw 0.3.
	("l2bnmp_mocap_trpl2h5otb10twtmmgh", "TWTMMGH (CTRL-166 A1 hover)"),
	("l2bnmp_mocap_trpl2h5otb10twtmmga", "TWTMMGA (CTRL-166 A2 att twins)"),
	("l2bnmp_mocap_trpl2h5otb10twtmmgy", "TWTMMGY (CTRL-166 A3 yaw cap)"),
	# 23/12 (Luiz): CTRL-167 the paper set, the same labels as in the hold table (ctrl_tick_table.sh CURRENT_ARMS).
	("ps167_twtmmg_bin", "PAPER TWTMMG BINARY (CTRL-167)"), ("ps167_twtmmg_quad", "PAPER TWTMMG QUAD (CTRL-167)"),
	("ps167_twtmmw2_bin", "PAPER TWTMMW2 BINARY (CTRL-167)"), ("ps167_twtmmw2_quad", "PAPER TWTMMW2 QUAD (CTRL-167)"))
# CTRL-148 (Luiz 13/12 07:00): every classical track row is the pi re-score ('+ai-pi' cache) under its plain label;
# a read without one shows the no-integral cache + NO_ALTI (see classical).
TRACK_SHORT = {"mpcofB": "B88 MPCOF tuned", "mpcofA": "A MPCOF est-fed", "pid": "PID (diag)", "lqi": "LQI est-fed"}
TRACK_MEAN_KEYS = ("success_pct", "rmse3", "rmse_xy", "med_xy", "med3", "max3", "tilt_path", "heading", "fails", "track_fail_pct")
# Display order of the WNN arms; unknown arms sort last by name. 12/12: the base first, the previous
# base next, then the history (each lever after its parent).
TRACK_ARM_ORDER = ("TWTMMG (base)", "TWTMMW2 (CTRL-161 W2 + mid twins; contender)",
	"PAPER TWTMMG BINARY (CTRL-167)", "PAPER TWTMMG QUAD (CTRL-167)", "PAPER TWTMMW2 BINARY (CTRL-167)", "PAPER TWTMMW2 QUAD (CTRL-167)",
	"TWTMM (prev base)", "OTB10TWTM (prev base)", "TRPL2H5OTB10 (OT+b10)", "OTB10TWT (2a, T/W tail)",
	"TWTMD (CTRL-148 A1 deadband)", "TWTMI (CTRL-148 A2 xy-I)", "TWTMC (CTRL-149 A1 inner cuts)",
	"TWTMH (CTRL-151 A3 hold select)", "T0 hold (clamp 40°)", "TR (tracking)", "TR-a (no ff)", "TRP (TR+pi)", "TRI (TR+pole3)",
	"TRL (TR+range)", "TRPL (TRP+range)", "TRL2 (TRL+Tdist)", "TRL2R (TRL2+ar17)", "TRPL2 (TRL2+pi)", "TRPL2H5 (TRPL2+5s)",
	"TRPL2H5V (H5+T3.5 sel)", "TRPL2H5O (H5+outer)", "TRPL2H5B10 (H5+b10)", "TRPL2H5OF (O+fastmix)",
	"TRPL2H5OI (O+xy-i)", "TRPL2H5OT (O+twins)", "TRPL2H5OTB28 (OT+gb28)")
# Luiz 03/12: ONE tracking table; each metric is ONE column holding the periods in order ("99.9 | 99.8 | 99.3" for
# T = 15 | 5.5 | 3.5), the four metrics the reads use. --track-split prints the old one-table-per-T view with all eight
# columns (err/steady/RMSE3/max included).
# CTRL-114 (two blocks): LITERATURE = track-fail % (= 100 − succ %), RMSExy / MEDxy over the successful episodes, tilt °
# (succ); OURS = err° / steady° (geodesic incl. heading vs the teacher's tracking law, every episode). succ % and the fails
# count were the same number as track-fail % (§1d); --track-split keeps every column.
# Luiz 04/12: succ % (the original column, MPCOF ~100) is back, first; track-fail % = 100 - succ % sits beside it.
TRACK_MERGED_COLS = tuple((lab, TRACK_COLS.index(col)) for lab, col in (("LIT succ %", "succ %"),
	("LIT track-fail %", "track-fail %"), ("LIT RMSExyz m", "RMSE3 m"), ("LIT RMSExy m", "RMSExy m"),
	("LIT MEDxyz m", "MEDxyz m"), ("LIT MEDxy m", "MEDxy m"),   # xyz first, then xy (Luiz 30/12/2026)
	("OURS tilt vs path °", "tilt vs path °"), ("OURS heading °", "heading °")))
TRACK_SUCC_NOTE = ("succ % = the share of episodes that flew the whole figure-8 without ever drifting more than 1 m off the line "
	"(higher = better, MPCOF ~100). track-fail % = the rest, the episodes that did drift > 1 m or crashed "
	"(lower = better). They always add up to 100.")
TRACK_LIT_NOTE = ("LIT (SimpleFlight / Eschmann 2024 conventions): track-fail % = lost the track (> 1 m from the reference at any "
	"step, D7) or sim diverged — on this read it equals the old fails count (a pre-CTRL-110 cache shows fails); RMSExy / "
	"MEDxy / MEDxyz over the episodes that did NOT track-fail (– = no successful episode at that T, e.g. succ 0.0 %)")
TRACK_OURS_NOTE = ("ATTITUDE: a perfect flight scores 0 in both columns, lower = better. tilt vs path ° = mean angle between the drone's thrust axis and "
	"the one the path needs at that same moment (its acceleration + the drone's air drag; no controller's law in it); heading ° = mean "
	"heading error. Whole flight, EVERY episode, lost ones included; ? = not flown yet (scoring/path_attitude.py)")
# CTRL-146 (docs/ctrl146_path_tasks_prereg.md): the PATH-TASK block — an OPTIONAL block after the figure tables
# (--track-shapes), never a change to them. One table per shape read (track.py --shape caches, grouped by their own
# 'shape' key: no tag is re-derived here). Every column is a SUCCESS % (higher = better; Luiz 11/12/2026): succ % (no D7
# loss), succ @d = no D7 loss AND max 3-D error over the scored window <= d m; the waypoint mission adds mission succ @r
# (every waypoint settled within r for the dwell) and the mean time-to-settle at the primary radius.
SHAPE_THRESH = ("0.15", "0.3", "0.5", "1")
SHAPE_HEAD = ("PATH TASKS (CTRL-146, {sfx}) — every column a SUCCESS % (higher = better) except RMSExy / MEDxy / MEDxyz m "
	"(succ eps), err ° (every episode) and settle s; WNN rows = MEAN over the arm's scored seeds (μn=N)")
SHAPE_NOTE = ("succ % = no D7 loss (> 1 m off the reference) and no divergence; succ@d = succ AND the episode's max 3-D error over "
	"the scored window <= d (the per-episode max is in the cache: ep_max3). mission@r = no D7 loss AND every waypoint "
	"settled (within r m for the dwell, inside its slot); settle = mean time from the slot start (settled waypoints).")

# THE one table on the conditions before the ordinary day (tables/one_table.py; Luiz 28/12/2026); the ordinary day's rows are in day_constants.py. Columns by the names the two standard reads print them under.
ONE_HOLD_COLS = ("n", "succ %", "stable %", "err °", "tilt °", "heading °", "pos m", "fails", "KB", "min")
ONE_PRINTED = {"KB": "KB full", "min": "training"}   # CTRL-203: the one table reads --full-kb (tables/full_memory.py); the cell-only KB stays in the standard tables
ONE_FIG8_COLS = ("succ %", "RMSExyz m", "MEDxyz m", "RMSExy m", "tilt vs path °", "heading °")
ONE_TEST_ARMS = (("TWTMMG (base)", r"_a10[0-9]_.*_gt_l2bnmp_mocap_trpl2h5otb10twtmmg_full_s{s}$"),
	("TWTMMW2 (contender)", r"_a10[0-9]_.*_gt_l2bnmp_mocap_trpl2h5otb10twtmmw2_full_s{s}$"),
	("PAPER TWTMMG BINARY (CTRL-167)", r"_gt_ps167_twtmmg_bin_full_s{s}$"), ("PAPER TWTMMG QUAD (CTRL-167)", r"_gt_ps167_twtmmg_quad_full_s{s}$"),
	("PAPER TWTMMW2 BINARY (CTRL-167)", r"_gt_ps167_twtmmw2_bin_full_s{s}$"), ("PAPER TWTMMW2 QUAD (CTRL-167)", r"_gt_ps167_twtmmw2_quad_full_s{s}$"))
ONE_REFERENCE = "MPCOF tuned"
# Which rows show (Luiz 29/12/2026: "the new base and then the new contenders only"; of the classical ones "only the ones we want to leave"). Every other read stays stored
# and prints in the standard tables and on its flow page. A new arm: add its story to ONE_R3_CONTENDERS and to STORIES in scripts/ctrl217_no_thrust_error.sh, which reads it without the thrust error (else it gets no row); one that Luiz turned down: take it out.
ONE_R3_BASE = "R3-B 128 starts (CTRL-196)"
ONE_R3_CONTENDERS = ("(CTRL-208)", "(CTRL-209)", "(CTRL-212)", "(CTRL-216)")   # CTRL-211 and CTRL-218: dropped (Luiz, 29/12/2026)
ONE_NOT_SHOWN = ("MPCOF est-fed", "PID tuned", "PID stock firmware",   # shown: the paper's MPCOF tuned, Geometric tuned and PID + tilt correction, and LQI (Luiz)
	*(lab for lab, _ in ONE_TEST_ARMS),                                 # trained by a teacher: the paper is about R3
	"MLP (c) 2×555 (paired TR)", "SF-PPO 3×256 (final ckpt)", "DWC 2×1024 LUT-6 (DAgger, pilot)", "DWC 2×1024 LUT-6 (SAC, pilot)")   # pilots of the paper set's rows
ONE_LABELS = {TUNED_LABEL: ONE_REFERENCE, TRACK_SHORT["mpcofB"]: ONE_REFERENCE, TRACK_SHORT["mpcofA"]: "MPCOF est-fed", "est-fed": "MPCOF est-fed",
	TRACK_SHORT["pid"]: "PID", TRACK_SHORT["lqi"]: "LQI", "TWTMMW2 (CTRL-161 W2 + mid twins; contender)": "TWTMMW2 (contender)",
	"MLP (c) 2×555 (= TR compact size)": "MLP (c) 2×555 (paired TR)", "DWC 2×16384 LUT-6 + robust scaling (DAgger)": "DWC 2×16384 + robust (DAgger)",
	"SF-PPO 3×256 (SimpleFlight reward, final ckpt)": "SF-PPO 3×256 (final ckpt)"}
# CTRL-204: the one table's PID / geometric rows (fair_rows.py; docs/ctrl204_fair_pid_prereg.md); they stand where the old PID row was.
ONE_FAIR_ROWS = (("fpid", "PID tuned"), ("fgeo", "Geometric tuned"), ("pidabp", "PID + tilt correction"), ("fwpid", "PID stock firmware"))
# CTRL-217 (Luiz 29/12/2026: the random hover thrust error is 0 % for every row; docs/ctrl215_thrust_error_realism.md)
ONE_THRUST_NOTE = ("No row carries a random hover thrust error. The R3 rows were trained with one of up to 10 %, and with an input that tells them its size. "
	"An R3 row counts only the seeds read without the error.")
ONE_NOTES = ("THE controller table: one row per arm, hold and figure-8 together; every perturbation at once, mocap sensing; a cell is the mean over the arm's n seeds, "
	"35 drones x 100 flights per seed",
	"succ % = never more than 1 m off. stable % = ended the hold within 5° of level; fails = the flights that did not. err / tilt / heading: a perfect hover is 0. "
	"tilt vs path / heading on the figure-8: a perfect drone is 0. pos m = hold, every flight. RMSExyz = figure-8 distance from the path, flights that succeeded. "
	"? = not measured yet. KB full = the whole memory in flash: a WNN row's addresses, wiring and cuts in the plain layout, an MLP's parameters. R3-B also packs into "
	"about 50 KB with the same commands (docs/ctrl202_203_chip_cost.md); without addresses its cells alone are about 10 KB.",
	"RMSExy = the same distance seen from above, without the height error. Both are averaged the same way: one RMS per flight, then the mean over the flights that succeeded. "
	"MEDxyz = the plain mean distance from the path, height included, on the same flights: it counts large errors less than RMSE does. "
	"training = mean wall-clock time of one seed's training, with other jobs running beside it: a WNN or R3 run from its START to its END (an R3 run ends when patience stops it, on some seeds a "
	"little after the 15 000 it memory scored here), an MLP or DWC by its trainer's own clock, its search over settings included. – = not trained; ? = not known.",
	"R3 = learned from the reward alone, no teacher. CTRL-196 (128 start positions) is the base; the other R3 rows are the same recipe with one change each. A row appears once its first seed is scored on TEST.",
	ONE_THRUST_NOTE,
	"MPCOF and Geometric tuned: gains chosen on 20 other drones (160 settings each); PID + tilt correction: the old PID gains, untuned. These three get the path ahead and the tilt-sensor-error "
	"correction, as R3 does. They use the nominal mass, thrust and drag; R3 gets only the nominal hover thrust. LQI: untuned, without the correction.")
