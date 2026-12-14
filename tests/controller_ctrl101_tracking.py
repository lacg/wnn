"""CTRL-101 Phase A (controller ABI 78): figure-8 tracking, Python side
(docs/ctrl101_trajectory_tracking_design.md §8.1 / §8.2, Amendment 1).

  * CLI + refusals: --track needs --translation --obs-pos-err-xy --obs-vel-xy --xy-offset > 0;
    the tracking rows need --track; TT-1 (--track-teacher preview) is not built; D5 clamp;
  * TRAINING hosts: _train_asym_kwargs carries track (7 floats) + the D5 clamp, absent off;
    RewardGatedConfigPacked accepts it (the wheel's getter reads it back);
  * POOLS: a SEARCH pool flies a randomised per-episode fold, a REPORT pool one shared table
    (the eval figure, or zero = hold); a tracking-off pool's kwargs carry no track at all;
  * END TO END on the flown l2b-family recipe (shrunk): calibration flies the training mix,
    the ar rows are NOT dropped by --drop-constant-features, the grid trains and scores a
    genome with the rows; a hold-only mix is REFUSED at the calibration (§2.1 item 8);
  * the TEST read: track_reference_table + track_out on the CPU scorer, summarize_sink;
  * FLAG OFF (optional, CTRL101_BASE_PYTHONPATH = an ABI-76 site + src tree): the dump of
    names / thresholds / features / train digest / scorer rows equals the base tree's.

Run: PYTHONPATH=<abi78 site>:src python tests/controller_ctrl101_tracking.py
"""

from __future__ import annotations

import _dump_protocol as P  # noqa: E402  tests/: the child->parent dump line (WNN-12)
import os
import shlex
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import controller_ctrl86_flag_off as H  # noqa: E402  the flown l2b-family argv + its shrink

TRACK = ["--track", "fig8", "--obs-vel-err-xy", "--obs-acc-ref-xy"]
# The CLI keys CTRL-101 adds (wnn.control.tracking.add_track_args) — the ONLY args that may differ.
NEW_ARGS = {"track", "track_T_range", "track_hold_frac", "track_ramp_frac", "track_ramp_s", "track_rotate",
            "track_lead_s", "track_max_tilt_deg", "track_crash_m", "track_eval_T", "track_teacher",
            "obs_vel_err_xy", "obs_acc_ref_xy", "track_test", "track_laps"}


def _args(extra: list):
	from wnn.control import phased_ga as pg
	argv = shlex.split(H.GT_ARGV) + shlex.split(H.SHRINK) + extra
	args = pg.build_arg_parser().parse_args(argv)
	args.cli_argv = argv
	ec = pg.episode_config_from_args(args)
	args._conn_policy, args._conn_policy_min = "spread", 2
	pg._resolve_ctbr(args, ec)
	args._dhat_b = None
	return args, ec


def _raises(fn, exc, text: str, what: str):
	try:
		fn()
	except exc as e:
		assert text in str(e), f"{what}: wrong refusal: {e}"
		return
	raise AssertionError(f"{what}: not refused")


def test_cli_and_refusals():
	_, off = _args([])
	assert off.track is None and abs(off.pos_max_tilt_rad - 0.5236) < 1e-12
	_, on = _args(TRACK)
	assert on.track is not None and on.track.kwarg() == [3.5, 20.0, 0.25, 0.25, 1.0, 1.0, 0.15]
	assert abs(on.pos_max_tilt_rad - 0.6981317007977318) < 1e-12, "D5: the clamp moves to 40°"
	for extra, text in [(["--obs-vel-err-xy"], "need --track"),
	                    (TRACK + ["--xy-offset", "0"], "--xy-offset > 0"),
	                    (TRACK + ["--track-teacher", "preview"], "TT-1"),
	                    (TRACK + ["--track-hold-frac", "1.5"], "hold_frac"),
	                    (TRACK + ["--track-test", "fig8:"], "fig8:T1"),
	                    (["--track", "fig8", "--obs-acc-ref-xy"], "needs --obs-vel-err-xy")]:
		_raises(lambda: _args(extra), SystemExit, text, " ".join(extra))
	from wnn.control import phased_ga as pg
	off_args, _ = _args([])
	on_args, _ = _args(TRACK)
	assert pg.track_token(off_args, off) == "" and pg.track_token(on_args, on).endswith("+rows:ev+ar")
	print("✓ CLI: --track off by default; fig8 resolves the TRAIN spec + 40° clamp; refusals; provenance track= (absent off)")


def test_training_hosts():
	from wnn.control.evaluator import _train_asym_kwargs
	import wnn.control._accel as ra
	_, off = _args([])
	_, on = _args(TRACK)
	k_off, k_on = _train_asym_kwargs(off), _train_asym_kwargs(on)
	assert "track" not in k_off and "pos_max_tilt_rad" not in k_off, k_off
	assert k_on["track"] == on.track.kwarg() and k_on["pos_max_tilt_rad"] == on.pos_max_tilt_rad
	cfg = ra.RewardGatedConfigPacked(translation=True, xy_offset=0.5, af_mass=0.04, **{k: v for k, v in k_on.items() if k in ("track", "pos_max_tilt_rad")})
	assert [round(x, 6) for x in cfg.track] == [round(x, 6) for x in on.track.kwarg()] and abs(cfg.pos_max_tilt_rad - on.pos_max_tilt_rad) < 1e-6
	assert ra.RewardGatedConfigPacked().track is None
	_raises(lambda: ra.RewardGatedConfigPacked(track=on.track.kwarg()), ValueError, "horizontal", "track without translation")
	print("✓ training hosts: _train_asym_kwargs carries track + the D5 clamp (absent off); the wheel reads it back")


class _Capture:
	def __init__(self):
		self.calls = []

	def __call__(self, controllers, q0, omega0, n, steps, **kw):
		self.calls.append(dict(kw, _n=n, _steps=steps))
		return [[0.0] * 20 for _ in controllers]


def _pool_kwargs(ec, train_spread: bool) -> dict:
	from wnn.control.evaluator import ControllerEvaluator
	from wnn.control import phased_ga as pg
	spec = pg.ControllerSpec(num_motors=4, levels_per_motor=16)
	ev = ControllerEvaluator(spec, num_eval_episodes=6, seed=99990101, episode_config=ec, num_eval_folds=5, train_spread=train_spread)
	ev._advance_fold()
	cap = _Capture()
	ev._score_population_rust([object()], cap)
	assert len(cap.calls) == 1, getattr(ev, "_rust_score_error", None)
	return cap.calls[0]


def test_pools():
	_, off = _args([])
	_, on = _args(TRACK)
	assert "track" not in _pool_kwargs(off, False) and "track" not in _pool_kwargs(off, True)
	steps = on.steps_per_episode
	rows = steps + 1 + 150
	rep = _pool_kwargs(on, False)["track"]
	assert rep[2] is False and len(rep[0]) == rows * 6 and all(v == 0.0 for v in rep[0]), "report pool: the zero (hold) table"
	srch = _pool_kwargs(on, True)["track"]
	assert srch[2] is True and len(srch[0]) == 6 * rows * 6 and srch[1] == 150
	assert any(v != 0.0 for v in srch[0]), "search pool: randomised figures"
	import dataclasses
	ev_on = dataclasses.replace(on, track=dataclasses.replace(on.track, eval_period_s=5.5))
	fig = _pool_kwargs(ev_on, False)["track"]
	import wnn.control._accel as ra
	assert fig[0] == ra.track_reference_table(5.5, steps, 0.001, 0.15, 1.0), "report pool: the eval figure from the Rust builder"
	print(f"✓ pools: off = no track; report = one shared table (zero / eval figure); search = {len(srch[0]) // (rows * 6)} "
	      f"per-episode randomised tables of {rows} rows")


def test_end_to_end_grid_trains_and_scores_with_rows():
	from wnn.control.controller_grid_search import ControllerGridSearch
	from wnn.control.feature_layout import feature_names
	from wnn.control import phased_ga as pg
	args, ec = _args(TRACK)
	gs = ControllerGridSearch(args, ec, 31337101)
	names = feature_names(gs._probe_spec)
	assert names[-4:] == ["ev_x", "ev_y", "ar_x", "ar_y"], names[-6:]
	dropped = pg.resolved_drop_features(args)
	assert not set(dropped) & {"ev_x", "ev_y", "ar_x", "ar_y"}, f"a tracking row was dropped: {dropped}"
	bpf = gs._probe_spec.bits_per_feature
	ar = gs.thresholds[(len(names) - 2) * bpf:(len(names) - 1) * bpf]
	assert max(ar) - min(ar) > 0.1, f"ar_x ladder degenerate: {ar}"
	g = gs._random_genome(gs._enumerate_points()[0])
	gs._evaluator._evaluate_core([g], write_back=True, return_stats=True)
	m = gs._evaluator.score_genomes([g])[0]
	assert g.cells is not None and m.mean_attitude_error_deg == m.mean_attitude_error_deg
	print(f"✓ end to end: {len(names)} features (tracking rows last), ar ladder {ar[0]:.2f}..{ar[-1]:.2f} m/s², "
	      f"dropped {list(dropped) or 'none'}, trained + scored (err {m.mean_attitude_error_deg:.2f}°)")


def test_hold_only_mix_is_refused_at_calibration():
	from wnn.control.controller_grid_search import ControllerGridSearch
	args, ec = _args(TRACK + ["--track-hold-frac", "1.0"])
	_raises(lambda: ControllerGridSearch(args, ec, 31337101), ValueError, "calibrated CONSTANT", "hold-only calibration")
	print("✓ §2.1 item 8: a calibration that never flies the reference is refused (ar rows constant)")


def test_test_read_and_summary():
	import wnn.control._accel as ra
	from wnn.control.tracking import parse_track_test, summarize_sink
	assert parse_track_test("fig8:15,5.5,3.5") == [15.0, 5.5, 3.5]
	steps, w0 = ra.track_test_steps(5.5, 1.0, 1.0)
	assert (steps, w0) == (6500, 1000)
	sink = [0.04, 0.03, 1.5, 0.1, 0.0, -1.0, 100.0, 1.8, 9.0, 9.0, 9.0, 1.2, 1.0, 50.0, 30.0, 40.0]
	s = summarize_sink(sink)
	assert (s["episodes"], s["successes"], s["fails"]) == (2, 1, 1) and s["success_pct"] == 50.0
	assert abs(s["rmse3"] - 0.02) < 1e-12 and abs(s["med_xy"] - 0.015) < 1e-12 and s["max3"] == 0.1
	assert abs(s["med3"] - 0.018) < 1e-12, "MEDxyz = Σe3 / n_W over the successes (ABI 94)"
	print("✓ TEST read: track_test_steps (ramp + laps), summarize_sink (success-conditioned + pooled)")


def test_tilt_clamp_override():
	"""Amendment 2: the T0 control's test-time clamp override — default = the genome's own (spec
	untouched), 40 = the student law's clamp replaced (and provenance says so), refusals."""
	import math
	from wnn.control.tracking import tilt_clamp_override
	from wnn.control.evaluator import ControllerSpec
	spec = ControllerSpec(num_motors=4, levels_per_motor=2, obs_tilt_ref_err=(9.81, 1.0, 1.0, 0.5236))
	same, p0 = tilt_clamp_override(spec, None)
	assert same is spec and p0 == ""
	new, p = tilt_clamp_override(spec, 40.0)
	assert new.obs_tilt_ref_err[:3] == (9.81, 1.0, 1.0) and abs(new.obs_tilt_ref_err[3] - math.radians(40.0)) < 1e-12
	assert spec.obs_tilt_ref_err[3] == 0.5236 and p == "clamp_override:30.0001->40deg", p
	none, pn = tilt_clamp_override(ControllerSpec(num_motors=4, levels_per_motor=2), 40.0)
	assert none.obs_tilt_ref_err is None and "n/a" in pn
	_raises(lambda: tilt_clamp_override(spec, 95.0), ValueError, "(0, 90)", "clamp 95")
	print("✓ T0 tilt-clamp override: default = genome's own; 40° replaces the student law's clamp (provenance); refusals")


def test_review_fixes():
	"""Pre-deploy review: (3) the lead / step rounding is Rust's half-away-from-zero, asked from Rust —
	at an EXACT half (0.625 s / 0.25 s = 2.5) Python's banker's round() would give 2; (1) an absurd
	lead is refused, not wrapped; (4) the C exporter refuses a tracking genome."""
	import wnn.control._accel as ra
	from wnn.control.track_config import TrackConfig
	assert round(0.625 / 0.25) == 2, "the case must be one where banker's rounding differs"
	assert TrackConfig(lead_s=0.625).lead_steps(0.25) == 3 == ra.track_lead_steps(0.625, 0.25)
	assert TrackConfig.step_count(0.125, 0.25) == 1 and ra.track_test_steps(3.5, 4.0, 1.0, 0.001) == (15000, 1000)
	_raises(lambda: ra.track_lead_steps(5.0, 0.001), ValueError, "limit", "lead 5 s")
	_raises(lambda: ra.track_reference_table(5.5, 100, 0.001, 50.0), ValueError, "limit", "table with lead 50 s")
	_raises(lambda: TrackConfig(lead_s=2.0).validate(), ValueError, "lead_s", "TrackConfig lead 2 s")
	sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
	import export_controller_c as X
	from wnn.control.evaluator import ControllerSpec
	why = X._yaw_block_refusals(ControllerSpec(num_motors=4, levels_per_motor=2, obs_vel_err_xy=True, obs_acc_ref_xy=True))
	assert len(why) == 2 and all("CTRL-101" in w for w in why), why
	assert X._yaw_block_refusals(ControllerSpec(num_motors=4, levels_per_motor=2)) == []
	print("✓ review fixes: lead rounding from Rust (0.625/0.25 -> 3, not banker's 2); absurd leads refused; C export refuses tracking rows")


def _dump() -> dict:
	"""The flag-off behaviour of this tree (names, thresholds, features, train digest, rows)."""
	return H.dump("off")


def test_flag_off_equals_base():
	base_pp = os.environ.get("CTRL101_BASE_PYTHONPATH")
	if not base_pp:
		print("· flag-off vs base skipped (set CTRL101_BASE_PYTHONPATH to an ABI-76 site:src)")
		return
	run = lambda pp: P.decode(subprocess.run([sys.executable, os.path.abspath(__file__), "--dump"], env=dict(os.environ, PYTHONPATH=pp),
	                                           capture_output=True, text=True, cwd="/tmp", check=True).stdout.strip().splitlines()[-1])
	old, new = run(base_pp), run(os.environ["PYTHONPATH"])
	assert (old["_abi"], new["_abi"]) == (76, 78), (old["_abi"], new["_abi"])
	assert old["_src"] != new["_src"]
	for key in ("names", "thresholds", "token", "ctbr", "features", "train_digest", "scorer_rows"):
		assert old[key] == new[key], f"flag off: {key} moved between ABI 76 and ABI 78"
	added = set(new["args"]) - set(old["args"])
	assert added == NEW_ARGS and not set(old["args"]) - set(new["args"]), (sorted(added), NEW_ARGS)
	assert {k: v for k, v in new["args"].items() if k not in NEW_ARGS} == old["args"], "a pre-existing arg moved"
	assert new["args"]["track"] == "'off'" and new["args"]["obs_vel_err_xy"] == "False"
	print(f"✓ flag off == ABI 76: names ({len(new['names'])}), thresholds ({len(new['thresholds'])}), token, ctbr, "
	      f"args, features ({len(new['features'])} steps), train digest {new['train_digest']}, scorer rows {new['scorer_rows']}")


if __name__ == "__main__":
	if "--dump" in sys.argv:
		print(P.encode(_dump()))
		sys.exit(0)
	test_cli_and_refusals()
	test_training_hosts()
	test_pools()
	test_test_read_and_summary()
	test_tilt_clamp_override()
	test_review_fixes()
	test_hold_only_mix_is_refused_at_calibration()
	test_end_to_end_grid_trains_and_scores_with_rows()
	test_flag_off_equals_base()
	print("\nAll CTRL-101 Phase A Python tests passed.")
