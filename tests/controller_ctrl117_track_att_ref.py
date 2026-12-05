"""CTRL-117 (--track-att-ref led|now, controller ABI 85), Python side.

  * TrackConfig: led (the default) keeps today's provenance and adds no kwarg (every Rust call byte-identical);
    now adds `track_att_ref="now"` to the TRAINING hosts (track_train_kwargs) and to every scorer
    (track_scorer_kwargs), and ',att_ref=now' to the provenance; an unknown value is refused;
  * the CLI: default led; --track-att-ref now needs --track fig8 and --att-err-ref tilt (refused at argv time);
    the flown TR argv + now resolves to ec.track.att_ref == "now";
  * the registry knows controller_track_att_ref and the dashboard adapter refuses it (phased_ga-only);
  * the wheel (ABI 85): RewardGatedConfigPacked carries / refuses it; a rival scored through the real Python path
    (classical_baseline.teacher_metrics, the TR config on the T = 3.5 figure) moves its err / steady under now while
    every position number is bit-identical (only the metric reference moved).

Run (before install; prepend the unpacked ABI-85 wheel dir to shadow the installed one):
  PYTHONPATH=<unpacked wheel>:<repo>/src python tests/controller_ctrl117_track_att_ref.py
"""

from __future__ import annotations

import dataclasses as dc
import os
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from controller_ctrl107_track_input_range import TR_ARGV  # noqa: E402

TR_PROV = "track:fig8:T[3.5,20],hold=0.25,ramp=0.25/1s,rot,lead=0.15s,tilt=40,crash=1m,eval=5.5"
TR_KWARG = [3.5, 20.0, 0.25, 0.25, 1.0, 1.0, 0.15]


def _refuses(fn, exc) -> bool:
	try:
		fn()
	except exc:
		return True
	return False


def _ec(extra: list[str]):
	from wnn.control import phased_ga as pg
	args = pg.build_arg_parser().parse_args(shlex.split(TR_ARGV) + extra)
	return args, pg.episode_config_from_args(args)


def test_track_config():
	from wnn.control.track_config import TrackConfig as T
	d = T(eval_period_s=5.5)
	assert d.provenance() == TR_PROV and d.track_att_ref_kwargs() == {}, d.provenance()
	on = T(eval_period_s=5.5, att_ref="now")
	assert on.kwarg() == TR_KWARG, "the TRAIN spec kwarg must not move"
	assert on.track_att_ref_kwargs() == {"track_att_ref": "now"}
	assert on.provenance() == TR_PROV + ",att_ref=now", on.provenance()
	assert _refuses(lambda: T(att_ref="lead").validate(), ValueError)
	print("✓ TrackConfig: led = today's provenance, no kwarg; now = track_att_ref='now' + ',att_ref=now'; 'lead' refused")


def test_cli_and_episode_config():
	from wnn.control import phased_ga as pg
	from wnn.control.tracking import resolve_track_args
	args, ec = _ec([])
	assert args.track_att_ref == "led" and ec.track.att_ref == "led"
	assert "track_att_ref" not in ec.track_train_kwargs()
	assert "track_att_ref" not in ec.track_scorer_kwargs(False, 1, 4, 100)
	args, ec = _ec(["--track-att-ref", "now"])
	assert ec.track.att_ref == "now"
	assert ec.track_train_kwargs()["track_att_ref"] == "now"
	assert ec.track_scorer_kwargs(True, 1, 4, 100)["track_att_ref"] == "now"
	assert ec.track_scorer_kwargs(False, 1, 4, 100)["track_att_ref"] == "now"
	assert pg.track_token(args, ec).startswith(TR_PROV + ",att_ref=now"), pg.track_token(args, ec)
	no_track = shlex.split(TR_ARGV.split(" --track fig8")[0]) + ["--track-att-ref", "now"]
	level = shlex.split(TR_ARGV.replace("--att-err-ref tilt", "--att-err-ref level")) + ["--track-att-ref", "now"]
	for argv in (no_track, level):
		assert _refuses(lambda: resolve_track_args(pg.build_arg_parser().parse_args(argv)), SystemExit), argv[-4:]
	print("✓ CLI: default led (no kwarg anywhere); now reaches the trainer + both scorer pools + the provenance token; "
	      "refused without --track fig8 or with --att-err-ref level")


def test_registry_and_adapter_refusal():
	from wnn.control.flow_adapter import _refuse_unbuilt_keys
	from wnn.ram.experiments.params import KNOWN_PARAMS
	key = "controller_track_att_ref"
	assert key in KNOWN_PARAMS, key
	_refuse_unbuilt_keys({key: None})
	assert _refuses(lambda: _refuse_unbuilt_keys({key: "now"}), ValueError), "the adapter must refuse it"
	print("✓ registry knows controller_track_att_ref; the dashboard adapter refuses it (phased_ga-only)")


def test_wheel_config():
	from wnn.control._accel import require_accel
	rc = require_accel()
	assert int(rc.ABI_VERSION) >= 85, rc.ABI_VERSION   # --track-att-ref arrived in controller ABI 85
	base = dict(translation=True, af_mass=0.035, xy_offset=0.5, att_err_tilt_ref=True, track=TR_KWARG)
	assert rc.RewardGatedConfigPacked(**base).track_att_ref == "led"
	assert rc.RewardGatedConfigPacked(**base, track_att_ref="now").track_att_ref == "now"
	for bad in ({**base, "track_att_ref": "lead"}, {**base, "att_err_tilt_ref": False, "track_att_ref": "now"},
	            {**{k: v for k, v in base.items() if k != "track"}, "track_att_ref": "now"}):
		assert _refuses(lambda: rc.RewardGatedConfigPacked(**bad), ValueError), bad
	print("✓ wheel ABI 85: RewardGatedConfigPacked default led, carries now, refuses 'lead' / no tilt ref / no track")


def test_rival_through_python_path():
	from wnn.control import classical_baseline as CB
	_, ec = _ec([])
	ec = dc.replace(ec, track=dc.replace(ec.track, eval_period_s=3.5), steps_per_episode=3000)
	draw = CB.HoldoutDraw(seed=99990101, episodes=8, steps=3000, eval_folds=5)
	row = lambda e: CB.teacher_metrics(e, draw, CB.TeacherFeed(use_estimator=True), 4, 10, "mpcofA")
	led = row(ec)
	now = row(dc.replace(ec, track=dc.replace(ec.track, att_ref="now")))
	for k in ("mean_position_error_m", "mean_altitude_error_m", "mean_dx_m", "mean_dy_m", "mean_position_hold_m"):
		assert led[k] == now[k], f"{k} moved: {led[k]} vs {now[k]} — the reference leaked into the flight"
	assert led["mean_attitude_error_deg"] != now["mean_attitude_error_deg"], "now did not move the err row"
	print(f"✓ MPCOF rival, TR config, fig-8 T=3.5 (8 eps): err led {led['mean_attitude_error_deg']:.2f}° -> now "
	      f"{now['mean_attitude_error_deg']:.2f}°, steady {led['mean_steady_error_deg']:.2f}° -> {now['mean_steady_error_deg']:.2f}°; "
	      f"position {led['mean_position_error_m']:.4f} m identical")


if __name__ == "__main__":
	test_track_config()
	test_cli_and_episode_config()
	test_registry_and_adapter_refusal()
	test_wheel_config()
	test_rival_through_python_path()
	print("ALL CTRL-117 PYTHON CHECKS PASS")
