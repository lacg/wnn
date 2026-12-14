"""CTRL-107 lever 2 (--track-T-dist, controller ABI 83), Python side.

  * TrackConfig: loguniform (the default) keeps today's 7-float kwarg and provenance; freq / fastmix:P:LO:HI
    append [dist, p, lo, hi] (controller/track_spec.rs PeriodDist) and ',Tdist=<spec>' to the provenance;
    malformed / out-of-range specs are refused; the CLI refuses the flag without --track fig8;
  * the registry knows controller_track_T_dist and the dashboard adapter refuses it (phased_ga-only);
  * flag OFF is today's TR, measured across two source trees AND two wheels: for the flown TR s1 argv the
    fitted thresholds (the calibration sampler draws its figures through TrackSpec::draw), the calibration
    token, the resolved ctbr dict, every parsed argument (track_T_dist excluded only at its default), the
    track kwarg + provenance and a 64-episode track_fold_tables search fold are EQUAL between
    $C107L2_BASE_PYTHONPATH (the pre-lever-2 tree on the ABI-82 wheel) and $C107L2_NEW_PYTHONPATH (this tree
    on the ABI-83 wheel; default <repo>/src on the installed wheel);
  * flag ON (the 83 tree): the kwarg is 11 floats, the fold's periods move, the thresholds of the
    non-tracking rows do not need to (not asserted: the calibration mix changes by design).

Run (before install; each PYTHONPATH may prepend an unpacked wheel dir to shadow the installed one):
  C107L2_BASE_PYTHONPATH=<w82>:<pre-lever-2 src> C107L2_NEW_PYTHONPATH=<w83>:src PYTHONPATH=src \\
    python tests/controller_ctrl107_track_T_dist.py
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import _dump_protocol as P  # tests/: the child->parent dump line (WNN-12)
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from controller_ctrl107_track_input_range import TR_ARGV, TR_TOKEN, _probe  # noqa: E402

TR_PROV = "track:fig8:T[3.5,20],hold=0.25,ramp=0.25/1s,rot,lead=0.15s,tilt=40,crash=1m,eval=5.5"
TR_KWARG = [3.5, 20.0, 0.25, 0.25, 1.0, 1.0, 0.15]
ON_SPEC = "fastmix:0.3:3.5:4.5"
OFF_DEFAULT_KEYS = {"track_T_dist": "loguniform", "track_att_ref": "led"}  # CTRL-117: led = off
FOLD = (31337001, 64, 2000, 0.001)   # (seed, episodes, steps, dt) of the fold fingerprint


def _here() -> str:
	return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def _refuses(fn, exc) -> bool:
	try:
		fn()
	except exc:
		return True
	return False


def dump(extra: list[str]) -> dict:
	"""Everything flag-off must keep: thresholds, token, ctbr, args, the track kwarg / provenance, a fold."""
	from wnn.control import phased_ga as pg
	from wnn.control import _accel
	from wnn.seeds import resolve_seed_set
	args, ec, spec = _probe(extra)
	s = resolve_seed_set(base=args.base_seed, run_index=0, train=args.train_seed, test=args.test_seed, val=args.val_seed)
	thr = pg._test_thresholds(args, ec, spec, 0, s.train, use_score=True)
	public = {k: repr(v) for k, v in sorted(vars(args).items()) if not k.startswith("_")
	          and not (k in OFF_DEFAULT_KEYS and v == OFF_DEFAULT_KEYS[k])}
	kw = ec.track.kwarg()
	seed, eps, steps, dt = FOLD
	fold = np.asarray(_accel.track_fold_tables(kw, seed, eps, steps, dt), dtype=np.float32)
	return {"thresholds": [repr(float(t)) for t in thr], "token": pg.calibration_from_args(args).token(),
	        "ctbr": repr(sorted(args._ctbr.items())), "args": public, "kwarg": [repr(float(x)) for x in kw],
	        "prov": ec.track.provenance(), "fold": hashlib.sha1(fold.tobytes()).hexdigest(),
	        "_abi": int(_accel.require_accel().ABI_VERSION), "_src": os.path.dirname(pg.__file__)}


def _dump_in(pythonpath: str, extra: list[str]) -> dict:
	env = dict(os.environ, PYTHONPATH=pythonpath)
	r = subprocess.run([sys.executable, os.path.abspath(__file__), "--dump", *extra], env=env,
	                   capture_output=True, text=True, cwd="/tmp")
	if r.returncode != 0:
		raise RuntimeError(f"dump @ {pythonpath}: rc={r.returncode}\n{r.stderr[-3000:]}")
	return P.decode_last_line(r.stdout)


def test_track_config():
	from wnn.control.track_config import TrackConfig as T
	d = T(eval_period_s=5.5)
	assert d.kwarg() == TR_KWARG and d.provenance() == TR_PROV, (d.kwarg(), d.provenance())
	assert T(t_dist="freq").kwarg() == TR_KWARG[:7] + [1.0, 0.0, 0.0, 0.0]
	on = T(t_dist=ON_SPEC, eval_period_s=5.5)
	assert on.kwarg() == TR_KWARG + [2.0, 0.3, 3.5, 4.5], on.kwarg()
	assert on.provenance() == TR_PROV.replace("T[3.5,20]", f"T[3.5,20],Tdist={ON_SPEC}"), on.provenance()
	for bad in ("uniform", "freq:1", "loguniform:0", "fastmix", "fastmix:0.3:3.5", "fastmix:a:3.5:4.5",
	            "fastmix:0:3.5:4.5", "fastmix:1:3.5:4.5", "fastmix:0.3:3:4.5", "fastmix:0.3:3.5:21",
	            "fastmix:0.3:4.5:4.5", "fastmix:nan:3.5:4.5"):
		assert _refuses(lambda: T(t_dist=bad).kwarg(), ValueError), bad
	print(f"✓ TrackConfig: loguniform = today's 7 floats + provenance; freq / {ON_SPEC} append [dist, p, lo, hi] "
	      "and ',Tdist=..'; 12 malformed / out-of-range specs refused")


def test_cli():
	import shlex
	from wnn.control import phased_ga as pg
	from wnn.control.tracking import resolve_track_args, track_from_args
	parse = lambda extra: pg.build_arg_parser().parse_args(shlex.split(TR_ARGV) + extra)
	assert parse([]).track_T_dist == "loguniform"
	assert track_from_args(parse(["--track-T-dist", ON_SPEC])).kwarg()[7:] == [2.0, 0.3, 3.5, 4.5]
	no_track = shlex.split(TR_ARGV.split(" --track fig8")[0])
	resolve_track_args(pg.build_arg_parser().parse_args(no_track))
	for argv in (no_track + ["--track-T-dist", "freq"], shlex.split(TR_ARGV) + ["--track-T-dist", "fastmix:0.3:2:4.5"]):
		assert _refuses(lambda: resolve_track_args(pg.build_arg_parser().parse_args(argv)), SystemExit), argv[-2:]
	print("✓ CLI: default loguniform; --track-T-dist without --track fig8 and an out-of-range fastmix refused at argv time")


def test_registry_and_adapter_refusal():
	from wnn.control.flow_adapter import _refuse_unbuilt_keys
	from wnn.ram.experiments.params import KNOWN_PARAMS
	key = "controller_track_T_dist"
	assert key in KNOWN_PARAMS, key
	_refuse_unbuilt_keys({key: None})
	assert _refuses(lambda: _refuse_unbuilt_keys({key: ON_SPEC}), ValueError), "the adapter must refuse it"
	print("✓ registry knows controller_track_T_dist; the dashboard adapter refuses it (phased_ga-only)")


def test_flag_off_is_tr() -> dict:
	base_pp = os.environ.get("C107L2_BASE_PYTHONPATH")
	if not base_pp:
		raise SystemExit("set C107L2_BASE_PYTHONPATH to the pre-lever-2 src tree (+ its ABI-82 wheel dir)")
	new_pp = os.environ.get("C107L2_NEW_PYTHONPATH", _here())
	old, new = _dump_in(base_pp, []), _dump_in(new_pp, [])
	assert old["_src"] != new["_src"], "both dumps imported the same source tree"
	assert set(old) == set(new)
	for key in old:
		if not key.startswith("_"):
			assert old[key] == new[key], f"flag OFF: {key} moved between the pre-lever-2 tree and this tree"
	assert new["token"] == TR_TOKEN and new["prov"] == TR_PROV, (new["token"], new["prov"])
	print(f"✓ flag OFF == TR s1 across trees and wheels (ABI {old['_abi']} {old['_src']} vs ABI {new['_abi']} "
	      f"{new['_src']}): {len(old['thresholds'])} thresholds, token, ctbr, {len(old['args'])} parsed arguments, "
	      f"kwarg {len(old['kwarg'])} floats, provenance and the {FOLD[1]}-episode fold sha1 {old['fold'][:12]} identical")
	return new


def test_flag_on(off: dict):
	new_pp = os.environ.get("C107L2_NEW_PYTHONPATH", _here())
	on = _dump_in(new_pp, ["--track-T-dist", ON_SPEC])
	assert len(on["kwarg"]) == 11 and on["fold"] != off["fold"], "flag ON must change the search fold"
	assert on["prov"].startswith(f"track:fig8:T[3.5,20],Tdist={ON_SPEC},"), on["prov"]
	moved = sum(a != b for a, b in zip(on["thresholds"], off["thresholds"]))
	print(f"✓ flag ON ({ON_SPEC}): kwarg 11 floats, fold sha1 {on['fold'][:12]} != {off['fold'][:12]}, "
	      f"{moved}/{len(off['thresholds'])} thresholds moved (calibration flies the new mix)")


if __name__ == "__main__":
	if len(sys.argv) >= 2 and sys.argv[1] == "--dump":
		with contextlib.redirect_stdout(io.StringIO()):
			d = dump(sys.argv[2:])
		print(P.encode(d))
		sys.exit(0)
	test_track_config()
	test_cli()
	test_registry_and_adapter_refusal()
	off = test_flag_off_is_tr()
	test_flag_on(off)
	print("ALL CTRL-107 track-T-dist tests passed")
