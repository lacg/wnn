"""CTRL-155 A1 (--ctbr-absolute-banks) and CTRL-157 / CTRL-158 (--obs-mid-twins), Python side (controller ABI 101).

  * flag OFF is today's TWTM across two source trees: for the flown TWTM s1 recipe the fitted thresholds, the calibration
    token, the resolved ctbr dict and every parsed argument are EQUAL between $CTRL155_BASE_PYTHONPATH (the ABI-100 tree,
    ctrl154-gap-probes / main) on its own wheel ($CTRL155_BASE_SITE) and this tree on the ABI-101 wheel ($CTRL155_SITE);
  * --ctbr-absolute-banks T,R,P adds exactly ctbr['absolute_banks'] = 7 and nothing else; refused without the delta law;
  * --obs-mid-twins gyro=..,att=.. appends gyro_x_m, gyro_y_m, roll_err_m, pitch_err_m AFTER every outer twin with the
    fixed MidTwins ladders; every other row byte-identical; pos=.. appends e_x_m, e_y_m; refusals (unknown group, C >= B,
    too many twins);
  * CTRL-155 A2 --obs-ctbr-sp-prev (+ --dagger-label-delta) adds ctbr['obs_sp_prev'] and csp_t, csp_p, csp_q, csp_r
    FIRST in the cascade block; every other row byte-identical; refused without --ctbr-delta-law;
  * the registry knows the keys.

Run: CTRL155_BASE_PYTHONPATH=<abi100 src> CTRL155_BASE_SITE=<site154> CTRL155_SITE=<site155> \
     PYTHONPATH=<site155>:src python tests/controller_ctrl155_158_levers.py
"""

from __future__ import annotations

import _dump_protocol as P  # tests/: the child->parent dump line (WNN-12)
import os
import shlex
import subprocess
import sys

import numpy as np

# The flown TWTM s1 argv (logs/controller/ctrl48/C-S2-d_wposx2_a89_..._trpl2h5otb10twtm_full_s1.out), deduped, saves dropped.
TWTM_ARGV = "--levels 16 --lamarckian --max-cells-strict --conns-gens 5 --conns-patience 3 --memory-gens 120 --memory-patience 2 --pop 50 --num-eval-folds 5 --check-interval 2 --magnitude-aware-patience --eval-episodes 100 --memory-eval-episodes 200 --steps 5000 --tilt 5.0 --fit-aggregation zscore --zrank-clamp 3.0 --gate-stable 0.70 --gate-err 8.0 --delta-gamma 1.0 --grid-bits 24 --grid-output-neurons 256 --test-episodes 100 --holdout-pop-sample 8 --runs 1 --memory-mode BINARY --airframe cf21_brushless --disturbance L4C --teacher mpcof --obs-peraxis-p --obs-peraxis-i --no-obs-peraxis-yaw --obs-yaw-err --obs-yaw-err-i --obs-collective-cmd --obs-alt-err --obs-vz --translation --reward-lambda-alt 0 --grid-state-neurons 0 --max-state-neurons 0 --skip-stages connections,bits,memory --max-output-neurons 512 --max-cells 1000000000 --teacher-hover derived --xy-offset 0.5 --obs-pos-err-xy --obs-vel-xy --att-err-ref tilt --neurons-gens 15 --neurons-patience 3 --eval-mem-budget auto --rotor-drag 0.78 --motor-lag-s 0.20 --output-mode ctbr --action-repeat 10 --ctbr-delta-law --delta-leak 0.7 --delta-max 0.6 --rg-gate off --fit-weight-err-sq 0.2557 --fit-weight-stable 0.2045 --fit-weight-steady 0.3580 --fit-weight-pos 0.1818 --receptive-fields axis --rf-cross 0.2 --calib-episodes 200 --drop-constant-features --test-seeds 99990101 99990102 99990103 99990104 99990105 99990106 99990107 99990108 99990109 99990110 99990111 99990112 99990113 99990114 99990115 99990116 99990117 99990118 99990119 99990120 99990121 99990122 99990123 99990124 99990125 99990126 99990127 99990128 99990129 99990130 99990131 99990132 99990133 99990134 99990135 --base-seed 31337001 --obs-att-bias-pred --write-rule vote --vote-share 0.1 --val-units 20 --select-tail p99 --yaw-centred-ladder dense --yaw-integral-leak 0.9995 --obs-tilt-ref-err --zrank-pos-floor auto --obs-yaw-from-att-est --delta-max-yaw 0.5 --ctbr-gamma 1 2 2 3 --gyro-z-ladder dense --gyro-xy-ladder dense_hold --anchor-mass nominal --teacher-privileged --teacher-drop-infeasible --pos-sensor-noise 0.001 0.01 --alt-sensor-noise 0.001 0.01 --pos-sensor-delay 10 --pos-sensor-rate 100 --alt-sensor-rate 100 --pos-sensor-drop 0.07 --track fig8 --track-T-range 3.5 20 --track-hold-frac 0.25 --track-ramp-frac 0.25 --track-ramp-s 1.0 --track-rotate --track-lead-s 0.15 --track-max-tilt-deg 40 --track-crash-m 1.0 --track-teacher ff --track-eval-T 5.5 --track-test fig8:15,5.5,3.5 --track-laps 4 --obs-vel-err-xy --obs-acc-ref-xy --track-input-range ar=0.1:7,ev=0.01:2 --track-T-dist fastmix:0.3:3.5:4.5 --alt-integral pi --input-outer-range abp=2:0.4,pos=2:0.9,vel=2:2.5,ev=2:1.5,ar=2:6.5 --obs-outer-twins gyro=0.8:4.5,att=0.15:0.65,atti=11:60,acc=0.67:1.7,vz=0.11:0.7 --bits-per-feature 10 --train-tw-tail-mix 0:1.7:0.3:2.5 --train-mass-jitter 0.38"
ABS = ["--ctbr-absolute-banks", "T,R,P"]
MID157 = ["--obs-mid-twins", "gyro=0.026:0.8,att=0.00785:0.0436"]
MID158 = ["--obs-mid-twins", "pos=0.008:0.06"]
A2 = ["--obs-ctbr-sp-prev", "--dagger-label-delta"]
NEW_KEYS = ("ctbr_absolute_banks", "obs_mid_twins", "obs_ctbr_sp_prev", "select_hold_pool")  # args new in ABI 101


def _probe(extra: list[str], drop: tuple[str, ...] = ()):
	"""(args, ec, spec) resolved the way phased_ga resolves a run before its grid; `drop` removes
	argv fragments (e.g. "--ctbr-delta-law ") from the TWTM argv text (refusal checks)."""
	from wnn.control import phased_ga as pg
	from wnn.control.controller_grid_search import ControllerGridSearch
	argv = TWTM_ARGV
	for frag in drop:
		assert frag in argv, frag
		argv = argv.replace(frag, "")
	args = pg.build_arg_parser().parse_args(shlex.split(argv) + extra)
	ec = pg.episode_config_from_args(args)
	args._conn_policy, args._conn_policy_min = "spread", 2
	pg.resolve_ctrl46_args(args)
	pg._resolve_ctbr(args, ec)
	args._dhat_b = None
	gs = ControllerGridSearch.__new__(ControllerGridSearch)
	gs._args, gs._ec, gs._rng_master = args, ec, np.random.default_rng(7)
	gs._valid_pairs, spec = gs._compute_valid_pairs()
	return args, ec, spec


def dump(extra: list[str]) -> dict:
	"""Everything a run's address function and resolution depend on (floats by repr)."""
	from wnn.control import phased_ga as pg
	from wnn.control.feature_layout import feature_names
	from wnn.seeds import resolve_seed_set
	args, ec, spec = _probe(extra)
	s = resolve_seed_set(base=args.base_seed, run_index=0, train=args.train_seed, test=args.test_seed, val=args.val_seed)
	thr = pg._test_thresholds(args, ec, spec, 0, s.train, use_score=True)
	public = {k: repr(v) for k, v in sorted(vars(args).items()) if not k.startswith("_") and k not in NEW_KEYS}
	return {"thresholds": [repr(float(t)) for t in thr], "names": list(feature_names(spec)),
	        "bpf": int(spec.bits_per_feature), "token": pg.calibration_from_args(args).token(),
	        "ctbr": repr(sorted(args._ctbr.items())), "args": public}


def _dump_in(pythonpath: str, extra: list[str], site_env: str = "CTRL155_SITE") -> dict:
	# WNN-18: CTRL155_BASE_SITE (default = CTRL155_SITE) lets the base tree run on its own ABI's wheel.
	site = os.environ.get(site_env) or os.environ.get("CTRL155_SITE", "")
	env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (site, pythonpath) if p))
	r = subprocess.run([sys.executable, os.path.abspath(__file__), "--dump", *extra], env=env,
	                   capture_output=True, text=True, cwd="/tmp")
	if r.returncode != 0:
		raise RuntimeError(f"dump @ {pythonpath}: rc={r.returncode}\n{r.stderr[-3000:]}")
	return P.decode_last_line(r.stdout)


def _here() -> str:
	return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def _blocks(d: dict) -> dict:
	bpf = d["bpf"]
	return {n: [float(t) for t in d["thresholds"][i * bpf:(i + 1) * bpf]] for i, n in enumerate(d["names"])}


def _moved(off: dict, on: dict) -> list[str]:
	b_off, b_on = _blocks(off), _blocks(on)
	return [n for n in b_off if b_off[n] != b_on[n]]



def test_parse_and_refusals():
	from wnn.control.ctbr_absolute_banks import CtbrAbsoluteBanks
	from wnn.control.mid_twins import MidTwins
	assert CtbrAbsoluteBanks.parse("T,R,P").mask == 7 and CtbrAbsoluteBanks.parse("y").mask == 8
	assert CtbrAbsoluteBanks(7).letters() == "T,R,P"
	for bad in ("", "X", "T,T"):
		try:
			CtbrAbsoluteBanks.parse(bad)
		except ValueError:
			continue
		raise AssertionError(f"accepted absolute banks {bad!r}")
	m = MidTwins.parse(MID157[1])
	assert m.names() == ("gyro_x_m", "gyro_y_m", "roll_err_m", "pitch_err_m")
	c = m.cuts(0.026, 0.8, 10)
	assert len(c) == 10 and np.all(np.diff(c) > 0) and c[5] > 0.026 and c[-1] < 0.8, c
	assert np.allclose(c[5:], 0.026 * (0.8 / 0.026) ** (np.arange(1, 6) / 6.0))
	for bad in ("yaw=0.1:0.2", "gyro=0.8:0.026", "gyro=0:0.1", "gyro", "gyro=0.1:0.2,gyro=0.2:0.3"):
		try:
			MidTwins.parse(bad)
		except ValueError:
			continue
		raise AssertionError(f"accepted mid twins {bad!r}")
	print("ok parse / refusals (absolute banks, mid twins)")


def test_absolute_banks_moves_only_the_ctbr_key():
	off, on = _dump_in(_here(), []), _dump_in(_here(), ABS)
	assert on["thresholds"] == off["thresholds"] and on["names"] == off["names"] and on["token"] == off["token"]
	assert on["args"] == off["args"]
	assert on["ctbr"] == repr(sorted({**dict(eval(off["ctbr"])), "absolute_banks": 7}.items())), (on["ctbr"], off["ctbr"])
	print("ok --ctbr-absolute-banks T,R,P: ctbr['absolute_banks'] = 7, nothing else moved")


def _blocks(d: dict) -> dict:
	bpf = d["bpf"]
	return {n: [float(t) for t in d["thresholds"][i * bpf:(i + 1) * bpf]] for i, n in enumerate(d["names"])}


def _check_mid(extra: list[str], new_rows: tuple[str, ...]):
	from wnn.control.mid_twins import MidTwins
	off, on = _dump_in(_here(), []), _dump_in(_here(), extra)
	n0 = len(off["names"])
	assert on["names"][:n0] == off["names"] and tuple(on["names"][n0:]) == new_rows, on["names"][n0 - 2:]
	assert on["thresholds"][:n0 * off["bpf"]] == off["thresholds"], "a pre-existing row's ladder moved"
	m, b = MidTwins.parse(extra[1]), _blocks(on)
	for r in new_rows:
		lo, hi = m.group_of(r)
		assert np.allclose(b[r], m.cuts(lo, hi, on["bpf"])), (r, b[r])
	print(f"  token OFF ...{off['token'][-50:]} | ON ...{on['token'][-70:]}")
	print(f"ok {extra[1]}: +{len(new_rows)} rows {new_rows} after every outer twin; {n0} rows byte-identical")


def test_mid_twins_157():
	_check_mid(MID157, ("gyro_x_m", "gyro_y_m", "roll_err_m", "pitch_err_m"))


def test_mid_twins_158():
	_check_mid(MID158, ("e_x_m", "e_y_m"))


def test_sp_prev_a2():
	off, on = _dump_in(_here(), []), _dump_in(_here(), A2)
	new = ["csp_t", "csp_p", "csp_q", "csp_r"]
	assert [n for n in on["names"] if n not in off["names"]] == new, on["names"]
	assert [n for n in on["names"] if n not in new] == off["names"], "a5 must only INSERT rows"
	b_off, b_on = _blocks(off), _blocks(on)
	assert all(b_on[n] == b_off[n] for n in off["names"]), [n for n in off["names"] if b_on[n] != b_off[n]]
	for n in new:
		assert len(set(b_on[n])) > 1 and all(-1.0 <= t <= 1.0 for t in b_on[n]), (n, b_on[n])
	assert on["ctbr"] == repr(sorted({**dict(eval(off["ctbr"])), "obs_sp_prev": True}.items())), (on["ctbr"], off["ctbr"])
	assert on["token"] == off["token"]
	moved = sorted(k for k in set(on["args"]) | set(off["args"]) if on["args"].get(k) != off["args"].get(k))
	assert moved == ["dagger_label_delta"], moved   # the arm's second (existing) flag, nothing else
	try:
		# without the delta law (and the yaw delta knob that needs it: refused on its own otherwise)
		_probe(A2, drop=("--ctbr-delta-law ", "--delta-max-yaw 0.5 "))
	except SystemExit as e:
		assert "needs --ctbr-delta-law" in str(e), e
	else:
		raise AssertionError("--obs-ctbr-sp-prev accepted without the delta law")
	print(f"ok --obs-ctbr-sp-prev: +{len(new)} rows {new} with real ladders, ctbr['obs_sp_prev'], nothing else moved; "
	      "refused without the delta law")


def test_flag_off_is_twtm():
	base_pp = os.environ.get("CTRL155_BASE_PYTHONPATH")
	if not base_pp:
		raise SystemExit("set CTRL155_BASE_PYTHONPATH to the ABI-100 src tree (and CTRL155_BASE_SITE to its wheel)")
	old, new = _dump_in(base_pp, [], "CTRL155_BASE_SITE"), _dump_in(_here(), [])
	assert set(old) == set(new)
	for key in old:
		assert old[key] == new[key], f"flag OFF: {key} moved between the ABI-100 tree and this tree"
	print(f"ok flag OFF == TWTM: {len(new['thresholds'])} thresholds, calib token, ctbr dict and "
	      f"{len(new['args'])} parsed arguments identical across the two trees")


def test_registry():
	from wnn.ram.experiments.params import KNOWN_PARAMS
	assert {"controller_ctbr_absolute_banks", "controller_obs_mid_twins", "controller_obs_ctbr_sp_prev"} <= set(KNOWN_PARAMS)
	print("ok registry knows the keys")


if __name__ == "__main__":
	if len(sys.argv) >= 2 and sys.argv[1] == "--dump":
		import contextlib
		import io
		with contextlib.redirect_stdout(io.StringIO()):
			d = dump(sys.argv[2:])
		print(P.encode(d))
		sys.exit(0)
	test_parse_and_refusals()
	test_registry()
	test_absolute_banks_moves_only_the_ctbr_key()
	test_mid_twins_157()
	test_mid_twins_158()
	test_sp_prev_a2()
	test_flag_off_is_twtm()
	print("ALL CTRL-155/157/158 lever tests passed")
