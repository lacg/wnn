"""CTRL-145 arm 2 (ABI 89, "T/W-tail training", Luiz 10/12/2026): the TRAINING-only thrust-to-weight tail mix
(--train-tw-tail-mix PLO:LO:PHI:HI, controller/tw_tail.rs), measured across the two builds on the l2bnm probe recipe
(the CTRL-86 harness: G+T / l2b argv + --anchor-mass nominal, shrunk, the same dump):
  previous: $TWTAIL_BASE_PYTHONPATH (the previous src tree; its wheel = the venv's, ABI 88);
  this:     this tree with its own (built, not installed) wheel first on PYTHONPATH.

  1. registry / provenance / wheel: KNOWN_PARAMS + flow-adapter refusal, the twtail: provenance token (absent off),
     RewardGatedConfigPacked(train_tw_tail=) accepted / read back / refused (bad shares, unreachable tail, no
     translation), argparse refuses a malformed spec.
  2. flag off == the previous build: names, thresholds, calibration token, ctbr, every parsed argument (the new key
     resolves to None), provenance, 40 steps of features, the Lamarckian write-back digest after one short DAgger and
     the GA-search scorer rows.
  3. flag on reaches the TRAINING hosts: the calibration thresholds and the trainer digest move.
  4. no scorer reads it: one trained genome scored under the flag-on and flag-off configs — a TEST-unit report pool,
     a VAL-style pool and a GA-search pool (train_spread=True) — gives byte-identical scorer calls and rows.

Run: TWTAIL_BASE_PYTHONPATH=/tmp/twtail_base/src \\
     PYTHONPATH=<site89>:src python tests/controller_twtail_flag_off.py
"""

from __future__ import annotations

import hashlib
import _dump_protocol as P  # tests/: the child->parent dump line (WNN-12)
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import controller_ctrl86_flag_off as H  # noqa: E402  the CTRL-86 harness (argv, shrink, dump)

MIX = "0:1.7:0.3:2.5"
L2BNM = ["--anchor-mass", "nominal"]
VARIANTS = {"off": L2BNM, "on": L2BNM + ["--train-tw-tail-mix", MIX]}
NEW_KEYS = ("anchor_mass", "train_motor_asym_mag", "train_motor_lag_range", "train_inertia_jitter", "train_latency_range",
            "train_mass_jitter", "train_noise_scale", "train_motor_asym_range", "teacher_privileged",
            "teacher_drop_infeasible", "train_tw_tail_mix")


def dump(variant: str) -> dict:
	H.VARIANTS = {variant: VARIANTS[variant]}
	H.NEW_KEYS = H.NEW_KEYS + NEW_KEYS
	d = H.dump(variant)
	args, ec = H._args(VARIANTS[variant])
	d["_twt"] = repr(getattr(ec, "train_tw_tail", None))
	d["_new"] = {"train_tw_tail_mix": repr(getattr(args, "train_tw_tail_mix", None))}
	try:
		from wnn.control.evaluator import train_plant_token
		if train_plant_token(ec):
			d["prov"] = {**d["prov"], "train_plant": train_plant_token(ec)}
	except ImportError:
		pass
	return d


def _dump_in(pythonpath: str, variant: str) -> dict:
	env = dict(os.environ, PYTHONPATH=pythonpath, WNN_CONTROLLER_GPU_EVAL="0")
	r = subprocess.run([sys.executable, os.path.abspath(__file__), "--dump", variant], env=env,
	                   capture_output=True, text=True, cwd="/tmp")
	if r.returncode != 0:
		raise RuntimeError(f"{variant} @ {pythonpath}: rc={r.returncode}\n{r.stderr[-3000:]}")
	return P.decode_last_line(r.stdout)


def test_registry_provenance_wheel():
	from wnn.ram.experiments.params import KNOWN_PARAMS
	from wnn.control.flow_adapter import controller_spec_from_params
	from wnn.control.evaluator import train_plant_token, _train_asym_kwargs
	from wnn.control import phased_ga as pg
	import wnn.control._accel as ra
	assert "controller_train_tw_tail_mix" in KNOWN_PARAMS
	try:
		controller_spec_from_params({"controller_train_tw_tail_mix": MIX})
	except ValueError as e:
		assert "not built" in str(e), e
	else:
		raise AssertionError("the flow adapter did not refuse controller_train_tw_tail_mix")
	_, off = H._args(VARIANTS["off"])
	_, on = H._args(VARIANTS["on"])
	assert on.train_tw_tail == (0.0, 1.7, 0.3, 2.5), on.train_tw_tail
	assert "train_tw_tail" not in _train_asym_kwargs(off) and _train_asym_kwargs(on)["train_tw_tail"] == on.train_tw_tail
	assert train_plant_token(off) == "" and train_plant_token(on) == "twtail:0,1.7,0.3,2.5", train_plant_token(on)
	for k in ("stress_kwargs", "search_jitter_kwargs", "search_disturbance", "train_spread_on"):
		assert repr(getattr(on, k)()) == repr(getattr(off, k)()), f"{k} reads the mix"
	for bad in ("0.3:1.7:2.5", "a:1.7:0.3:2.5"):
		try:
			pg.build_arg_parser().parse_args(["--train-tw-tail-mix", bad])
		except SystemExit:
			pass
		else:
			raise AssertionError(f"argparse accepted {bad!r}")
	assert int(ra.require_accel().ABI_VERSION) == int(ra.EXPECTED_ABI) >= 89, (ra.EXPECTED_ABI,)
	_wheel_ctor(ra)
	print(f"✓ KNOWN_PARAMS + flow-adapter refusal, provenance twtail: (absent off), kwargs funnel, scorer kwargs "
	      f"unchanged, argparse refusals, wheel ABI {ra.EXPECTED_ABI} ctor accept / read back / refuse")


def _wheel_ctor(ra):
	base = dict(translation=True, af_mass=0.0393, af_k_thrust=0.2, mass_jitter=0.15, dist_enabled=True,
	            dist_motor_asym_mag=0.2)
	cfg = ra.RewardGatedConfigPacked(**base, train_tw_tail=(0.0, 1.7, 0.3, 2.5))
	assert tuple(round(x, 6) for x in cfg.train_tw_tail) == (0.0, 1.7, 0.3, 2.5), cfg.train_tw_tail
	assert ra.RewardGatedConfigPacked().train_tw_tail is None
	for bad, why in (((0.6, 1.7, 0.6, 2.5), "shares > 1"), ((0.0, 1.7, 0.3, 3.0), "unreachable high tail"),
	                 ((0.0, 1.7, 0.0, 2.5), "no share")):
		try:
			ra.RewardGatedConfigPacked(**base, train_tw_tail=bad)
		except ValueError:
			pass
		else:
			raise AssertionError(why)
	try:
		ra.RewardGatedConfigPacked(**{**base, "translation": False}, train_tw_tail=(0.0, 1.7, 0.3, 2.5))
	except ValueError:
		pass
	else:
		raise AssertionError("no translation")


def test_flag_off_is_previous_build() -> dict:
	base_pp = os.environ.get("TWTAIL_BASE_PYTHONPATH")
	if not base_pp:
		raise SystemExit("set TWTAIL_BASE_PYTHONPATH to the previous build's src tree (+ wheel)")
	new_pp = os.environ.get("PYTHONPATH", H._here())
	old, new = _dump_in(base_pp, "off"), _dump_in(new_pp, "off")
	assert int(old["_abi"]) < int(new["_abi"]) and old["_src"] != new["_src"], (old["_abi"], new["_abi"])
	for key in old:
		if not key.startswith("_"):
			assert old[key] == new[key], f"off: {key} moved between ABI {old['_abi']} and ABI {new['_abi']}"
	assert new["_twt"] == "None" and new["_new"] == {"train_tw_tail_mix": "None"}, (new["_twt"], new["_new"])
	print(f"✓ flag off (l2bnm) == ABI {old['_abi']} (this tree ABI {new['_abi']}): names ({len(new['names'])}), "
	      f"thresholds ({len(new['thresholds'])}), token, ctbr, args ({len(new['args'])}), provenance, features "
	      f"({len(new['features'])} steps), train digest {new['train_digest']}, scorer rows "
	      f"{new['scorer_rows'][0]['mean_attitude_error_deg']}; the new flag None")
	return new


def test_mix_reaches_training_hosts(off: dict):
	on = _dump_in(os.environ.get("PYTHONPATH", H._here()), "on")
	for key in ("thresholds", "train_digest"):
		assert on[key] != off[key], f"the mix did not move {key}"
	for key in ("names", "token", "ctbr", "features"):
		assert on[key] == off[key], f"the mix moved {key} (an architecture / input key)"
	assert on["prov"] == {**off["prov"], "train_plant": "twtail:0,1.7,0.3,2.5"}, on["prov"]
	print(f"✓ flag on ({MIX}): calibration thresholds + trainer digest move ({on['train_digest']}), architecture / "
	      "inputs unchanged, provenance adds train_plant=twtail:0,1.7,0.3,2.5 only")


def _fingerprint(value) -> str:
	if hasattr(value, "tobytes"):
		return hashlib.sha256(value.tobytes()).hexdigest()[:16]
	if isinstance(value, (list, tuple)):
		return "[" + ",".join(_fingerprint(v) for v in value) + "]"
	if isinstance(value, dict):
		return "{" + ",".join(f"{k}:{_fingerprint(v)}" for k, v in sorted(value.items())) + "}"
	r = repr(value)
	return type(value).__name__ if " at 0x" in r else r


def _scored(ec, args, gs, g, pools) -> tuple:
	import wnn.control._accel as A
	from wnn.control.evaluator import ControllerEvaluator
	calls, real = [], A.score_controllers_cpu

	def capture(*aa, **kk):
		calls.append(_fingerprint(list(aa)) + _fingerprint(kk))
		return real(*aa, **kk)
	A.score_controllers_cpu = capture
	try:
		rows = []
		for seed, spread in pools:
			ev = ControllerEvaluator(gs._probe_spec, num_eval_episodes=4, seed=seed, episode_config=ec,
			                         thresholds=gs.thresholds, max_train_workers=1, max_eval_workers_gpu=False,
			                         train_spread=spread)
			rows.append(H._metrics(ev.score_genomes([g])[0]))
	finally:
		A.score_controllers_cpu = real
	return calls, rows


def test_scorers_never_read_the_mix():
	from wnn.control.controller_grid_search import ControllerGridSearch
	os.environ["WNN_CONTROLLER_GPU_EVAL"] = "0"
	args, off = H._args(VARIANTS["off"])
	_, on = H._args(VARIANTS["on"])
	gs = ControllerGridSearch(args, off, 31337002)
	g = gs._random_genome(gs._enumerate_points()[0])
	gs._evaluator._evaluate_core([g], write_back=True, return_stats=True)
	pools = ((99990101, False), (31337099, False), (31337002, True))  # TEST unit, VAL-style, GA-search pool
	c_off, r_off = _scored(off, args, gs, g, pools)
	c_on, r_on = _scored(on, args, gs, g, pools)
	assert len(c_off) == len(pools) and c_on == c_off, "a scorer call moved with the mix"
	assert r_on == r_off, (r_on, r_off)
	print(f"✓ scorers never read the mix: {len(c_off)} scorer calls (TEST unit 99990101, VAL-style, GA-search pool) "
	      f"byte-identical, rows equal (err {r_off[0]['mean_attitude_error_deg']})")


if __name__ == "__main__":
	if len(sys.argv) == 3 and sys.argv[1] == "--dump":
		import contextlib, io
		with contextlib.redirect_stdout(io.StringIO()):
			d = dump(sys.argv[2])
		print(P.encode(d))
		sys.exit(0)
	test_registry_provenance_wheel()
	off = test_flag_off_is_previous_build()
	test_mix_reaches_training_hosts(off)
	test_scorers_never_read_the_mix()
	print("\nCTRL-145 arm 2 (ABI 89): T/W-tail mix flag-off pin, training reach and scorer isolation passed.")
