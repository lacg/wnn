"""CTRL-150 A2 (--rf-twin-share, controller ABI 96), Python side, on the flown TWTM s1 recipe.

  * flag OFF is today's TWTM, measured ACROSS TREES AND WHEELS: the CTRL-149 tree on the ABI-94 wheel
    ($CTRL150_BASE_PYTHONPATH + $CTRL150_BASE_SITE) vs this tree on the ABI-96 wheel ($CTRL150_SITE) give the SAME
    resolved spec (minus the new field), rf provenance token, parsed arguments (minus the new key) and the SAME output
    maps through a chain of random init -> mutate (NEURONS / CONNECTIONS / BITS / CLUSTER) -> crossover /
    crossover_average (every operator ends in the axis projection, where the ABI-96 change lives);
  * flag ON ('R=0.5,P=0.5'): in banks R and P the neurons of rank >= ceil(0.5 x n_bank) hold NO outer-twin bit after
    every operator; the open ranks and banks T / Y are the flag-off maps at init (same draws); the closed neurons gain
    inner damping bits (gyro / att err); widths, neuron counts and the cross budget are unchanged;
  * parse / token / refusals (RF off, no twin rows, FSN, bad values); registry knows the key, the adapter refuses it.

Run: CTRL150_BASE_PYTHONPATH=<ctrl149 src> CTRL150_BASE_SITE=<site94> CTRL150_SITE=<site96> \
     PYTHONPATH=<site96>:src python tests/controller_ctrl150_twin_share.py
"""

from __future__ import annotations

import _dump_protocol as P  # tests/: the child->parent dump line (WNN-12)
import os
import shlex
import subprocess
import sys

import numpy as np

from controller_ctrl149_dense_inner_cuts import TWTM_ARGV

FLAG = ["--rf-twin-share", "R=0.5,P=0.5"]
# WNN-18 (13/12/2026): the merged main also carries the other default-off arms' keys (CTRL-151 select_hold, CTRL-152
# teacher_pos_omega / train_err_ref); flag-off compares everything else.
NEW_KEYS = ("rf_twin_share", "select_hold", "teacher_pos_omega", "train_err_ref")
INNER = {1: ("gyro_x", "roll_err"), 2: ("gyro_y", "pitch_err")}


def _probe(extra: list[str]):
	"""(args, spec) resolved the way phased_ga resolves a run before its grid (no calibration)."""
	from wnn.control import phased_ga as pg
	from wnn.control.controller_grid_search import ControllerGridSearch
	args = pg.build_arg_parser().parse_args(shlex.split(TWTM_ARGV) + extra)
	ec = pg.episode_config_from_args(args)
	args._conn_policy, args._conn_policy_min = "spread", 2
	pg.resolve_ctrl46_args(args)
	pg._resolve_ctbr(args, ec)
	pg._refuse_rf_combos(args)
	args._dhat_b = None
	gs = ControllerGridSearch.__new__(ControllerGridSearch)
	gs._args, gs._ec, gs._rng_master = args, ec, np.random.default_rng(7)
	gs._valid_pairs, spec = gs._compute_valid_pairs()
	return args, spec


def _chain(spec) -> list:
	"""Output maps after init and after every operator of a fixed sequence (one rng, fixed seeds)."""
	from wnn.control.arch_strategy import default_controller_arch_config
	from wnn.control.evaluator import arch_shape_from_spec
	from wnn.control.recurrent_genome import RecurrentArchGenome
	from wnn.ram.strategies.optimization_dimension import OptimizationDimension as Dim
	cfg = default_controller_arch_config(spec)
	n, w = spec.num_motors * spec.levels_per_motor, int(spec.output_bits_per_neuron)
	shape = arch_shape_from_spec(spec)
	a = RecurrentArchGenome.random(shape, 0, n, 0, w, np.random.default_rng(1), config=cfg)
	b = RecurrentArchGenome.random(shape, 0, n, 0, w, np.random.default_rng(2), config=cfg)
	out, rng = [[list(s) for s in a.output_sampled]], np.random.default_rng(3)
	for step in range(6):
		for dim in (Dim.NEURONS, Dim.CONNECTIONS, Dim.BITS, Dim.CLUSTER):
			a = a.mutate(dim, 1.0, cfg, rng)
			out.append([list(s) for s in a.output_sampled])
		for op in ("crossover", "crossover_average"):
			child = getattr(RecurrentArchGenome, op)(a, b, rng, cfg)
			out.append([list(s) for s in child.output_sampled])
	return out


def dump(extra: list[str]) -> dict:
	from dataclasses import asdict
	from wnn.control import phased_ga as pg
	from wnn.control.feature_layout import feature_names
	args, spec = _probe(extra)
	public = {k: repr(v) for k, v in sorted(vars(args).items()) if not k.startswith("_") and k not in NEW_KEYS}
	sd = {k: repr(v) for k, v in sorted(asdict(spec).items()) if k not in NEW_KEYS}
	return {"args": public, "spec": sd, "rf": pg.rf_token(args), "names": list(feature_names(spec)),
	        "bpf": int(spec.bits_per_feature), "maps": _chain(spec)}


def _dump_in(pythonpath: str, site: str, extra: list[str]) -> dict:
	env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (site, pythonpath, os.path.dirname(__file__)) if p))
	r = subprocess.run([sys.executable, os.path.abspath(__file__), "--dump", *extra], env=env,
	                   capture_output=True, text=True, cwd="/tmp")
	if r.returncode != 0:
		raise RuntimeError(f"dump @ {pythonpath}: rc={r.returncode}\n{r.stderr[-3000:]}")
	return P.decode_last_line(r.stdout)


def _here() -> str:
	return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def test_parse_and_refusals():
	from wnn.control.rf_twin_share import RfTwinShare
	assert RfTwinShare.parse("0.5").share == (0.5, 0.5, 0.5, 0.5)
	s = RfTwinShare.parse("R=0.5,p=0.5")
	assert s.share == (1.0, 0.5, 0.5, 1.0) and s.active and s.token() == "T1R0.5P0.5Y1"
	assert s.open_neurons(64) == (64, 32, 32, 64) and s.open_neurons(66) == (66, 33, 33, 66)
	assert not RfTwinShare.parse("1").active
	for bad in ("1.5", "-0.1", "X=0.5", "R=", "R=a", "nan"):
		try:
			RfTwinShare.parse(bad)
		except ValueError:
			continue
		raise AssertionError(f"accepted {bad!r}")
	from wnn.control import phased_ga as pg
	base = shlex.split(TWTM_ARGV)
	refusals = {
		"RF off": [a for a in base] + FLAG + ["--receptive-fields", "off"],
		"no twin rows": _drop(base, "--obs-outer-twins", 1) + FLAG,
		"bad value": base + ["--rf-twin-share", "R=2"],
	}
	for what, argv in refusals.items():
		args = pg.build_arg_parser().parse_args(argv)
		args._conn_policy = "spread"
		try:
			pg._refuse_twin_share_combos(args)
		except SystemExit:
			continue
		raise AssertionError(f"--rf-twin-share accepted: {what}")
	args = pg.build_arg_parser().parse_args(base + FLAG)
	args.feature_specialisation = "on"
	try:
		pg._refuse_twin_share_combos(args)
	except SystemExit:
		pass
	else:
		raise AssertionError("--rf-twin-share accepted FSN")
	print("✓ parse / token / open counts / refusals (RF off, no twin rows, bad value, FSN)")


def _drop(argv: list[str], flag: str, nvals: int) -> list[str]:
	i = argv.index(flag)
	return argv[:i] + argv[i + 1 + nvals:]


def _bank_stats(d: dict, maps: list) -> dict:
	"""Per bank: (twin bits of the open ranks, of the closed ranks, inner bits of the closed ranks) at bank size."""
	names, bpf = d["names"], d["bpf"]
	feat = lambda b: names[(b % (len(names) * bpf)) // bpf]
	nb = len(maps) // 4
	out = {}
	for bank in range(4):
		rows = [[feat(b) for b in s] for s in maps[bank * nb:(bank + 1) * nb]]
		half = -(-nb // 2)
		tw = [sum(f.endswith("_o") for f in r) for r in rows]
		inner = [sum(f in INNER.get(bank, ()) for f in r) for r in rows]
		out[bank] = dict(n=nb, open_twin=sum(tw[:half]), closed_twin=sum(tw[half:]),
		                 closed_inner=float(np.mean(inner[half:])) if bank in INNER else None,
		                 open_inner=float(np.mean(inner[:half])) if bank in INNER else None)
	return out


def test_flag_on_closes_late_ranks():
	off, on = _dump_in(_here(), os.environ.get("CTRL150_SITE", ""), []), _dump_in(_here(), os.environ.get("CTRL150_SITE", ""), FLAG)
	assert on["args"] == off["args"] and on["spec"] == off["spec"] and on["names"] == off["names"]
	assert on["rf"] == off["rf"] + ":twin=T1R0.5P0.5Y1", on["rf"]
	init_off, init_on = off["maps"][0], on["maps"][0]
	nb = len(init_on) // 4
	for n in range(len(init_on)):
		bank, rank = n // nb, n % nb
		if bank in (0, 3) or rank < -(-nb // 2):
			assert init_on[n] == init_off[n], f"neuron {n} (bank {bank}, rank {rank}) moved at init"
	for i, maps in enumerate(on["maps"]):
		st = _bank_stats(on, maps)
		for bank in (1, 2):
			assert st[bank]["closed_twin"] == 0, f"step {i}: bank {bank} closed ranks hold {st[bank]['closed_twin']} twin bits"
			assert st[bank]["open_twin"] > 0, f"step {i}: bank {bank} open ranks lost every twin bit"
		assert len(maps) == len(off["maps"][i]) and [len(s) for s in maps] == [len(s) for s in off["maps"][i]], \
			f"step {i}: the flag changed the neuron count or a width"
	s_off, s_on = _bank_stats(off, init_off), _bank_stats(on, init_on)
	for bank in (1, 2):
		print(f"  bank {'RP'[bank - 1]} at init: closed-rank inner bits {s_off[bank]['closed_inner']:.2f} -> "
		      f"{s_on[bank]['closed_inner']:.2f} per neuron; closed twin bits {s_off[bank]['closed_twin']} -> 0; "
		      f"open twin bits {s_on[bank]['open_twin']} (= off {s_off[bank]['open_twin']})")
		assert s_on[bank]["closed_inner"] > s_off[bank]["closed_inner"]
	print(f"✓ --rf-twin-share R=0.5,P=0.5: closed ranks twin-free through init + {len(on['maps']) - 1} operators; "
	      f"open ranks and banks T/Y = the flag-off maps at init; neuron counts and widths unchanged")


def test_flag_off_is_twtm():
	base_pp, base_site = os.environ.get("CTRL150_BASE_PYTHONPATH"), os.environ.get("CTRL150_BASE_SITE")
	if not (base_pp and base_site):
		raise SystemExit("set CTRL150_BASE_PYTHONPATH (the CTRL-149 src tree) and CTRL150_BASE_SITE (the ABI-94 site)")
	old, new = _dump_in(base_pp, base_site, []), _dump_in(_here(), os.environ.get("CTRL150_SITE", ""), [])
	assert set(old) == set(new)
	for key in old:
		assert old[key] == new[key], f"flag OFF: {key} moved between the CTRL-149 tree (ABI 94) and this tree (ABI 96)"
	print(f"✓ flag OFF == TWTM across trees and wheels (ABI 94 vs 96): {len(new['args'])} parsed arguments, "
	      f"{len(new['spec'])} spec fields, rf token '{new['rf']}', and the output maps of init + "
	      f"{len(new['maps']) - 1} operators ({len(new['maps'][0])} neurons) identical")


def test_registry_and_adapter_refusal():
	from wnn.control.flow_adapter import _refuse_unbuilt_keys
	from wnn.ram.experiments.params import KNOWN_PARAMS
	key = "controller_rf_twin_share"
	assert key in KNOWN_PARAMS
	_refuse_unbuilt_keys({key: None})
	try:
		_refuse_unbuilt_keys({key: "R=0.5,P=0.5"})
	except ValueError:
		print("✓ registry knows the key; the dashboard adapter refuses it (phased_ga-only)")
		return
	raise AssertionError("the dashboard adapter must refuse controller_rf_twin_share")


if __name__ == "__main__":
	if len(sys.argv) >= 2 and sys.argv[1] == "--dump":
		import contextlib
		import io
		with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
			d = dump(sys.argv[2:])
		print(P.encode(d))
		sys.exit(0)
	test_parse_and_refusals()
	test_registry_and_adapter_refusal()
	test_flag_on_closes_late_ranks()
	test_flag_off_is_twtm()
	print("ALL CTRL-150 twin-share tests passed")
