"""WNN-11 P2 (ABI 87): feature-specialised neurons + variable output width, Python side.

1. FLAG-OFF HEAD PARITY: with FSN off, every genome operator reproduces the reference
   recurrent_genome.py (read from git, $WNN11_BASE_REF, default the P1 head ecb04435) bit for bit:
   random, mutate(BITS / CONNECTIONS / MEMORY / NEURONS), crossover, crossover_average, with
   receptive fields off and on; serialize() carries no new key.
2. FSN ON end to end through the REAL builders (ControllerSpec.feature_specialisation ->
   default_controller_arch_config -> FsnRuntime -> ram_controller FsnBank / arch_fsn_*):
   widths in [min, max], padded stride rows, the wheel's WnnController derives the same widths,
   mutation / crossover stay valid, cells follow per-neuron widths, (de)serialisation and old
   checkpoints (no stride key) load as uniform, the runtime pickles.
3. MCU EXPORTER round trip: a variable-width genome exports per-neuron widths + a wnn_width table,
   every key fits its neuron's 2^width; a uniform genome's header and h743 entry are unchanged.

Run: PYTHONPATH=src/wnn:scripts python tests/controller_wnn11_fsn.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import pickle
import subprocess
import sys
import tempfile
from dataclasses import replace

import numpy as np

import wnn.control.recurrent_genome as new_rg
from wnn.control import _accel as ra
from wnn.control.arch_strategy import _filter_inherited_cells, arch_shape_from_spec, default_controller_arch_config
from wnn.control.evaluator import ControllerSpec
from wnn.control.feature_layout import BANK_FAMILIES, feature_layout
from wnn.control.fsn_settings import FsnSettings
from wnn.ram.strategies.optimization_dimension import OptimizationDimension as Dim

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_REF = os.environ.get("WNN11_BASE_REF", "ecb04435")
SHAPE = dict(prefix_factor=1, state_input_space=704, output_input_space=176, output_quantum=8)
DIMS = (Dim.BITS, Dim.CONNECTIONS, Dim.MEMORY, Dim.NEURONS)


def _load_base():
	src = subprocess.run(["git", "-C", REPO, "show", f"{BASE_REF}:src/wnn/control/recurrent_genome.py"],
	                     check=True, capture_output=True, text=True).stdout
	path = os.path.join(tempfile.mkdtemp(), "rg_wnn11_base.py")
	with open(path, "w") as f:
		f.write(src)
	spec = importlib.util.spec_from_file_location("rg_wnn11_base", path)
	mod = importlib.util.module_from_spec(spec)
	sys.modules["rg_wnn11_base"] = mod
	spec.loader.exec_module(mod)
	return mod


# ---- 1. flag-off head parity --------------------------------------------------

def _rf_kw(on: bool) -> dict:
	if not on:
		return {}
	masks = tuple(int(f) for f in (8, 1, 2, 4) * 4) + (15,)   # 17 features x bpf 8 = 136 < 176
	return dict(receptive_fields="axis", rf_cross=0.2, rf_bank_masks=tuple(int(f) for f in BANK_FAMILIES),
	            rf_feature_masks=masks + (0,) * (22 - len(masks)), bits_per_feature=8)


def _pair(old_rg, seed: int, rf: bool):
	out = []
	for rg in (old_rg, new_rg):
		cfg = rg.RecurrentArchConfig(output_block_delta=0, memory_mode="BINARY", **_rf_kw(rf))
		g = rg.RecurrentArchGenome.random(rg.RecurrentArchShape(**SHAPE), 0, 256, 0, 24,
		                                  np.random.default_rng(seed), config=cfg)
		r = np.random.default_rng(seed + 1)
		ou = sorted({(int(n), int(a)) for n, a in zip(r.integers(0, 256, 300), r.integers(0, 1 << 24, 300))})
		g.cells = rg.MemoryPayload([], ou, [], [int(v) for v in r.integers(0, 2, len(ou))])
		out.append((g, cfg))
	return out


def test_flag_off_head_parity():
	old_rg = _load_base()
	for rf in (False, True):
		for seed in range(5):
			(go, co), (gn, cn) = _pair(old_rg, seed, rf)
			assert go.fingerprint() == gn.fingerprint(), f"random (rf={rf}) moved"
			assert go.serialize() == gn.serialize(), "serialize() gained a key with FSN off"
			for dim in DIMS:
				mo = go.mutate(dim, 0.5, co, np.random.default_rng(seed + 10))
				mn = gn.mutate(dim, 0.5, cn, np.random.default_rng(seed + 10))
				assert mo.fingerprint() == mn.fingerprint(), f"mutate {dim.name} (rf={rf}) moved"
			(bo, _), (bn, _) = _pair(old_rg, seed + 50, rf)
			xo = old_rg.RecurrentArchGenome.crossover(go, bo, np.random.default_rng(seed), co)
			xn = new_rg.RecurrentArchGenome.crossover(gn, bn, np.random.default_rng(seed), cn)
			assert (xo.output_sampled, xo.state_sampled) == (xn.output_sampled, xn.state_sampled), f"crossover (rf={rf}) moved"
			assert xo.to_connections() == xn.to_connections()
			# crossover_average on two sn = 0 parents is a DELIBERATE change at the WNN-11 merge: the
			# reference grafted a 1-neuron state layer (max(1, ..)); the child now stays single-layer.
			# Reached only via ControllerMixedGAStrategy, which no live entry point builds.
			xn = new_rg.RecurrentArchGenome.crossover_average(gn, bn, np.random.default_rng(seed), cn)
			xn.assert_valid()
			assert xn.state_neurons == 0 and xn.output_neurons == gn.output_neurons
	print("✓ FSN off: random / mutate x4 / crossover / serialize bit-identical to", BASE_REF,
	      "(rf off and on); crossover_average keeps sn = 0")


# ---- 2. FSN on through the real builders ---------------------------------------

def _spec(fsn: "FsnSettings | None", rf: str = "off") -> ControllerSpec:
	s = ControllerSpec(num_motors=4, levels_per_motor=8, bits_per_feature=10, input_window_k=1,
	                   state_neurons=0, state_bits_per_neuron=0, output_bits_per_neuron=16,
	                   memory_mode="BINARY", receptive_fields=rf, ctbr=None)
	return replace(s, feature_specialisation=fsn)


def _quanta_file(spec: ControllerSpec) -> str:
	"""Four banks; bank 0 magnifies gyro_z (q 5) and merges acc_x+acc_y into one unit with a
	sign-symmetric centre; every other feature is its own unit at quantum 2."""
	names = [d.name for d in feature_layout(spec)]
	assert {"gyro_z", "acc_x", "acc_y"} <= set(names), names
	t = {"name": "T", "units": [
		{"name": "gyro_z", "rows": [["gyro_z", "all"]], "quantum": 5},
		{"name": "acc_xy", "rows": [["acc_x", "all"], ["acc_y", "all"]], "quantum": 4, "mirror_centre": 10}]}
	banks = [t] + [{"name": n, "exclude": ["tgt_y"]} for n in ("p", "q", "r")]
	path = os.path.join(tempfile.mkdtemp(), "quanta.json")
	with open(path, "w") as f:
		json.dump({"version": 1, "default_quantum": 2, "banks": banks}, f)
	return path


def _fsn_spec(rf: str = "off", min_bits: int = 16) -> ControllerSpec:
	probe = _spec(None, rf)
	return _spec(FsnSettings(min_bits=min_bits, max_bits=28, quanta_file=_quanta_file(probe)), rf)


def _fresh(spec: ControllerSpec, seed: int):
	cfg = default_controller_arch_config(spec)
	shape = arch_shape_from_spec(spec)
	g = new_rg.RecurrentArchGenome.random(shape, 0, 32, 0, 16, np.random.default_rng(seed), config=cfg)
	return g, cfg


def _check_layout(g) -> None:
	g.assert_valid()
	assert g.variable_width and g.output_suffix_stride == 28
	p = g.forced_prefix   # sn = 0 parents breed sn = 0 (crossover_average fixed at the WNN-11 merge): p = 0
	assert all(16 <= w - p <= 28 for w in g.output_widths), g.output_widths
	_, oc = g.to_connections()
	b = g.output_bits_per_neuron
	assert b == p + 28 and len(oc) == g.output_neurons * b
	rows = [oc[i * b:(i + 1) * b] for i in range(g.output_neurons)]
	for row, w in zip(rows, g.output_widths):
		assert row[:b - w] == [-1] * (b - w) and min(row[b - w:]) >= 0, row


def test_fsn_random_and_wheel_widths():
	spec = _fsn_spec()
	g, _ = _fresh(spec, 1)
	_check_layout(g)
	assert len(set(g.output_widths)) > 1, "FSN must vary the width"
	from wnn.control.evaluator import build_controller, controller_genome_from_arch
	c = build_controller(controller_genome_from_arch(g, spec, [0.0] * (spec.num_features() * 10)))
	assert isinstance(c, ra.WnnController) and list(c.output_widths) == g.output_widths, "the wheel derives the genome's widths"
	print(f"✓ FSN random: widths {min(g.output_widths)}..{max(g.output_widths)} in [16, 28], padded rows, wheel agrees")


def test_fsn_operators_stay_valid():
	spec = _fsn_spec()
	g, cfg = _fresh(spec, 2)
	h, _ = _fresh(spec, 3)
	r = np.random.default_rng(9)
	ou = sorted({(int(n), int(a)) for n, a in zip(r.integers(0, 32, 400), r.integers(0, 1 << 16, 400))})
	g.cells = new_rg.MemoryPayload([], ou, [], [1] * len(ou))
	for dim in DIMS[:2]:
		m = g.mutate(dim, 0.5, cfg, np.random.default_rng(4))
		_check_layout(m)
		moved = [i for i in range(32) if m.output_sampled[i] != g.output_sampled[i]]
		assert moved, f"{dim.name}: nothing moved"
		kept = {int(n) for n, _ in m.cells.output_universe}
		assert not kept & set(moved), f"{dim.name}: a moved neuron kept its cells"
	for op in ("crossover", "crossover_average"):
		_check_layout(getattr(new_rg.RecurrentArchGenome, op)(g, h, np.random.default_rng(5), cfg))
	print("✓ FSN mutate(BITS/CONNECTIONS) / crossover / crossover_average valid; moved neurons drop cells")


def test_fsn_cells_follow_per_neuron_width():
	spec = _fsn_spec()
	g, _ = _fresh(spec, 6)
	w0 = g.output_widths[0]
	g.cells = new_rg.MemoryPayload([], [(0, (1 << w0) - 1), (0, 1 << w0)], [], [1, 1])
	try:
		g.assert_valid()
		raise AssertionError("a cell above its neuron's width must be refused")
	except AssertionError as e:
		assert "exceeds" in str(e), e
	kept = _filter_inherited_cells(g, g, changed_state=set(), changed_output=set())
	assert [int(a) for _, a in kept.output_universe] == [(1 << w0) - 1]
	print("✓ cells are bounded by their OWN neuron's 2^width (validate + Lamarckian filter)")


def test_fsn_serialisation_and_back_compat():
	spec = _fsn_spec()
	g, cfg = _fresh(spec, 7)
	d = g.serialize()
	assert d["output_suffix_stride"] == 28
	back = new_rg.RecurrentArchGenome.deserialize(json.loads(json.dumps(d)))
	assert back.fingerprint() == g.fingerprint() and back.to_connections() == g.to_connections()
	old = dict(d)
	old.pop("output_suffix_stride")
	old["output_sampled"] = [s[:16] + [0] * max(0, 16 - len(s)) for s in old["output_sampled"]]
	legacy = new_rg.RecurrentArchGenome.deserialize(old)
	assert legacy.output_suffix_stride == 0 and not legacy.variable_width, "an ABI-86 checkpoint loads uniform"
	again = pickle.loads(pickle.dumps(cfg.fsn))
	assert again.stride == cfg.fsn.stride and len(again.banks) == 4
	print("✓ (de)serialisation round trip; pre-ABI-87 genomes load as uniform width; the runtime pickles")


def test_fsn_with_receptive_fields_respects_family_budget():
	# The base layout's yaw family is one feature (10 bits): a floor of 8 keeps every bank's
	# home able to hold a specialist (a 16-bit floor is refused loudly, FsnSettings.check_allowed).
	spec = _fsn_spec(rf="axis", min_bits=8)
	g, cfg = _fresh(spec, 8)
	g.assert_valid()
	fam = [int(d.family) for d in feature_layout(spec)]
	per = g.output_neurons // 4
	budget = cfg.fsn.cross_budget
	for j, s in enumerate(g.output_sampled):
		bank = int(BANK_FAMILIES[j // per])
		cross = sum(1 for b in s if not fam[b // 10] & bank)
		assert cross <= budget, f"neuron {j}: {cross} cross bits > budget {budget}"
	print(f"✓ FSN + receptive fields: every neuron inside its bank family + cross budget {budget} bits")


# ---- 3. MCU exporter round trip ------------------------------------------------

def test_exporter_round_trip():
	import export_controller_c as exp
	from count_true_keys import entry_from_onset
	spec = _fsn_spec()
	g, _ = _fresh(spec, 10)
	r = np.random.default_rng(11)
	ou = sorted({(n, int(r.integers(0, 1 << w))) for n, w in enumerate(g.output_widths) for _ in range(20)})
	g.cells = new_rg.MemoryPayload([], ou, [], [1] * len(ou))
	o = exp.true_onset_genome(g, spec)
	assert o["widths"] == g.output_widths and exp.variable_width(o)
	text = exp.render_header(o, "test", None)
	assert "#define WNN_VARIABLE_WIDTH 1" in text and "wnn_width[" in text and "typedef int16_t wnn_conn_t;" in text
	e = entry_from_onset(o, os.path.join(REPO, "x"))
	assert e["width_max"] <= 28 and e["bytes_uint32"] == len(o["keys"]) * 4 + 2 * len(o["conn"]) + o["neurons"]
	# Uniform: no width table, the historical h743 columns.
	u = dict(o, widths=[o["bits"]] * o["neurons"], conn=[max(0, c) for c in o["conn"]])
	assert "WNN_VARIABLE_WIDTH" not in exp.render_header(u, "test", None)
	eu = entry_from_onset(u, os.path.join(REPO, "x"))
	assert "width_mean" not in eu and eu["bytes_uint32"] == len(u["keys"]) * 4 + len(u["conn"])
	print(f"✓ exporter: {len(o['keys'])} keys fit their widths, wnn_width table + int16 pads; uniform header unchanged")


if __name__ == "__main__":
	test_flag_off_head_parity()
	test_fsn_random_and_wheel_widths()
	test_fsn_operators_stay_valid()
	test_fsn_cells_follow_per_neuron_width()
	test_fsn_serialisation_and_back_compat()
	test_fsn_with_receptive_fields_respects_family_budget()
	test_exporter_round_trip()
	print("\nAll WNN-11 P2 Python tests passed.")
