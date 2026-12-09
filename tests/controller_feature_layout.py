"""Rust <-> Python parity of the controller's input-feature table (CTRL-45).

feature_layout.py is the ONE Python name/family table; Rust
WnnController::compute_features is the ORDER authority. This holds them equal:

  1. COUNT — every combination of the 14 motor-level obs flags, plus the CTRL-38
     cascade blocks: WnnController.num_features() == len(feature_layout(spec)).
  2. POSITION — with every block on, one step on sentinel inputs, and the value
     read back from get_last_feature_vector() at the index the layout names must
     be the sentinel (base sensors, per-axis errors and integrals, the yaw anchor,
     the vertical and horizontal channels). The blocks whose first-step value is
     not a sentinel (obs_pwm, L1 d-hat, the cascade blocks) sit between / after
     pinned blocks, so their positions and sizes are pinned by the neighbours and
     the total count.

Run: PYTHONPATH=src python tests/controller_feature_layout.py
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np

from wnn.control.evaluator import (
	ControllerSpec, arch_shape_from_spec, build_controller, controller_genome_from_arch, ctbr_spec_dict,
)
from wnn.control.feature_layout import feature_layout, feature_names
from wnn.control.recurrent_genome import RecurrentArchGenome

FLAGS = ("obs_tilt_p", "obs_tilt_i", "obs_peraxis_p", "obs_peraxis_i", "obs_peraxis_yaw",
         "obs_pwm", "obs_yaw_err", "obs_yaw_err_i", "dhat", "obs_collective_cmd",
         "obs_alt_err", "obs_vz", "obs_pos_err_xy", "obs_vel_xy")
DHAT_B = (40.0, 40.0, 10.0)
TARGET = (0.31, 0.47, 0.59)
VERT = (0.71, 0.83, 0.97)
HORIZ = (1.13, 1.27, 1.39, 1.51)


def _spec(on: dict, ctbr: "dict | None" = None, lead: "float | None" = None, track: tuple = (False, False)) -> ControllerSpec:
	kw = {f: bool(on.get(f, False)) for f in FLAGS if f != "dhat"}
	return ControllerSpec(num_motors=4, levels_per_motor=2, bits_per_feature=2, input_window_k=1,
	                      state_neurons=0, state_bits_per_neuron=0, output_bits_per_neuron=4,
	                      dhat_b=DHAT_B if on.get("dhat") else None, ctbr=ctbr, obs_yaw_lead=lead,
	                      obs_vel_err_xy=track[0], obs_acc_ref_xy=track[1], **kw)


def _controller(spec: ControllerSpec):
	g = RecurrentArchGenome.random(arch_shape_from_spec(spec), 0, 8, 0, 4, np.random.default_rng(0))
	th = list(np.linspace(-1.0, 1.0, spec.num_features() * spec.bits_per_feature))
	return build_controller(controller_genome_from_arch(g, spec, th))


def _cascade_dicts() -> list[dict]:
	from wnn.control.phased_ga import build_arg_parser, episode_config_from_args
	ec = episode_config_from_args(build_arg_parser().parse_args(
		["--airframe", "cf21_brushless", "--translation", "--output-mode", "ctbr",
		 "--imu-inclinometer", "--no-rotor-drag"]))
	base = [ctbr_spec_dict(ec, obs_rate_i=r, obs_cascade_dhat=d, obs_cascade_dhat_residual=x)
	        for r, d, x in itertools.product((False, True), repeat=3)]
	# ABI 62 (CTRL-69): rate-I axis subsets x the rate-error block on its subsets.
	rl = [ctbr_spec_dict(ec, obs_rate_i=ri != 0, obs_rate_i_axes=ri or 7, obs_rate_err_tau=0.05 if re else None,
	                     obs_rate_err_axes=re or 7, obs_cascade_dhat_residual=x)
	      for ri, re, x in itertools.product((0, 4, 3, 7), (0, 3, 4, 7), (False, True))]
	return base + rl


def test_count_every_flag_combination():
	n = 0
	for bits in itertools.product((False, True), repeat=len(FLAGS)):
		spec = _spec(dict(zip(FLAGS, bits)))
		assert _controller(spec).num_features() == len(feature_layout(spec)), dict(zip(FLAGS, bits))
		n += 1
	for ctbr in _cascade_dicts():
		spec = _spec(dict(obs_peraxis_p=True, obs_vel_xy=True), ctbr=ctbr)
		assert _controller(spec).num_features() == len(feature_layout(spec)), ctbr
	print(f"✓ feature count: {n} motor-level combinations + {len(_cascade_dicts())} cascade variants (rate-I "
	      f"axes, rate error axes, d-hat, residual) agree with Rust")


def _expected(spec: ControllerSpec) -> dict[str, float]:
	"""First-step value of every SENTINEL-pinned feature (level accel, zero gyro-z)."""
	r, p, y = TARGET
	exp = {"gyro_x": 0.011, "gyro_y": 0.022, "gyro_z": 0.0, "acc_x": 0.0, "acc_y": 0.0,
	       "acc_z": 9.81, "tgt_r": r, "tgt_p": p, "tgt_y": y, "tilt": 0.0, "tilt_i": 0.0,
	       "roll_err": r, "pitch_err": p, "yaw_err_pa": y, "yaw_err": y,
	       "yaw_lead": y,   # CTRL-80: yaw_err - tau * gyro_z, and the sentinel step has gyro_z = 0
	       "coll_cmd": VERT[0], "alt_err": VERT[1], "vz": VERT[2],
	       "e_x": HORIZ[0], "e_y": HORIZ[1], "v_x": HORIZ[2], "v_y": HORIZ[3]}
	s = spec.integral_scale
	exp.update({"roll_i": r * s, "pitch_i": p * s, "yaw_i_pa": y * s, "yaw_err_i": y * s})
	return exp


def _assert_positions(spec: ControllerSpec) -> int:
	c = _controller(spec)
	c.reset()
	c.set_vertical_obs(*VERT)
	c.set_horizontal_obs(*HORIZ)
	c.step([0.011, 0.022, 0.0], [0.0, 0.0, 9.81], list(TARGET))
	vec = [float(v) for v in c.get_last_feature_vector()]
	names = feature_names(spec)
	assert len(vec) == len(names), (len(vec), len(names))
	exp = _expected(spec)
	pinned = [(i, n) for i, n in enumerate(names) if n in exp]
	for i, n in pinned:
		assert abs(vec[i] - exp[n]) < 1e-5, f"{n} expected at index {i} = {exp[n]}, Rust has {vec[i]}"
	return len(pinned)


def test_positions_with_every_block_on():
	every = {f: True for f in FLAGS}
	k = _assert_positions(_spec(every))
	k2 = _assert_positions(_spec({**every, "obs_peraxis_yaw": False}))
	for ctbr in _cascade_dicts()[1:]:
		_assert_positions(_spec({**every, "obs_pwm": False, "dhat": False}, ctbr=ctbr))
	print(f"✓ feature positions: {k} / {k2} sentinel-pinned features at the layout's indices "
	      f"(all blocks on; yaw-dropped per-axis; + cascade tails)")


LEAD_TAU = 0.1


def test_yaw_lead_slot_count_and_value():
	"""CTRL-80 (ABI 64): the yaw lead is ONE feature directly after the yaw-anchor pair in
	every flag combination that carries obs_yaw_err; every later block keeps its sentinel
	(so the rows the wheel lifts out of the MIDDLE of the ladder are the layout's); its
	value is yaw_err - tau * gyro_z in f32."""
	n = 0
	for bits in itertools.product((False, True), repeat=len(FLAGS)):
		on = dict(zip(FLAGS, bits))
		if not on["obs_yaw_err"]:
			continue
		spec = _spec(on, lead=LEAD_TAU)
		names = feature_names(spec)
		assert names.index("yaw_lead") == names.index("yaw_err") + 1 + on["obs_yaw_err_i"], names
		assert _controller(spec).num_features() == len(names) == len(feature_names(_spec(on))) + 1, on
		n += 1
	every = {f: True for f in FLAGS}
	k = _assert_positions(_spec(every, lead=LEAD_TAU))
	for ctbr in _cascade_dicts()[1:]:
		_assert_positions(_spec({**every, "obs_pwm": False, "dhat": False}, ctbr=ctbr, lead=LEAD_TAU))
	spec = _spec(every, lead=LEAD_TAU)
	c, names = _controller(spec), feature_names(spec)
	assert abs(c.obs_yaw_lead - LEAD_TAU) < 1e-7 and _controller(_spec(every)).obs_yaw_lead is None
	c.reset()
	for t in range(20):
		gz = 0.3 * np.sin(0.4 * t) + 0.05
		c.step([0.011, 0.022, float(gz)], [0.0, 0.0, 9.81], list(TARGET))
		vec = np.array(c.get_last_feature_vector(), dtype=np.float32)
		want = vec[names.index("yaw_err")] - np.float32(LEAD_TAU) * np.float32(gz)
		assert vec[names.index("yaw_lead")] == np.float32(want), (t, vec[names.index("yaw_lead")], want)
	try:
		_controller(_spec({"obs_peraxis_p": True}, lead=LEAD_TAU))
	except ValueError as e:
		assert "obs_yaw_err" in str(e), e
	else:
		raise AssertionError("obs_yaw_lead without obs_yaw_err was not refused by the wheel")
	print(f"✓ yaw lead (ABI 64): slot + count over {n} flag combinations, {k} sentinels with every block on "
	      f"(+ cascade tails), value == yaw_err - tau*gyro_z, refused without obs_yaw_err")


REF = (2.11, 2.23, 2.37, 2.41)   # CTRL-101 sentinels: [ev_x, ev_y, ar_x, ar_y]
TRACKS = ((True, False), (False, True), (True, True))


def test_track_rows_count_and_position():
	"""CTRL-101 (ABI 78): the tracking rows are the layout's VERY tail — after the cascade
	blocks and every other block — in every flag combination that carries the horizontal
	channel (COUNT) and at the indices feature_layout names (POSITION: sentinels handed
	through set_reference_obs); refused by the wheel without e_x / v_x."""
	n = 0
	hz = [f for f in FLAGS if f not in ("obs_pos_err_xy", "obs_vel_xy")]
	for bits in itertools.product((False, True), repeat=len(hz)):
		on = {**dict(zip(hz, bits)), "obs_pos_err_xy": True, "obs_vel_xy": True}
		base = len(feature_names(_spec(on)))
		for tr in TRACKS:
			spec = _spec(on, track=tr)
			names = feature_names(spec)
			k = 2 * sum(tr)
			assert _controller(spec).num_features() == len(names) == base + k, (on, tr)
			assert names[base:] == (["ev_x", "ev_y"] * tr[0] + ["ar_x", "ar_y"] * tr[1]), names[base:]
			n += 1
	every = {f: True for f in FLAGS}
	for ctbr in [None] + _cascade_dicts()[1:]:
		on = every if ctbr is None else {**every, "obs_pwm": False, "dhat": False}
		for tr in TRACKS:
			spec = _spec(on, ctbr=ctbr, track=tr)
			assert _controller(spec).num_features() == len(feature_names(spec)), (ctbr, tr)
			_assert_track_positions(spec)
	for bad in ({"obs_peraxis_p": True}, {"obs_pos_err_xy": True}, {"obs_vel_xy": True}):
		try:
			_controller(_spec(bad, track=(True, True)))
		except ValueError as e:
			assert "obs_pos_err_xy" in str(e), e
		else:
			raise AssertionError(f"tracking rows without the horizontal channel accepted: {bad}")
	c = _controller(_spec(every, track=(True, True)))
	assert c.obs_vel_err_xy and c.obs_acc_ref_xy and not _controller(_spec(every)).obs_vel_err_xy
	print(f"✓ tracking rows (ABI 78): tail slot + count over {n} combinations, sentinel positions with every "
	      f"block on (+ cascade tails), refused without the horizontal channel")


def _assert_track_positions(spec: ControllerSpec) -> None:
	c = _controller(spec)
	c.reset()
	c.set_vertical_obs(*VERT)
	c.set_horizontal_obs(*HORIZ)
	c.set_reference_obs(list(REF))
	c.step([0.011, 0.022, 0.0], [0.0, 0.0, 9.81], list(TARGET))
	vec = [float(v) for v in c.get_last_feature_vector()]
	names = feature_names(spec)
	exp = {**_expected(spec), "ev_x": REF[0], "ev_y": REF[1], "ar_x": REF[2], "ar_y": REF[3]}
	for i, nm in enumerate(names):
		if nm in exp:
			assert abs(vec[i] - exp[nm]) < 1e-5, f"{nm} expected at index {i} = {exp[nm]}, Rust has {vec[i]}"
	assert sum(nm in ("ev_x", "ev_y", "ar_x", "ar_y") for nm in names) == 2 * (spec.obs_vel_err_xy + spec.obs_acc_ref_xy)


XT_LEAK = 0.9
XT_TWINS = "gyro=0.8:4.5,att=0.15:0.65,atti=11:60,acc=0.67:1.7,vz=0.11:0.7"
XT_ACCZ = "6.91:9.56:10.81:14.71"   # CTRL-144 arm A: the g-centred acc_z twin (no ABI change)
XT_COMBOS = ((XT_LEAK, None, None), (None, XT_TWINS, None), (XT_LEAK, XT_TWINS, None),
             (None, None, XT_ACCZ), (None, XT_TWINS, XT_ACCZ), (XT_LEAK, XT_TWINS, XT_ACCZ))


def test_tail_extra_rows_count_position_and_value():
	"""CTRL-131/132 (ABI 86): the extra rows sit AFTER the tracking rows — [e_x_i, e_y_i] then the
	outer twins, then (CTRL-144) the acc_z twin — in every tracking combination (COUNT), and on the
	sentinel step the integral is (1 - leak) * e (I starts at 0) and each twin is its source's value
	(POSITION + VALUE). The wheel refuses the block without the tracking rows."""
	every = {f: True for f in FLAGS}
	n = 0
	for tr in TRACKS:
		if not any(tr):
			continue
		for posi, twins, accz in XT_COMBOS:
			spec = replace(_spec(every, track=tr), obs_pos_err_xy_i=posi, obs_outer_twins=twins, obs_accz_twin=accz)
			names = feature_names(spec)
			base = len(feature_names(_spec(every, track=tr)))
			assert _controller(spec).num_features() == len(names), (tr, posi, twins, accz)
			assert (names[-1] == "acc_z_o") == (accz is not None), names[base:]
			_assert_tail_extra_values(spec, names, base)
			n += 1
	try:
		_controller(replace(_spec(every), obs_pos_err_xy_i=XT_LEAK))
	except ValueError as e:
		assert "tracking rows" in str(e), e
	else:
		raise AssertionError("extra tail rows without the tracking rows accepted")
	print(f"✓ extra tail rows (ABI 86): {n} combinations — slot after the tracking rows, integral and twin values "
	      f"(+ the CTRL-144 acc_z twin)")


def _assert_tail_extra_values(spec: ControllerSpec, names: list, base: int) -> None:
	c = _controller(spec)
	c.reset()
	c.set_vertical_obs(*VERT)
	c.set_horizontal_obs(*HORIZ)
	c.set_reference_obs(list(REF))
	c.step([0.011, 0.022, 0.0], [0.0, 0.0, 9.81], list(TARGET))
	vec = [float(v) for v in c.get_last_feature_vector()]
	tail = names[base:]
	for i, nm in enumerate(tail, start=base):
		if nm in ("e_x_i", "e_y_i"):
			e = HORIZ[0] if nm == "e_x_i" else HORIZ[1]
			want = (1.0 - XT_LEAK) * e
		else:
			want = vec[names.index(nm[:-len("_o")])]
		assert abs(vec[i] - want) < 1e-5, f"{nm} at {i}: expected {want}, Rust has {vec[i]}"


def test_recipe_family_sizes():
	"""The CTRL-37/38 posx2 recipe layout (22 features) has the design's family sizes."""
	from wnn.control.feature_layout import BANK_FAMILIES
	spec = _spec(dict(obs_peraxis_p=True, obs_peraxis_i=True, obs_yaw_err=True, obs_yaw_err_i=True,
	                  obs_collective_cmd=True, obs_alt_err=True, obs_vz=True,
	                  obs_pos_err_xy=True, obs_vel_xy=True))
	layout = feature_layout(spec)
	sizes = [sum(1 for d in layout if d.family & f) for f in BANK_FAMILIES]
	assert (len(layout), sizes) == (22, [4, 7, 7, 4]), (len(layout), sizes)
	print("✓ recipe: 22 features, T/R/P/Y families 4/7/7/4")


if __name__ == "__main__":
	test_recipe_family_sizes()
	test_positions_with_every_block_on()
	test_count_every_flag_combination()
	test_yaw_lead_slot_count_and_value()
	test_track_rows_count_and_position()
	test_tail_extra_rows_count_position_and_value()
	print("\nAll feature-layout parity tests passed.")
