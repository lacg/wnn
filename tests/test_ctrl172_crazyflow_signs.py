"""CTRL-172: static frame and sign tests of the Crazyflow bridge against Crazyflow ITSELF (docs/ctrl172_cross_sim_check.md
§6 item 4): a pure roll, pitch or yaw '+' command, remixed and sent as rpm = pwm·rpm_max, must produce a body angular
acceleration of the SAME sign as our model on that axis, of comparable magnitude, and no cross-axis leak; the hover
command must not rotate the body. Uses their own dynamics function on their nominal cf21B_500 parameters.

  PYTHONPATH=src /Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv-crazyflow/bin/python -m pytest tests/test_ctrl172_crazyflow_signs.py
"""
import numpy as np
import pytest

rc = pytest.importorskip("ram_controller")
pytest.importorskip("crazyflow")
if rc.ABI_VERSION < 109:
	pytest.skip("ram_controller ABI < 109 (no PlusToXRemix)", allow_module_level=True)

from crazyflow.dynamics import Dynamics  # noqa: E402
from crazyflow.dynamics.first_principles import dynamics as fp_dynamics  # noqa: E402
from crazyflow.sim.data import SimParams  # noqa: E402
from crazyflow.sim.sim import rotor_vel_limits  # noqa: E402

K, L, KD = 0.2, 0.07071067811865477, 0.00569278844371417   # cf21_brushless (wnn/control/airframe.py)
HOVER = 0.694
DP = 0.03


def their_ang_acc(pwm_plus):
	"""Their body angular acceleration at rest (identity attitude, zero rates, rotors AT the command)."""
	import jax
	p = SimParams.create(Dynamics.first_principles, "cf21B_500", jax.devices("cpu")[0])
	remix = rc.PlusToXRemix(K, L, KD, float(np.asarray(p.L).ravel()[0]))
	rpm = np.asarray(remix.remix(np.asarray(pwm_plus, dtype=np.float32)), dtype=np.float64) * rotor_vel_limits(Dynamics.first_principles, "cf21B_500")[1]
	z3, q = np.zeros((1, 3)), np.array([[0.0, 0.0, 0.0, 1.0]])
	_, _, _, ang_acc, _ = fp_dynamics(pos=z3, quat=q, vel=z3, ang_vel=z3, cmd=rpm[None, :], rotor_vel=rpm[None, :], **p.__dict__)
	return np.asarray(ang_acc).ravel(), np.diag(np.asarray(p.J))


def our_torque(pwm):
	t = K * np.asarray(pwm) ** 2
	return np.array([L * (t[3] - t[1]), L * (t[2] - t[0]), KD * (t[0] - t[1] + t[2] - t[3])])


AXES = {0: [HOVER, HOVER - DP, HOVER, HOVER + DP],   # roll +: left up, right down
        1: [HOVER - DP, HOVER, HOVER + DP, HOVER],   # pitch +: rear up, front down
        2: [HOVER + DP, HOVER - DP, HOVER + DP, HOVER - DP]}   # yaw +: front/rear up


def test_hover_does_not_rotate():
	acc, _ = their_ang_acc([HOVER] * 4)
	assert np.abs(acc).max() < 1e-3, acc


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_pure_axis_sign_and_magnitude(axis):
	acc, J = their_ang_acc(AXES[axis])
	tau_theirs = acc * J
	tau_ours = our_torque(AXES[axis])
	assert np.sign(tau_theirs[axis]) == np.sign(tau_ours[axis]) == 1.0, (axis, tau_theirs, tau_ours)
	ratio = tau_theirs[axis] / tau_ours[axis]
	# Their thrust curve (D5: rpm ∝ pwm, curve untouched) and torque curve differ from our k·pwm² by a few-%-level
	# factor at hover; anything outside [0.7, 1.4] is a frame or units error, not a model difference.
	assert 0.7 < ratio < 1.4, (axis, ratio, tau_theirs, tau_ours)
	off = [a for a in range(3) if a != axis]
	assert np.abs(tau_theirs[off]).max() < 0.05 * abs(tau_theirs[axis]), (axis, tau_theirs)
