"""CTRL-172 P3 crash taxonomy, FIXED before any X1 data (docs/ctrl172_prereg.md §5 P3).

An episode CRASHED when it ended before its horizon: rows < steps (the scorer's instability break, `diverged`, or the
D7 tracking loss that ends a tracking episode). A crash is classed ONCE, from the truth state handed to the stack at the
act that ended it (the terminal state), in this precedence order:

  nonfinite   any non-finite value in the terminal state (a NaN / overflow in the plant)
  alt_up      z − z_target > +ALT_M (altitude runaway upward)
  alt_down    z − z_target < −ALT_M (altitude runaway toward the ground)
  attitude    tilt ≥ TILT_DEG (the body z axis at or below the horizon)
  other       every other crash (horizontal drift, an attitude excursion below TILT_DEG that broke the episode, ...)

Episodes that reach the horizon are `none`, whatever their success (a 1 m loss on hold is a success column, not a crash).
Measurement only: it classifies outcomes the Rust stack already decided; it never decides one.
"""
import numpy as np

CLASSES = ("none", "nonfinite", "alt_up", "alt_down", "attitude", "other")
ALT_M = 1.0
TILT_DEG = 90.0
# episode_scores layout (trace_score.rs): [episode, mean_err, steady, pos, hold_pos, stable, diverged, rows]
S_ROWS = 7


def tilt_deg(q_wxyz):
	"""Angle between the body z axis and world z (deg), from our wxyz quaternion."""
	qx, qy = q_wxyz[..., 1], q_wxyz[..., 2]
	c = np.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)
	return np.degrees(np.arccos(c))


def classify(scores, terminal, target_z: float, steps: int):
	"""One class name per episode. scores: (n, 8) episode_scores; terminal: (n, TRUTH_LEN) terminal truth."""
	out = []
	for s, x in zip(scores, terminal):
		if int(s[S_ROWS]) >= steps:
			out.append("none")
		elif not np.isfinite(x).all():
			out.append("nonfinite")
		elif x[9] - target_z > ALT_M:
			out.append("alt_up")
		elif x[9] - target_z < -ALT_M:
			out.append("alt_down")
		elif tilt_deg(x[0:4]) >= TILT_DEG:
			out.append("attitude")
		else:
			out.append("other")
	return out
