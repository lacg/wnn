"""CTRL-170: the teacher-free HOLD gate (docs/ctrl170_teacher_free_design.md §3, replaces CTRL-147's D4 for the CTRL-170
arms; declared in docs/ctrl170_prereg.md §3). NO teacher-referenced criterion — ALL three must hold, on VAL only:

  (a) VAL mean SimpleFlight return per episode > the EMPTY controller's mean + 3 SD (EMPTY = same connections, same ladder,
      no cells, scored on the IC replicates of the VAL units; mean and SD over replicates — val_gate.py);
  (b) VAL succ >= 80 %: the fraction of VAL episodes that never lose track (succ = 1 - track-fail; lost = diverged or
      > 1 m from the hold setpoint, track_fail.rs D7);
  (c) VAL hold position error MEDIAN <= 0.5 m: the median over the VAL units of each unit's mean position error (m) —
      the statistic of the design's R2L-Q row (pos mean / median 0.55 / 0.38 m).

err / stable are REPORTED, labelled "teacher-referenced" (AttErrRef: the classical position loop's tilt with yaw pinned
to 0 — a controller that never saw the teacher and does not regulate heading cannot match it; CTRL-110 ruling §2),
and NEVER gated. Pure functions: the scoring is val_gate.py's.
"""

from __future__ import annotations

import math
import statistics

SD_K = 3.0            # (a)
SUCC_MIN = 0.80       # (b)
POS_MEDIAN_MAX = 0.5  # (c), metres


def empty_bar(empties: list) -> tuple:
	"""(mean, SD, bar = mean + SD_K * SD) of the EMPTY replicates' VAL return (sample SD)."""
	mu = sum(e["sf_return"] for e in empties) / len(empties)
	sd = math.sqrt(sum((e["sf_return"] - mu) ** 2 for e in empties) / max(len(empties) - 1, 1))
	return mu, sd, mu + SD_K * sd


def pos_median(scored: dict) -> float:
	"""The median over the VAL units of each unit's mean position error (m)."""
	return float(statistics.median(r["pos"] for r in scored["rows"]))


def verdict(trained: dict, empties: list) -> dict:
	"""The HOLD gate on a scored VAL read (val_gate.score_units) against the EMPTY replicates."""
	mu, sd, bar = empty_bar(empties)
	succ = 1.0 - float(trained["track_fail"])
	med = pos_median(trained)
	crit = dict(a=trained["sf_return"] > bar, b=succ >= SUCC_MIN, c=med <= POS_MEDIAN_MAX)
	return dict(gate="hold", empty_mean=mu, empty_sd=sd, bar=bar, succ=succ, pos_median=med, criteria=crit,
	            passed=all(crit.values()))


def line(trained: dict, v: dict) -> str:
	"""The verdict's criteria in one line, with the teacher-referenced numbers labelled and ungated."""
	c = v["criteria"]
	return (f"(a) sf_return {trained['sf_return']:.2f} > EMPTY {v['empty_mean']:.2f} + 3 SD {v['empty_sd']:.2f} = {v['bar']:.2f}: "
	        f"{c['a']} | (b) succ {100 * v['succ']:.1f}% >= {100 * SUCC_MIN:.0f}%: {c['b']} | (c) pos median "
	        f"{v['pos_median']:.3f} m <= {POS_MEDIAN_MAX} m: {c['c']} | reported, NOT gated (teacher-referenced): "
	        f"err {trained['err']:.2f} deg, stable {100 * trained['stable']:.1f}%")


__all__ = ["verdict", "line", "empty_bar", "pos_median", "SD_K", "SUCC_MIN", "POS_MEDIAN_MAX"]
