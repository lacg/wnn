"""Stage-select HOLD term (`--select-hold wobble`, CTRL-151 A3, controller ABI 98).

WHY. Stage-select ranks the union of every stage's top-K on the VAL units' figure-8 TRACKING read only
(fit + --select-tail p99). A genome that tracks well but limit-cycles in hover is invisible there. The
hold attitude gap diagnosis (docs/ctrl_hold_attitude_gap_twtm.md) found TWTM's hold steady gap to MPCOF
is ~86 % a 1.5-3 Hz roll limit cycle: the 1-10 Hz steady tilt term is 1.14 deg vs 0.10. CTRL-127 lever 4
(never flown): let the selector see it.

WHAT. `--select-hold wobble`: every VAL unit (the same --val-units draw, the same unit seed = the same
initial conditions and weather as its tracking read) also flies the HOLD read (the run's episode config
with no eval figure: the zero reference table, TrackConfig.report; at the 10 s all-in horizon). The Rust scorer (CPU or Metal,
`tilt_wobble_out`, controller/tilt_wobble.rs) returns each episode's 1-10 Hz steady tilt wobble — the
diagnosis' `dtilt_mid_win`, computed in Rust. Per candidate, over ALL its pooled VAL hold episodes:
    hold = (n_diverged, mean wobble in deg over the non-diverged episodes)      (lexicographic, lower = better)
A crash in hover is worse than any wobble; among candidates with the same crash count the lower wobble wins.

HOW IT COMBINES (FIXED in docs/ctrl151_hold_select_prereg.md, never tuned on TEST): one more Borda rank term,
    R = rank(fit) + rank(tail) + rank(hold)     (average ranks, lower = better; rank(tail) only under --select-tail)
    winner = argmin R; ties -> lower fit, then candidate order.
The same rule as --select-tail (wnn.control.select_tail): only ranks add across scales, and an equal weight
was fixed before any CTRL-151 data existed. Invariant: if every candidate has the same hold value, rank(hold)
is a constant and the winner is exactly the --select-tail winner.

SCOPE: SELECTION ONLY, VAL ONLY. The GA fitness, training, the ladder and every TEST block are untouched;
the hold read never runs on a --test-seeds unit (it reuses checked_val_unit_seeds, disjoint by construction).
UNSET (default, 'off') = today's stage-select byte for byte: no hold call, no new line.
"""

import dataclasses as dc
import math

from wnn.control.select_tail import average_ranks

SELECT_HOLD_MODES = ("off", "wobble")
# The hold read's horizon: THE standard all-in HOLD horizon (control_bench.scoring.allin, 10 s), so the window the
# wobble is taken over (the last 20 %, 2 s) is the diagnosis' window — not the 1 s of a 5 s training episode.
HOLD_HORIZON_S = 10.0


def select_hold_mode(args) -> str:
	return getattr(args, "select_hold", "off") or "off"


def hold_armed(args) -> bool:
	return select_hold_mode(args) != "off"


def validate_select_hold(args) -> None:
	"""At launch: a known mode, and a run with the position channel (the hold read needs a hold setpoint)."""
	mode = select_hold_mode(args)
	if mode not in SELECT_HOLD_MODES:
		raise SystemExit(f"--select-hold {mode!r}: choices are {SELECT_HOLD_MODES}")
	if mode != "off" and not getattr(args, "translation", False):
		raise SystemExit("--select-hold wobble needs --translation: the hold read flies the position-hold task.")


def hold_episode_config(ec):
	"""The run's episode config flown as the HOLD read: no eval figure / shape, so a tracking run's report
	pool flies the zero reference table (TrackConfig.report). Without --track, ec unchanged. THE one
	definition: control_bench.scoring.stress_cells.hold_reference (the all-in HOLD read) delegates here."""
	tr = getattr(ec, "track", None)
	if tr is None or (tr.eval_period_s is None and getattr(tr, "eval_shape", None) is None):
		return ec
	return dc.replace(ec, track=dc.replace(tr, eval_period_s=None, eval_shape=None))


def val_hold_episode_config(ec):
	"""The stage-select VAL HOLD read: the run's own episode config (training plant, its position sensor, its
	weather) as the hold task (hold_episode_config) at the HOLD_HORIZON_S horizon."""
	return dc.replace(hold_episode_config(ec), steps_per_episode=int(round(HOLD_HORIZON_S / float(ec.dt))))


def new_wobble_sink(args):
	"""A fresh per-candidate wobble sink (list) when armed, else None."""
	return [] if hold_armed(args) else None


def hold_value(wobbles_rad: list, label: str) -> tuple:
	"""(n_diverged, mean wobble deg over the non-diverged episodes). Refuses an empty pool: no rows would
	read as a perfectly still candidate."""
	if not wobbles_rad:
		raise RuntimeError(f"--select-hold: no hold episodes were scored for {label}")
	finite = [math.degrees(w) for w in wobbles_rad if math.isfinite(w)]
	n_div = len(wobbles_rad) - len(finite)
	mean = sum(finite) / len(finite) if finite else math.inf
	return (n_div, mean)


def hold_cell(value: tuple) -> str:
	"""The stage-table cell for one candidate's hold term."""
	n_div, mean = value
	return f"hold={mean:.3f}°" + (f"/{n_div}div" if n_div else "")


def hold_token(args) -> str:
	"""Provenance select= suffix: '' when off (the line unchanged), ',hold=wobble' when armed."""
	return f",hold={select_hold_mode(args)}" if hold_armed(args) else ""


def hold_footer(args, n_units: int) -> str:
	return (f"  (--select-hold {select_hold_mode(args)}: hold = (diverged, mean 1-10 Hz steady tilt wobble) over "
	        f"the {HOLD_HORIZON_S:g} s HOLD read of the same {n_units} val units (zero reference table; Rust "
	        "tilt_wobble_out); "
	        "HEADLINE = min R = rank(fit) [+ rank(tail)] + rank(hold), ties -> lower fit)")


def hold_rank_winner(labels: list, fits: dict, tails: dict, holds: dict) -> tuple:
	"""(winner, {label: R}) under R = rank(fit) + rank(tail) (when tails) + rank(hold)."""
	r_fit = average_ranks([fits[l] for l in labels])
	r_tail = average_ranks([tails[l] for l in labels]) if tails else [0.0] * len(labels)
	r_hold = average_ranks([holds[l] for l in labels])
	combined = {l: r_fit[i] + r_tail[i] + r_hold[i] for i, l in enumerate(labels)}
	winner = min(labels, key=lambda l: (combined[l], fits[l], labels.index(l)))
	return winner, combined
