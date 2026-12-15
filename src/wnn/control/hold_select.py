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

CTRL-159 A1 `--select-hold gate` (docs/ctrl159_hold_gate_prereg.md): the SAME hold read, used as a VETO instead
of one more rank. R = rank(fit) [+ rank(tail)] is computed over the WHOLE pool exactly as with --select-hold off;
the survivors are the candidates that never crashed in hover and whose mean wobble is at or below the median of
the non-crashed candidates (if every candidate crashed: the fewest crashes); winner = argmin R over the survivors
(ties -> lower fit, then candidate order). Invariant: R is the off-mode R, so when the off-mode winner survives the
gate the pick is IDENTICAL to today's; the gate only ever replaces a poor holder (CTRL-151's rank sum also moved
seeds whose winner held well — its s1 picked a worse T=3.5 genome).

CTRL-159 A2 `--select-hold-pool full` (with --select-hold gate; Amendment 1 of the CTRL-159 prereg): the gate pool is
the stage-select top-K union PLUS the rest of the LAST stage's carried population (every member P4 ranked), so A2 can
publish a genome A1 never sees. Every pool member flies the hold read; the gate is the same (no hover crash, wobble <=
the median of the non-crashed, over the whole pool); the off-mode selector (the run's fitness calculator over the VAL
tracking read, + rank(p99 tail)) then runs on the SURVIVORS only — a vetoed extra member never flies the tracking read
(cost: one hold read per extra member, one tracking read per surviving one). Default 'topk' = A1 / today's pool.

SCOPE: SELECTION ONLY, VAL ONLY. The GA fitness, training, the ladder and every TEST block are untouched;
the hold read never runs on a --test-seeds unit (it reuses checked_val_unit_seeds, disjoint by construction).
UNSET (default, 'off') = today's stage-select byte for byte: no hold call, no new line.
"""

import dataclasses as dc
import math
import statistics

from wnn.control.select_tail import average_ranks

SELECT_HOLD_MODES = ("off", "wobble", "gate")
SELECT_HOLD_POOLS = ("topk", "full")
# CTRL-159 A2 batched hold read: genomes per scorer call (bounds the controllers alive at once — a carried
# genome holds 0.6-1.6M cells). Each member's wobble is independent of the batch it rides in (pinned in Rust).
HOLD_BATCH = 16
# The hold read's horizon: THE standard all-in HOLD horizon (control_bench.scoring.allin, 10 s), so the window the
# wobble is taken over (the last 20 %, 2 s) is the diagnosis' window — not the 1 s of a 5 s training episode.
HOLD_HORIZON_S = 10.0


def select_hold_mode(args) -> str:
	return getattr(args, "select_hold", "off") or "off"


def hold_armed(args) -> bool:
	return select_hold_mode(args) != "off"


def select_hold_pool(args) -> str:
	return getattr(args, "select_hold_pool", "topk") or "topk"


def hold_pool_full(args) -> bool:
	"""CTRL-159 A2: the gate pool is the top-K union + the rest of the last stage's population."""
	return select_hold_pool(args) == "full"


def validate_select_hold(args) -> None:
	"""At launch: a known mode, and a run with the position channel (the hold read needs a hold setpoint).
	The gate shares the wobble read and its refusals."""
	mode = select_hold_mode(args)
	if mode not in SELECT_HOLD_MODES:
		raise SystemExit(f"--select-hold {mode!r}: choices are {SELECT_HOLD_MODES}")
	if mode != "off" and not getattr(args, "translation", False):
		raise SystemExit(f"--select-hold {mode} needs --translation: the hold read flies the position-hold task.")
	pool = select_hold_pool(args)
	if pool not in SELECT_HOLD_POOLS:
		raise SystemExit(f"--select-hold-pool {pool!r}: choices are {SELECT_HOLD_POOLS}")
	if pool == "full" and mode != "gate":
		raise SystemExit("--select-hold-pool full needs --select-hold gate (the full population is only ever GATED on "
		                 "hold; ranking it on fit alone would be a different lever).")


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
	return ((f",hold={select_hold_mode(args)}" if hold_armed(args) else "")
	        + (",hold_pool=full" if hold_pool_full(args) else ""))


def hold_footer(args, n_units: int) -> str:
	rule = ("HEADLINE = min R = rank(fit) [+ rank(tail)] over the candidates that PASS the hold gate (no hover crash, "
	        "wobble <= the median of the non-crashed); R is the off-mode R over the whole pool; '[veto]' = gated out"
	        if select_hold_mode(args) == "gate" and not hold_pool_full(args) else
	        "POOL = the top-K union + the rest of the LAST stage's population (--select-hold-pool full); every member "
	        "flies the hold read, the gate (no hover crash, wobble <= the median of the non-crashed) runs over the whole "
	        "pool, and HEADLINE = min R = rank(fit) [+ rank(tail)] computed over the SURVIVORS only (fit = the run's "
	        "calculator on the survivors; a vetoed extra member flies no tracking read); '[veto]' = gated out"
	        if select_hold_mode(args) == "gate" else
	        "HEADLINE = min R = rank(fit) [+ rank(tail)] + rank(hold), ties -> lower fit")
	return (f"  (--select-hold {select_hold_mode(args)}: hold = (diverged, mean 1-10 Hz steady tilt wobble) over "
	        f"the {HOLD_HORIZON_S:g} s HOLD read of the same {n_units} val units (zero reference table; Rust "
	        f"tilt_wobble_out); {rule})")


def hold_rank_winner(labels: list, fits: dict, tails: dict, holds: dict) -> tuple:
	"""(winner, {label: R}) under R = rank(fit) + rank(tail) (when tails) + rank(hold)."""
	r_fit = average_ranks([fits[l] for l in labels])
	r_tail = average_ranks([tails[l] for l in labels]) if tails else [0.0] * len(labels)
	r_hold = average_ranks([holds[l] for l in labels])
	combined = {l: r_fit[i] + r_tail[i] + r_hold[i] for i, l in enumerate(labels)}
	winner = min(labels, key=lambda l: (combined[l], fits[l], labels.index(l)))
	return winner, combined


def hold_gate_survivors(labels: list, holds: dict) -> list:
	"""CTRL-159: the candidates that pass the hold gate, in candidate order. No hover crash and mean wobble <= the
	median wobble of the non-crashed candidates (the median of an even count = the mean of the middle two, so at
	least half survive). If every candidate crashed, the ones with the fewest crashes survive (never an empty pool)."""
	clean = [l for l in labels if holds[l][0] == 0]
	if not clean:
		fewest = min(holds[l][0] for l in labels)
		return [l for l in labels if holds[l][0] == fewest]
	cut = statistics.median([holds[l][1] for l in clean])
	return [l for l in clean if holds[l][1] <= cut]


def hold_gate_winner(labels: list, fits: dict, tails: dict, holds: dict) -> tuple:
	"""(winner, {label: R}, survivors) under the gate: R = rank(fit) [+ rank(tail)] over the WHOLE pool (the
	off-mode R, so the off-mode winner wins whenever it survives), winner = argmin R over the survivors."""
	combined = off_mode_ranks(labels, fits, tails)
	survivors = hold_gate_survivors(labels, holds)
	winner = min(survivors, key=lambda l: (combined[l], fits[l], labels.index(l)))
	return winner, combined, survivors


def off_mode_ranks(labels: list, fits: dict, tails: dict) -> dict:
	"""{label: R} with R = rank(fit) [+ rank(tail) when tails] over `labels` — the --select-hold off ranking."""
	r_fit = average_ranks([fits[l] for l in labels])
	r_tail = average_ranks([tails[l] for l in labels]) if tails else [0.0] * len(labels)
	return {l: r_fit[i] + r_tail[i] for i, l in enumerate(labels)}


def survivor_pool_winner(survivors: list, fits: dict, tails: dict) -> tuple:
	"""CTRL-159 A2: (winner, {label: R}) — the off-mode ranking run on the survivor pool alone (fits are the
	calculator's values over the survivors). Ties -> lower fit, then pool order."""
	combined = off_mode_ranks(survivors, fits, tails)
	winner = min(survivors, key=lambda l: (combined[l], fits[l], survivors.index(l)))
	return winner, combined


def full_pool_extras(stage_entries: list, cand: list, top_k: int) -> list:
	"""CTRL-159 A2: the LAST stage's carried population beyond its top-K, as stage-select candidates
	[(key, label, spec, genome)] keyed LABEL#i like the union (i = the population index). A genome already in
	`cand` (by identity) is skipped. Empty when the last stage carries no more than K members."""
	last = [(l, s, r) for l, s, r in stage_entries if r is not None]
	if not last:
		return []
	label, spec, res = last[-1]
	pop = list(getattr(res, "final_population", None) or [])
	seen = {id(c[3]) for c in cand}
	return [(f"{label}#{i}", label, spec, g) for i, g in enumerate(pop) if i >= top_k and id(g) not in seen]
