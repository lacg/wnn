"""Stage-select VAL figure periods (`--track-val-T T1,T2,..`, CTRL-121, 05/12/2026).

WHY. Stage-select ranks the union of every stage's top-K on the VAL units, each unit a
REPORT pool that flies ONE fixed figure-8 (TrackConfig.eval_period_s, --track-eval-T,
5.5 s on every tracking run). The TEST read flies T = 15, 5.5 and 3.5. CTRL-116 #0 (c)
(logs/controller/ctrl116/diag/valcand_*.out, probes/val_candidates.py) found on every
TRPL2 seed a candidate ~2x better at T=3.5 on the SAME VAL units, ranked 3rd-4th: the
selector never saw the fast figure, so it could not prefer the candidate that flies it.

WHAT. `--track-val-T 3.5,5.5` makes every VAL unit fly EACH listed period (the same
unit seed = the same initial conditions, weather and wear, so the periods are paired),
and every candidate's VAL metrics are POOLED over units x periods:
  * the fitness columns (_mean_metric) average over all (unit, period) scores, equal
    weight per pair — a candidate that is good at 5.5 and poor at 3.5 now pays for it;
  * the --select-tail p99 / near_fail term pools every per-episode row of every
    (unit, period) — the tail now sees the fast-figure near-misses too.

SCOPE: SELECTION ONLY. The flag changes nothing but the stage-select VAL pool:
  * GA-search fitness flies a randomised per-episode fold (TrackConfig.fold, the TRAIN
    period distribution) and never reads eval_period_s — unchanged by construction;
  * the DAgger trainer / calibration / gate read track_train_kwargs (no eval period);
  * the in-run TEST blocks (per-stage HELD-OUT REPORTs, the headline triple) and the
    rival rows keep --track-eval-T, so their lines stay comparable with the parent's.
It never enters the EpisodeConfig: per period, the VAL call gets a copy of the eval
config whose track.eval_period_s is that period (the same dc.replace hold_reference
uses in control_bench/scoring/stress_cells.py).

UNSET (default) = today's VAL exactly: one call per unit on the eval config as is, the
same stage labels, no new line — byte-identical stdout.
"""

import dataclasses as dc
import math


def track_val_spec(args) -> "str | None":
	return getattr(args, "track_val_T", None) or None


def parse_track_val_T(spec: str) -> tuple:
	"""'3.5,5.5' -> (3.5, 5.5). Refuses an empty, non-positive, non-finite or repeated period."""
	try:
		periods = tuple(float(x) for x in str(spec).split(","))
	except ValueError:
		raise SystemExit(f"--track-val-T {spec!r}: need comma-separated periods in seconds, e.g. 3.5,5.5") from None
	bad = [t for t in periods if not (math.isfinite(t) and t > 0.0)]
	if bad:
		raise SystemExit(f"--track-val-T {spec!r}: every period must be a finite number > 0 s (got {bad})")
	if len(set(periods)) != len(periods):
		raise SystemExit(f"--track-val-T {spec!r}: a period listed twice would weigh it twice in the pool")
	return periods


def validate_track_val_T(args) -> None:
	"""At launch: the flag parses and the run tracks (a hold run's VAL has no figure)."""
	spec = track_val_spec(args)
	if spec is None:
		return
	parse_track_val_T(spec)
	if getattr(args, "track", "off") == "off":
		raise SystemExit("--track-val-T needs --track fig8: it sets the figure the stage-select VAL units fly.")


def val_episode_configs(args, ec) -> list:
	"""[(label_suffix, episode_config)] the stage-select VAL flies on every unit.
	Unset: [("", ec)] — the unchanged call. Set: one entry per period, suffix '-T<T>'."""
	spec = track_val_spec(args)
	if spec is None:
		return [("", ec)]
	return [(f"-T{t:g}", dc.replace(ec, track=dc.replace(ec.track, eval_period_s=t)))
	        for t in parse_track_val_T(spec)]


def track_val_token(args) -> str:
	"""Provenance select= suffix: '' when unset (line unchanged), ',val_T=3.5+5.5' when set."""
	spec = track_val_spec(args)
	if spec is None:
		return ""
	return ",val_T=" + "+".join(f"{t:g}" for t in parse_track_val_T(spec))


def track_val_footer(args) -> str:
	"""The stage-table line naming the pooled periods; '' when unset (no line printed)."""
	spec = track_val_spec(args)
	if spec is None:
		return ""
	periods = ", ".join(f"T={t:g} s" for t in parse_track_val_T(spec))
	return (f"  (--track-val-T {spec}: every val unit flies the figure-8 at {periods}; 'val', fit and "
	        "tail pool ALL units x periods, one weight per (unit, period))")
