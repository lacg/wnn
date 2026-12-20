"""Stage-select full-population VAL screen (`--select-screen full`, CTRL-162).

WHY. Stage-select reads its candidates one at a time: each candidate x VAL unit is one `_holdout_report`
(~15-20 s: it also re-flies the four genome-independent rivals and refits the address thresholds, neither of
which can move the pick). With `--select-hold-pool full` (CTRL-159 A2, TWTMMF) every gate survivor of the WHOLE
last-stage population took that read: 540 reports, +150-200 min a run, for nothing the GA ever sees.

WHAT. `--select-screen full`: the pool is the stage-select top-K union plus the rest of the LAST stage's carried
population (the --select-hold-pool full pool). Every pool member flies ONE batched VAL tracking read per unit
(phased_ga._val_track_screen: per unit one evaluator, the same construction, thresholds and fold state as the
per-candidate read; the members ride one scorer call per stage spec and the per-genome metrics and per-episode
rows are split back by batch index — the hold read's batched path). The pool is then ranked by the run's own
rule, R = rank(fit) [+ rank(p99)] [+ rank(hold) under --select-hold wobble], and the headline is the rank-1
member (ties -> lower fit, then pool order), taken straight from the screen values.

NO FULL RE-READ (Luiz 19/12/2026). The first cut (`full:M`) re-read the top M with the full per-candidate read;
in every measured run those values were bit-identical to the screen's (batch invariance), so the ~10 min/run
only re-checked known numbers. Dropped: `full:M` is a parse error. Nothing downstream needs a full report: the
stage table and the published VAL row read `scored` / `tails`, which the screen fills exactly as the full read
did, and the headline's TEST row is its own `_maybe_holdout` (its own threshold fit) as before.

WITH --select-hold gate: the gate (no hover crash, wobble <= the median of the non-crashed) runs FIRST over the
whole pool on the batched hold read, exactly as A2; only its survivors are screened and ranked (A2's rule: the
off-mode selector on the survivors). So `--select-hold gate --select-screen full` makes TWTMMF's decision at
a fraction of its cost: the same pool, the same gate, the same survivor ranking (the screen values are the
per-candidate values, batch invariance).

An arch-only pool member (no train-seed cells yet) still flies ONE full read first — it stamps the cells the
batched read scores — with no rivals and the shared threshold fit; it is ranked on that read, never screened.

SCOPE: SELECTION ONLY, VAL ONLY. The GA, training, the ladder and every TEST block are untouched.
UNSET (default, 'off') = today's stage-select byte for byte: no screen call, no new line.
"""

SCREEN_MODES = ("off", "full")


def select_screen_mode(args) -> str:
	"""'off' or 'full' from --select-screen; anything else (incl. the dropped 'full:M') refuses loudly."""
	raw = (getattr(args, "select_screen", "off") or "off").strip()
	if raw in SCREEN_MODES:
		return raw
	if raw.startswith("full:"):
		raise SystemExit(f"--select-screen {raw!r}: 'full:M' was dropped 19/12/2026 (the top-M full re-read only "
		                 "re-checked bit-identical values); use 'full' (pick = the screen's rank-1)")
	raise SystemExit(f"--select-screen {raw!r}: 'off' or 'full'")


def screen_armed(args) -> bool:
	return select_screen_mode(args) != "off"


def validate_select_screen(args) -> None:
	"""At launch: a well-formed value."""
	select_screen_mode(args)


def screen_token(args) -> str:
	"""Provenance select= suffix: '' when off (the line unchanged), ',screen=full' when armed."""
	return ",screen=full" if screen_armed(args) else ""


def screen_winner(labels: list, fits: dict, combined: dict) -> str:
	"""The headline: the rank-1 of the screened pool by R (ties -> lower fit, then pool order)."""
	return min(labels, key=lambda l: (combined[l], fits[l], labels.index(l)))


def screen_footer(n_pool: int, n_screened: int) -> str:
	return (f"  (--select-screen full: POOL = the top-K union + the rest of the LAST stage ({n_pool} genomes); "
	        f"{n_screened} screened by ONE batched VAL tracking read per unit; R over the ranked pool; HEADLINE = "
	        "min R on the screen values (no full re-read); '[screen]' = screen values, untagged = a full read "
	        "(an arch-only member, stamping its cells))")
