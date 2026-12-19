"""Stage-select full-population VAL screen (`--select-screen full:M`, CTRL-162).

WHY. Stage-select reads its candidates one at a time: each candidate x VAL unit is one `_holdout_report`
(~15-20 s: it also re-flies the four genome-independent rivals and refits the address thresholds, neither of
which can move the pick). With `--select-hold-pool full` (CTRL-159 A2, TWTMMF) every gate survivor of the WHOLE
last-stage population took that read: 540 reports, +150-200 min a run, for nothing the GA ever sees.

WHAT. `--select-screen full:M` (M >= 1; `full` = full:5): the pool is the stage-select top-K union plus the rest
of the LAST stage's carried population (the --select-hold-pool full pool). Every pool member flies ONE batched
VAL tracking read per unit (phased_ga._val_track_screen: per unit one evaluator, the same construction,
thresholds and fold state as the per-candidate read; the members ride one scorer call per stage spec and the
per-genome metrics and per-episode rows are split back by batch index — the hold read's batched path). The
pool is then ranked by the run's own rule, R = rank(fit) [+ rank(p99)] [+ rank(hold) under --select-hold
wobble], over the screened pool; only the top M (by R, ties -> lower fit, then pool order) fly the full
per-candidate read, which REPLACES their screen values (the stage table says, per member, whether the two
agree bit for bit), and the headline is the best-R member of the top M, R over the whole screened pool.

WITH --select-hold gate: the gate (no hover crash, wobble <= the median of the non-crashed) runs FIRST over the
whole pool on the batched hold read, exactly as A2; only its survivors are screened and ranked (A2's rule: the
off-mode selector on the survivors). So `--select-hold gate --select-screen full:M` makes TWTMMF's decision at
a fraction of its cost: the same pool, the same gate, the same survivor ranking (the screen values are the
per-candidate values, batch invariance), the pick confirmed by the full read.

The full reads of the top M skip the rivals and reuse ONE threshold fit per (stage spec, VAL period) — both are
genome-independent and never reach the ranking (`_holdout_report` with_rivals=False, thresholds=...).

SCOPE: SELECTION ONLY, VAL ONLY. The GA, training, the ladder and every TEST block are untouched.
UNSET (default, 'off') = today's stage-select byte for byte: no screen call, no new line.
"""

SCREEN_DEFAULT_TOP = 5


def select_screen_spec(args) -> tuple:
	"""('off', 0) or ('full', M) from --select-screen."""
	raw = (getattr(args, "select_screen", "off") or "off").strip()
	if raw == "off":
		return "off", 0
	mode, _, m = raw.partition(":")
	if mode != "full":
		raise SystemExit(f"--select-screen {raw!r}: 'off' or 'full[:M]' (M >= 1)")
	try:
		top = int(m) if m else SCREEN_DEFAULT_TOP
	except ValueError:
		raise SystemExit(f"--select-screen {raw!r}: M must be an integer >= 1") from None
	if top < 1:
		raise SystemExit(f"--select-screen {raw!r}: M must be >= 1")
	return mode, top


def screen_armed(args) -> bool:
	return select_screen_spec(args)[0] != "off"


def screen_top(args) -> int:
	return select_screen_spec(args)[1]


def validate_select_screen(args) -> None:
	"""At launch: a well-formed value."""
	select_screen_spec(args)


def screen_token(args) -> str:
	"""Provenance select= suffix: '' when off (the line unchanged), ',screen=full:M' when armed."""
	return f",screen=full:{screen_top(args)}" if screen_armed(args) else ""


def screen_top_members(labels: list, fits: dict, combined: dict, top: int) -> list:
	"""The top `top` of the screened pool by R (ties -> lower fit, then pool order), in that order."""
	return sorted(labels, key=lambda l: (combined[l], fits[l], labels.index(l)))[:top]


def screen_winner(labels: list, fits: dict, combined: dict, top_members: list) -> str:
	"""The headline: the best-R member of the fully-read top M, R over the whole screened pool."""
	return min(top_members, key=lambda l: (combined[l], fits[l], labels.index(l)))


def screen_footer(args, n_pool: int, n_screened: int) -> str:
	return (f"  (--select-screen full:{screen_top(args)}: POOL = the top-K union + the rest of the LAST stage "
	        f"({n_pool} genomes); {n_screened} screened by ONE batched VAL tracking read per unit; R over the "
	        f"screened pool; the top {screen_top(args)} by R fly the full per-candidate read (their values replace "
	        "the screen's); HEADLINE = min R among them; '[screen]' = screen values only, '[=]' / '[!=]' = the "
	        "full read equals / differs from the screen bit for bit)")
