"""Stage-select candidate de-duplication (`--stage-select-dedupe`, CTRL-118, 05/12/2026).

WHY. Stage-select ranks the union of the top-K of EVERY stage on the val units. A stage
that does not improve on what it was handed re-lists the genomes it carried: on the
flown CTRL-116 runs MEMORY#0/#1 were NEURONS#0/#1 (TRPL2 s1), and in the hover l2bnmp
runs even one stage's own top-3 held the same genome twice. Each copy is scored again
(20 val units x 100 episodes, plus the arch-only retrain) and enters the ranking as a
separate candidate, so the pool counts one genome two or three times:
  * zscore: the column median and the MAD are taken over the pool, so a copy pulls the
    median toward its own values and shrinks or inflates the scale — every candidate's
    z moves, not only the twin's. Under the viability gate the same happens inside the
    feasible subset (and moves the "worst feasible" offset of the infeasible ones).
  * rank(fit) + rank(tail) (--select-tail): copies tie each other, so each takes the
    mean of the two slots — half a rank behind every candidate above it and half a
    rank AHEAD of every candidate below it, per term. A duplicated genome is pushed
    away from its neighbours on both sides by an artefact of bookkeeping.
  * the footer's "ALL N candidates" counts copies as competitors.

WHAT. `on` keeps the FIRST listed copy of each genome (stage order GRID, NEURONS, ...,
MEMORY; within a stage, rank order) and drops the rest before any val scoring. That is
the copy today's tie-break already crowns (two copies tie on every term; ties go to
the earlier candidate), so the published stage label and spec are unchanged whenever
the duplicated genome wins.

IDENTITY = RecurrentArchGenome.fingerprint(): shape, connectivity AND the cells' Rust
content digest — the GA's own elite-dedup identity. A genome with the same architecture
but different cells (a real MEMORY mutant) stays distinct. A genome without a
fingerprint is never collapsed.

`off` (default) = today's selection, byte-identical: no fingerprint is computed and no
line is printed.
"""

STAGE_SELECT_DEDUPE_MODES = ("off", "on")


def stage_select_dedupe_mode(args) -> str:
	return getattr(args, "stage_select_dedupe", "off") or "off"


def validate_stage_select_dedupe(args) -> None:
	"""Refuse an unknown mode loudly, at launch."""
	mode = stage_select_dedupe_mode(args)
	if mode not in STAGE_SELECT_DEDUPE_MODES:
		raise SystemExit(f"--stage-select-dedupe {mode!r}: choices are {STAGE_SELECT_DEDUPE_MODES}")


def dedupe_token(args) -> str:
	"""Provenance select= suffix: '' when off (line unchanged), ',dedupe=on' when on."""
	return ",dedupe=on" if stage_select_dedupe_mode(args) == "on" else ""


def genome_identity(genome):
	"""The genome's fingerprint, or None when it has none (never collapsed)."""
	fp = getattr(genome, "fingerprint", None)
	return fp() if callable(fp) else None


def collapse_duplicates(cand: list) -> tuple:
	"""(kept, twin_of) over `cand` = [(key, label, spec, genome), ...]: the first copy of
	each identity is kept in order; twin_of maps a dropped key to (its label, kept key)."""
	first: dict = {}
	kept, twin_of = [], {}
	for key, label, spec, genome in cand:
		ident = genome_identity(genome)
		if ident is not None and ident in first:
			twin_of[key] = (label, first[ident])
			continue
		if ident is not None:
			first[ident] = key
		kept.append((key, label, spec, genome))
	return kept, twin_of


def dedupe_stage_candidates(args, cand: list) -> tuple:
	"""(candidates to score, twin_of). Off: `cand` untouched, nothing computed."""
	if stage_select_dedupe_mode(args) != "on":
		return cand, {}
	kept, twin_of = collapse_duplicates(cand)
	pairs = " ".join(f"{k}={v[1]}" for k, v in twin_of.items()) or "none"
	print(f"  [stage-select] --stage-select-dedupe on: {len(cand)} listed -> {len(kept)} distinct "
	      f"genomes (fingerprint twins dropped: {pairs})")
	return kept, twin_of


def twin_rows(twin_of: dict, label: str) -> list:
	"""The stage-table rows of `label`'s dropped copies (empty when off)."""
	return [f"    {key:<14} = {kept} (same genome fingerprint; ranked once, --stage-select-dedupe on)"
	        for key, (lbl, kept) in twin_of.items() if lbl == label]


def dedupe_footer(twin_of: dict) -> str:
	"""The footer clause naming the collapse ('' when nothing was collapsed or off)."""
	return f" ({len(twin_of)} duplicate listing(s) collapsed)" if twin_of else ""
