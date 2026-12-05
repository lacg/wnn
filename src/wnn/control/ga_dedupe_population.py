"""`--ga-dedupe-population off|on` (CTRL-120, 05/12/2026): the phased_ga switch for
GAConfig.dedupe_population — every GA stage's carried population holds one copy per
genome.fingerprint() (shape + connectivity + cells digest). The mechanism and the
flown evidence live in wnn.ram.strategies.connectivity.population_dedupe.

off (default) = today's GA loop, bit-identical: the config field stays False, nothing
is stamped into the checkpoint meta and the provenance line is unchanged."""

GA_DEDUPE_POPULATION_MODES = ("off", "on")


def ga_dedupe_population_mode(args) -> str:
	return getattr(args, "ga_dedupe_population", "off") or "off"


def ga_dedupe_population_on(args) -> bool:
	return ga_dedupe_population_mode(args) == "on"


def validate_ga_dedupe_population(args) -> None:
	"""Refuse an unknown mode loudly, at launch."""
	mode = ga_dedupe_population_mode(args)
	if mode not in GA_DEDUPE_POPULATION_MODES:
		raise SystemExit(f"--ga-dedupe-population {mode!r}: choices are {GA_DEDUPE_POPULATION_MODES}")


def ga_dedupe_token(args) -> str:
	"""Provenance ga_dedupe= value: '' when off (field not printed), 'on' when on."""
	return "on" if ga_dedupe_population_on(args) else ""


def ga_dedupe_meta(args) -> dict:
	"""Checkpoint-meta stamp: {} when off (payload unchanged), the mode when on."""
	return {"ga_dedupe_population": "on"} if ga_dedupe_population_on(args) else {}


__all__ = ["GA_DEDUPE_POPULATION_MODES", "ga_dedupe_population_mode", "ga_dedupe_population_on",
           "validate_ga_dedupe_population", "ga_dedupe_token", "ga_dedupe_meta"]
