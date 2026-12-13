"""Rebuild a flown run's EXACT phased_ga argv from its .out `[argv]` line (CTRL-48, 12/11/2026).
WNN-7: moved from logs/controller/ctrl48/rebuild_argv.py; `python -m wnn.control_bench.experiment.argv_rebuild ...`.

  python -m wnn.control_bench.experiment.argv_rebuild <run.out> recalc <ckpt_dir> [extra flags...]
      --recalc-headline <ckpt_dir> + extra flags; the run's own --save-* flags are dropped
      (a recalc trains and writes nothing; the save paths never affect scoring).
  python -m wnn.control_bench.experiment.argv_rebuild <run.out> stress <ckpt_dir> <n_units> [extra flags...]
      like recalc, but the run's --test-seeds list is replaced by 99990101..99990100+n_units
      (the fail-free stress test, 14/11/2026: same genome pick, many more test units).
  python -m wnn.control_bench.experiment.argv_rebuild <run.out> fly <ckpt_dir> <winner_path> [extra flags...]
      a NEW run on the same recipe (block 7: the block-6 dc control + one stack): the save
      paths are replaced by the new tag's, extra flags appended.
  python -m wnn.control_bench.experiment.argv_rebuild <run.out> argv
      the flown argv itself, renamed + DEDUPED (save paths kept): the form a driver's
      fixed-text check compares an arm against (27/11/2026).

Other transformations: the 11/11 terminology cut-over rename --report-seeds/--report-seed/
--report-episodes -> --test-* (same values, same meaning), and (27/11/2026, Luiz "leave the
last one") DEDUPE: a flag the flown argv carries more than once keeps only its LAST occurrence,
at that occurrence's position. argparse is last-wins, so the resolved args are identical
(docs/recipe_duplicate_flags_2711.md: the flown recipes carried --max-cells 180000 ...
--max-cells 1000000000 etc.; the earlier values never applied). Each dropped occurrence is
reported on stderr. Prints the argv as one shell-quoted line. Refuses an .out without exactly
one [argv] line, an extra flag the original argv already carries (no silent last-wins
override), and any output that still carries a flag twice or both --x and --no-x."""
import shlex
import sys

RENAME = {"--report-seeds": "--test-seeds", "--report-seed": "--test-seed",
          "--report-episodes": "--test-episodes"}
SAVE_FLAGS = ("--save-stage-checkpoints", "--save-winner")
# recalc only (13/11/2026, S5p substitute test): the run's OWN stage-select flags are dropped so the re-pick rule's
# flags are the only selection setting. Runs flown with rule P (block 8) carry them; the 30 block-4/5 runs carry none,
# so for those this is a no-op (verified 13/11: 30/30 argv lines have neither flag).
# --stage-select-dedupe (CTRL-118, 05/12/2026) is a stage-select flag too: no flown run carries it.
# --track-val-T (CTRL-121, 05/12/2026) sets the periods the stage-select VAL units fly: a selection flag too.
# --select-hold (CTRL-151, 13/12/2026) adds the VAL hold term to the stage-select rank: a selection flag too.
SELECT_FLAGS = ("--val-units", "--select-tail", "--stage-select-dedupe", "--track-val-T", "--select-hold")


def argv_tokens(path):
	with open(path, "rb") as f:
		lines = [l.decode("utf-8", "replace").rstrip("\n") for l in f if l.startswith(b"[argv] ")]
	if len(lines) != 1:
		raise SystemExit(f"{path}: expected exactly one [argv] line, found {len(lines)}")
	return lines[0][len("[argv] "):].split()


def segments(toks):
	"""[(flag, [values...]), ...] — a flag owns every following non-flag token (nargs='+' safe)."""
	segs = []
	for t in toks:
		if t.startswith("--"):
			segs.append((t, []))
		elif not segs:
			raise SystemExit(f"argv starts with a non-flag token {t!r}")
		else:
			segs[-1][1].append(t)
	return segs


def dedupe(toks, who="argv"):
	"""Keep each flag's LAST occurrence only, at its own position (relative order of the
	survivors is unchanged, so --x/--no-x pairs and every last-wins dest resolve the same)."""
	segs = segments([RENAME.get(t, t) for t in toks])
	last = {f: i for i, (f, _) in enumerate(segs)}
	for i, (f, v) in enumerate(segs):
		if last[f] != i:
			keep = segs[last[f]][1]
			print(f"[dedupe] {who}: dropped {f} {' '.join(v)!s} (effective: {f} {' '.join(keep)})".rstrip(),
			      file=sys.stderr)
	return [t for i, (f, v) in enumerate(segs) if last[f] == i for t in [f] + v]


def refuse_dups(toks):
	"""Guard (27/11/2026): never emit a recipe that passes a flag twice, or --x with --no-x."""
	flags = [f for f, _ in segments(toks)]
	twice = sorted({f for f in flags if flags.count(f) > 1})
	both = sorted({f for f in flags if f.startswith("--no-") and "--" + f[5:] in flags})
	if twice or both:
		raise SystemExit(f"refusing a recipe with duplicated flags {twice} / contradictory --x/--no-x {both}")


def strip_saves(toks, drop=SAVE_FLAGS):
	out, skip = [], False
	for t in toks:
		if skip:
			skip = False
		elif t in drop:
			skip = True
		else:
			out.append(RENAME.get(t, t))
	return out


def strip_test_seeds(toks):
	"""Drop --test-seeds and ALL its integer values (nargs='+')."""
	out, skipping = [], False
	for t in toks:
		if t == "--test-seeds":
			skipping = True
		elif skipping and not t.startswith("--"):
			continue
		else:
			skipping = False
			out.append(t)
	return out


def refuse_overlap(base, extra):
	clash = sorted({t for t in extra if t.startswith("--")} & set(base))
	if clash:
		raise SystemExit(f"original argv already carries {clash} — refusing a silent override")


def main(a):
	flown = dedupe(argv_tokens(a[0]), a[0].rsplit("/", 1)[-1])
	if a[1] == "argv":
		refuse_dups(flown)
		print(" ".join(shlex.quote(t) for t in flown))
		return
	recalc = a[1] in ("recalc", "stress")
	base = strip_saves(flown, SAVE_FLAGS + SELECT_FLAGS if recalc else SAVE_FLAGS)
	if a[1] == "stress":
		base = strip_test_seeds(base)
		units = [str(99990100 + i) for i in range(1, int(a[3]) + 1)]
		head, extra = ["--test-seeds"] + units + ["--recalc-headline", a[2]], a[4:]
	elif recalc:
		head, extra = ["--recalc-headline", a[2]], a[3:]
	elif a[1] == "fly":
		head, extra = ["--save-stage-checkpoints", a[2], "--save-winner", a[3]], a[4:]
	else:
		raise SystemExit("mode must be recalc, stress, fly or argv")
	refuse_overlap(base, extra + head)
	refuse_dups(base + extra + head)
	print(" ".join(shlex.quote(t) for t in base + extra + head))


if __name__ == "__main__":
	main(sys.argv[1:])
