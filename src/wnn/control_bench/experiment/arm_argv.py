"""An arm's phased_ga argv = its parent's FLOWN argv + the arm's flag delta (WNN-7; replaces the per-story bash
build() functions that counted diff tokens).

The parent argv is the flown .out `[argv]` line, deduped (argv_rebuild: last occurrence wins, as argparse does). The
arm's save paths are the parent's with the parent tag replaced by the arm tag (each save flag must carry the parent tag
exactly once, and nothing else may). Then, structurally, per flag segment: `replace` swaps the values of a flag the
parent carries exactly once (in place), `remove` drops one, `add` appends a flag the parent does not carry. The result
is checked: every segment not named by the arm is byte-identical to the parent's, in the same order.
"""
import re

from wnn.control_bench.experiment import argv_rebuild as R

SAVE_FLAGS = R.SAVE_FLAGS


def arm_tag(parent_tag: str, parent_arm: str, registry_arm: str, abi: int, seed: int) -> str:
	"""The arm run's tag: the parent's with its ABI token set to the flying ABI, its arm name swapped and its seed
	suffix set to `seed` (the parent's own seed unless the spec pins [parent] seed)."""
	tag, n = re.subn(r"_a\d+_", f"_a{abi}_", parent_tag, count=1)
	old, new = f"_{parent_arm}_full_s", f"_{registry_arm}_full_s"
	if n != 1 or tag.count(old) != 1 or not re.search(r"_full_s\d+$", tag):
		raise SystemExit(f"parent tag {parent_tag} does not have the _a<abi>_ ... _{parent_arm}_full_s<N> shape")
	return re.sub(r"_full_s\d+$", f"_full_s{seed}", tag.replace(old, new))


def flown_argv(out_path: str) -> list:
	toks = R.dedupe(R.argv_tokens(out_path), out_path.rsplit("/", 1)[-1])
	R.refuse_dups(toks)
	return toks


def _rename_saves(segs, parent_tag, tag):
	out, hits = [], 0
	for f, v in segs:
		if f in SAVE_FLAGS:
			if len(v) != 1 or v[0].count(parent_tag) != 1:
				raise SystemExit(f"{f} {v} does not carry the parent tag {parent_tag} exactly once")
			v, hits = [v[0].replace(parent_tag, tag)], hits + 1
		elif any(parent_tag in x for x in v):
			raise SystemExit(f"{f} {v} carries the parent tag outside a save path")
		out.append((f, list(v)))
	if hits != len(SAVE_FLAGS):
		raise SystemExit(f"parent argv has {hits} of the {len(SAVE_FLAGS)} save flags")
	return out


def _once(segs, flag, want):
	n = sum(1 for f, _ in segs if f == flag)
	if n != want:
		raise SystemExit(f"{flag}: the parent carries it {n} times, the arm's op needs {want}")


def apply_delta(segs, arm):
	for flag, vals in arm.replace:
		_once(segs, flag, 1)
		segs = [(f, list(vals) if f == flag else v) for f, v in segs]
	for flag in arm.remove:
		_once(segs, flag, 1)
		segs = [(f, v) for f, v in segs if f != flag]
	for flag, vals in arm.add:
		_once(segs, flag, 0)
		segs = segs + [(flag, list(vals))]
	return segs


def check_untouched(parent_segs, segs, arm):
	"""Every segment the arm does not name is the parent's, same order (save paths compared after the rename)."""
	named = {f for f, _ in arm.replace} | set(arm.remove) | {f for f, _ in arm.add}
	keep_p = [s for s in parent_segs if s[0] not in named]
	keep_a = [s for s in segs if s[0] not in named]
	if keep_p != keep_a:
		raise SystemExit("the arm argv differs from its parent beyond the arm's own flags")


def build(parent_out: str, parent_tag: str, tag: str, arm) -> list:
	"""The arm's argv tokens (raises SystemExit naming the violated rule)."""
	parent = R.segments(flown_argv(parent_out))
	renamed = _rename_saves(parent, parent_tag, tag)
	segs = apply_delta(renamed, arm)
	check_untouched(renamed, segs, arm)
	toks = [t for f, v in segs for t in [f] + v]
	R.refuse_dups(toks)
	return toks
