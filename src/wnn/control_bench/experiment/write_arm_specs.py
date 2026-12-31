"""The specs of the queued R3-B arms, from experiments/controller/r3b_arms.toml (docs/ctrl170_prereg.md section 49).

  python -m wnn.control_bench.experiment.write_arm_specs write STORY...     the spec files of these stories, both lanes; an existing file with another text is refused
  python -m wnn.control_bench.experiment.write_arm_specs plan STORY         what scripts/r3b_arms.sh needs to fly a story, one "key value" per line

While a setting is empty both refuse and name it (exit 2), so nothing can fly on a base that is not decided. Only the named stories' own settings are asked for.
"""
import sys
import tomllib
from pathlib import Path

from wnn.control_bench.experiment.arm_on_base import LANES, ArmOnBase
from wnn.control_bench.experiment.base_settings import BaseSettings

FOLDER = Path(__file__).resolve().parents[4] / "experiments" / "controller"
FILE = "r3b_arms.toml"


def load(folder: Path) -> tuple:
	"""(BaseSettings, [ArmOnBase]); an unknown key is refused by the dataclasses."""
	d = tomllib.loads((folder / FILE).read_text())
	return BaseSettings(**d["base"]), [ArmOnBase(**{**a, "flags": tuple(a["flags"]), "replaces": tuple(a.get("replaces", ()))}) for a in d["arm"]]


def filled(base: BaseSettings, arms: list) -> None:
	missing = base.missing() + [m for a in arms for m in a.missing()]
	if missing:
		raise SystemExit(f"write_arm_specs: not filled in yet in {FILE}: {', '.join(missing)}")
	base.check()


def texts(folder: Path, base: BaseSettings, arms: list) -> dict:
	parents = {lane: tomllib.loads((folder / f"{base.spec}_{lane}.toml").read_text()) for lane in LANES}
	return {folder / f"{a.stem(base, lane)}.toml": a.text(base, parents[lane], lane) for a in arms for lane in LANES}


def of_stories(folder: Path, stories: list) -> tuple:
	"""The settings and these stories' arms, complete or refused."""
	base, arms = load(folder)
	unknown = set(stories) - {a.story for a in arms}
	if unknown or not stories:
		raise SystemExit(f"write_arm_specs: no arm of story {sorted(unknown)}")
	arms = [a for a in arms if a.story in stories]
	filled(base, arms)
	return base, arms


def write(folder: Path, stories: list) -> list:
	base, arms = of_stories(folder, stories)
	new = texts(folder, base, arms)
	moved = [p.name for p, t in new.items() if p.exists() and p.read_text() != t]
	if moved:
		raise SystemExit(f"write_arm_specs: {moved} exist with another text; a flown spec is never rewritten: take another suffix")
	for p, t in new.items():
		p.write_text(t)
	return list(new)


def plan(folder: Path, story: str) -> list:
	base, arms = of_stories(folder, [story])
	lines = [f"site {base.site}", f"train {arms[0].train_site or base.site}", f"reader {base.reader}", f"read_tag {base.read_tag}"]
	lines += [f"arm {a.name} {a.registry(base)}" for a in arms]
	return lines + [f"{k} {getattr(a, k)}" for a in arms for k in ("starts_build", "starts_controllers") if getattr(a, k)]


def main():
	args = sys.argv[1:]
	if len(args) > 1 and args[0] == "write":
		print("\n".join(p.name for p in write(FOLDER, args[1:])))
	elif len(args) == 2 and args[0] == "plan":
		print("\n".join(plan(FOLDER, args[1])))
	else:
		raise SystemExit(__doc__)


if __name__ == "__main__":
	try:
		main()
	except SystemExit as e:
		if isinstance(e.code, str):
			print(e.code, file=sys.stderr)
			raise SystemExit(2) from None
		raise
