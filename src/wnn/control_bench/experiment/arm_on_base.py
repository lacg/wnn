"""One arm = its base's spec plus the arm's own flags, under the arm's own names. Nothing of the base's recipe is written here."""
from dataclasses import dataclass

from wnn.control_bench.experiment.base_settings import BaseSettings

LANES = {"a": (1, 3), "b": (2,)}


def quoted(v) -> str:
	"""A TOML string."""
	if '"' in str(v) or "\\" in str(v):
		raise ValueError(f"no quote or backslash in a spec: {v}")
	return f'"{v}"'


def values(items) -> str:
	"""A TOML array of strings."""
	return "[" + ", ".join(quoted(x) for x in items) + "]"


@dataclass(frozen=True)
class ArmOnBase:
	story: str                      # "208"
	name: str                       # "position", for people and the logs
	id: str                         # the arm id before the base's suffix
	tag: str                        # the log tag before the suffix and the lane
	change: str                     # the one change, for the end note
	what: str                       # the question, printed on START
	flags: tuple                    # what the arm adds to the base's command
	replaces: tuple = ()            # flags of the base that take another value here: ("--rate-half", "0.1")
	train_site: str | None = None   # another wheel for the training; "" = needed, not filled in yet
	starts_build: str | None = None         # CTRL-211: folder of the prebuilt start flights; "" = not filled in yet
	starts_controllers: str | None = None   # CTRL-211: what they fly, {seed} = the seed; "" = not filled in yet

	def missing(self) -> list:
		return [f"{self.name} {k}" for k in ("train_site", "starts_build", "starts_controllers") if getattr(self, k) == ""]

	def registry(self, base: BaseSettings) -> str:
		return f"ctrl{self.story}{self.id}{base.suffix}"

	def stem(self, base: BaseSettings, lane: str) -> str:
		return f"{self.registry(base)}_{lane}"

	def flag_names(self) -> list:
		return [f for f in self.flags if f.startswith("--")]

	def requires(self) -> list:
		"""The flags as the spec's `require` writes them: "--flag value"."""
		out = []
		for f in self.flags:
			out.append(f) if f.startswith("--") else out.append(f"{out.pop()} {f}")
		return out

	def new_values(self) -> dict:
		"""{flag of the base: its value in this arm}."""
		if len(self.replaces) % 2 or not all(f.startswith("--") for f in self.replaces[::2]):
			raise ValueError(f"{self.name}: replaces is flag, value, flag, value, ...: {self.replaces}")
		return dict(zip(self.replaces[::2], self.replaces[1::2]))

	def replaced(self, words: list) -> list:
		"""The base's command with this arm's values; a flag the base does not have once, or already has at this value, is refused."""
		out = list(words)
		for flag, value in self.new_values().items():
			if out.count(flag) != 1 or out[out.index(flag) + 1] == value:
				raise ValueError(f"{self.name}: the base has no other value of {flag} to replace with {value}")
			out[out.index(flag) + 1] = value
		return out

	def base_requires(self, require: list) -> list:
		"""The base's `require` with this arm's values."""
		new = self.new_values()
		return [f"{r.split(' ')[0]} {new[r.split(' ')[0]]}" if r.split(" ")[0] in new else r for r in require]

	def out_dir(self, base: BaseSettings, parent_dir: str) -> str:
		"""<logs>/ctrlSTORY/data/<registry arm>, <logs> being where the base's memories are."""
		logs = parent_dir.split("/ctrl", 1)[0]
		return f"{logs}/ctrl{self.story}/data/{self.registry(base)}"

	def command(self, base: BaseSettings, parent: list) -> list:
		"""The base's command with the arm's values, the arm's flags before its --out-dir, which is the arm's own."""
		again = [f for f in self.flag_names() if f in parent]
		if again:
			raise ValueError(f"{self.name}: the base already has {again}")
		if parent[-2] != "--out-dir":
			raise ValueError("the base's command must end with --out-dir DIR")
		return [*self.replaced(parent[:-2]), *self.flags, "--out-dir", self.out_dir(base, parent[-1])]

	def text(self, base: BaseSettings, parent: dict, lane: str) -> str:
		"""The spec file, from the base's parsed spec of the same lane."""
		e, line, arm, inv = parent["experiment"], parent["lineage"], parent["arm"][0], parent["invariants"]
		if sorted(int(q.split(":")[1]) for q in e["queue"]) != sorted(LANES[lane]):
			raise ValueError(f"the base's lane {lane} flies {e['queue']}, expected seeds {LANES[lane]}")
		new_id = self.id + base.suffix
		return "\n".join([
			f"# CTRL-{self.story} ({e['prereg']} section 49), lane {lane}: {self.change}, on {e['story']}'s base; every other flag is {base.spec}_{lane}.toml's.",
			f"# Written by wnn.control_bench.experiment.write_arm_specs from experiments/controller/r3b_arms.toml: change it there. No VAL read; scripts/r3b_arms.sh {self.story} {lane} trains it and reads TEST.",
			"", "[experiment]", f'story = "CTRL-{self.story}"', f'log_tag = "{self.tag}{base.suffix.upper()}{lane.upper()}"', f"kind = {quoted(e['kind'])}", f"prereg = {quoted(e['prereg'])}",
			f"abi = {e['abi']}", "slots = 2", f"queue = {values(f'{new_id}:{s}' for s in LANES[lane])}", f"need_gb = {e['need_gb']}", f"est_hours = {e['est_hours']}", "nice = 15",
			f"end_note = {quoted(self.change + ', ' + e['end_note'])}",
			"", "[lineage]", f"parent_abi = {line['parent_abi']}", f"mode = {quoted(line['mode'])}", f"tree = {quoted(line['tree'])}",
			"", "[[arm]]", f"id = {quoted(new_id)}", f"registry_arm = {quoted(self.registry(base))}", f"what = {quoted('R3-B on ' + e['story'] + "'" + 's base with ' + self.what)}",
			f"command = {values(self.command(base, arm['command']))}",
			"", "[invariants]", f"require = {values([*self.base_requires(inv['require']), *self.requires()])}", f"forbid = {values(f for f in inv['forbid'] if f not in self.flag_names())}", ""])
