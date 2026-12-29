"""What the queued R3-B arms (CTRL-208, 209, 211, 212, 216) take from their base: [base] of experiments/controller/r3b_arms.toml. The flight conditions are not
here: they are in the base's own spec, so an arm cannot differ from its base in them (docs/ctrl170_prereg.md section 49)."""
import re
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class BaseSettings:
	spec: str       # stem of the base's spec files, <spec>_a.toml and <spec>_b.toml in experiments/controller
	suffix: str     # letters added to every arm id and log tag, so no name of an earlier base comes back
	site: str       # folder of the unpacked ram_controller wheel, for the trainings and the reads
	reader: str     # module of the TEST read of one memory; takes --arm --seed --artifact --name --task hold|15|5.5|3.5 --out-dir
	read_tag: str   # how the reader names its cell: <name>__<read_tag>+pos-mocap__10s and <name>__track_<read_tag>+pos-mocap_fig8_T<T>

	def missing(self) -> list:
		return [f"[base] {f.name}" for f in fields(self) if not getattr(self, f.name)]

	def check(self) -> None:
		if not re.fullmatch(r"[a-z]{1,3}", self.suffix):
			raise ValueError(f"suffix {self.suffix!r}: one to three small letters")
