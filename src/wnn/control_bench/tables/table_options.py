"""TableOptions: the typed options of one controller table read (the CLI flags of scripts/ctrl_seed_table.py, CTRL-124).
The dashboard importer builds them directly; the CLI builds them from argparse."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TableOptions:
	log: str                      # runs.log path
	arm: tuple = ()               # ("LABEL=regex-on-tag with {s}", ..); empty = the experiment's default arms
	seeds: str = ""               # "1-10" / "1,3,5"; empty = the experiment's default
	experiment: str = ""          # "" (runs.log END lines) | "all-in" | "track"
	horizon: float = None         # all-in episode seconds (None = the experiment's own)
	legacy_l2b: bool = False
	style: str = "box"            # runs.log tables: box | pair | arms
	ref: tuple = ()               # runs.log tables: ("LABEL=stable,err,steady,pos,fails", ..)
	delta: tuple = ()             # runs.log tables: ("X:Y", ..)
	wide: bool = False
	pos_sensor: str = ""          # e.g. "mocap" (CTRL-100)
	focus: str = ""               # comma list of arm labels for the PER SEED table
	cell: str = ""                # track: nom | all
	track_T: str = ""             # track: comma list of periods
	track_split: bool = False
	track_seeds: bool = False
	track_shapes: str = ""        # track (CTRL-146): comma list of path-task shape reads, appended after the figure tables
	full_kb: bool = False         # all-in summary: KB = the memory with addresses and wiring (full_memory.py), not the cells alone
	split: str = ""               # which teacher-free reads (teacher_free_source.py): "" = the first TEST read | "r3-no-error" | "r3-test" | "val" (tuning, internal)

	@classmethod
	def from_args(cls, a) -> "TableOptions":
		return cls(log=a.log, arm=tuple(a.arm or ()), seeds=a.seeds or "", experiment=a.experiment or "",
			horizon=a.horizon, legacy_l2b=a.legacy_l2b, style=a.style, ref=tuple(a.ref), delta=tuple(a.delta), wide=a.wide,
			pos_sensor=a.pos_sensor or "", focus=a.focus or "", cell=a.cell or "", track_T=a.track_T or "",
			track_split=a.track_split, track_seeds=a.track_seeds, track_shapes=a.track_shapes or "",
			split=a.split or "", full_kb=a.full_kb)
