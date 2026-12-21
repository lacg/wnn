"""ExperimentSpec: one controller experiment as typed data, read from a TOML file (experiments/controller/<story>.toml).

The parts (ArmSpec, LineageSpec, ScoringSpec, ScoreEntry) are tightly-coupled pieces of ONE spec and live here
together (CLAUDE.md's one-class-per-file exception for tightly-coupled helpers). The format is documented in
docs/wnn7_controller_tooling_architecture.md §5.
"""
import tomllib
from dataclasses import dataclass
from pathlib import Path

LINEAGE_MODES = ("tree", "determinism")
KINDS = ("phased_ga", "teacher_free")   # CTRL-170: teacher_free = each run is ONE control_bench module command
ORDERS = ("seed-major", "arm-major")
LEGACY_SEED_BASE = 31337000   # s<N> = 31337000 + N, the controller seed convention (reference_controller_run_naming)
LEGACY_SEED_SPAN = 100000     # seed_base may not land within this of the legacy base: s1..s100 000 of the old convention
MAX_SLOTS = 2                 # the box's heavy-runner ceiling (feedback_max_two_heavy_runners)
STAGE_KINDS = ("track", "allin", "allin_pos", "probe", "sat", "sat_pair", "satobs", "hold_trace")


@dataclass(frozen=True)
class ArmSpec:
	id: str                       # the short arm name in the queue ("trl2r")
	registry_arm: str             # its registry arm ("l2bnmp_mocap_trl2r"); controller id = <registry_arm>_s<N>
	what: str                     # the hypothesis, printed on START
	replace: tuple = ()           # ((flag, (values..)), ..): flag present exactly once in the parent; values replaced
	add: tuple = ()               # ((flag, (values..)), ..): flag absent from the parent; appended in order
	remove: tuple = ()            # (flag, ..): flag present exactly once in the parent; dropped with its values
	allow_ec: tuple = ()          # EpisodeConfig fields the arm's flags may change vs the parent
	allow_ctbr: tuple = ()        # resolved ctbr-dict keys the arm's flags may change (CTRL-155: absolute_banks)
	pair: str = ""                # registry arm of the probe / SAT partner (default: the parent arm)
	command: tuple = ()           # kind teacher_free: (module, args..) with {seed}; the run IS this command


@dataclass(frozen=True)
class LineageSpec:
	parent_abi: int
	mode: str                     # "tree" (same ABI: HEAD:src/wnn/control pinned) | "determinism" (ABI move)
	tree: str = ""                # mode tree: the pinned HEAD:src/wnn/control
	ref_site: str = ""            # mode determinism: the parent ABI's unpacked ram_controller site dir
	ref_src: str = ""             # mode determinism: the parent's src tree (the dir containing `wnn`)
	new_site: str = ""            # optional: an unpacked new wheel (else the installed one)
	gate_seed: int = 1            # the gate base = the parent's s<gate_seed> .out


@dataclass(frozen=True)
class ScoringSpec:
	pos_sensor: str = "mocap"
	threads: int = 2
	stages: tuple = ()            # e.g. ("track:all", "track:nom", "allin", "allin_pos", "probe", "sat", ...)
	periods: tuple = (15.0, 5.5, 3.5)
	probe_periods: tuple = (15.0, 5.5, 3.5)
	sat_T: float = 3.5
	hold_trace_units: int = 3


@dataclass(frozen=True)
class ScoreEntry:
	"""A score-only controller (a rival / an MLP head): no training, only scoring stages."""
	id: str
	stages: tuple
	threads: int = 2
	wait_for: str = ""            # a runs.log line that must exist first (e.g. the head's TRAIN done line)
	env: tuple = ()               # ((name, value), ..) added to every step of this entry (e.g. OMP_NUM_THREADS)


@dataclass(frozen=True)
class RivalSpec:
	"""CTRL-167: a rival TRAINED per seed beside the WNN arms (MLP / SF-PPO paired heads). Rival sN is one command, started
	in the driver's light lane once its paired arm's sN is .done; on rc=0 its id is scored with `stages`."""
	id: str                       # the rival's name in the spec ("psc5")
	cid: str                      # its scorable controller id, with {seed} ("mlppsc5_s{seed}", registry/mlp_ids.py)
	after: str                    # the arm id whose sN must be .done (the trainer reads that run's argv)
	command: tuple                # (module, args..) with {seed}; run as python -u -m <module> <args>
	seeds: tuple                  # the seeds it trains (default: the experiment's seeds)
	stages: tuple                 # its scoring stages (default: [scoring] stages)
	what: str = ""
	threads: int = 2
	env: tuple = ()               # ((name, value), ..) for the training and scoring steps
	after_rivals: tuple = ()      # rival ids whose EVERY seed must be .done first (CTRL-168: pick after the s1-s3 grid)
	requires: tuple = ()          # file names in the payload dir of the id that must exist first (the B1 pick file)
	score_ids: tuple = None       # ids scored on rc=0, {seed} allowed; None = (cid,); () = nothing (the VAL-only grid)
	gpu: bool = False             # starts only while no IDS flow runs (the B2 GPU job)

	def controller_id(self, s: int) -> str:
		return self.cid.format(seed=int(s))

	def scored_ids(self, s: int) -> tuple:
		ids = (self.cid,) if self.score_ids is None else self.score_ids
		return tuple(k.format(seed=int(s)) for k in ids)

	def argv(self, python: str, s: int) -> list:
		return [python, "-u", "-m", self.command[0]] + [a.format(seed=int(s)) for a in self.command[1:]]


@dataclass(frozen=True)
class ExperimentSpec:
	story: str
	log_tag: str
	prereg: "str | tuple"         # one path, or one per lever (preregs())
	abi: int
	parent_arm: str
	arms: tuple
	queue: tuple                  # ((arm id, seed), ..) in flight order
	lineage: LineageSpec
	scoring: ScoringSpec
	controllers: tuple = ()       # ScoreEntry, ..
	need_gb: float = 10.0
	nice: int = 5
	est_hours: float = 1.0
	end_note: str = "in-run TEST"   # the bracket text of the END line
	require: tuple = ()           # substrings every arm argv must carry (the old common_checks)
	forbid: tuple = ()            # flags no arm argv may carry
	path: str = ""
	kind: str = "phased_ga"       # KINDS: phased_ga = flown parent argv + flag delta; teacher_free = arm commands
	parent_seed: int = 0          # [parent] seed: build EVERY seed from the parent's flown s<seed> (new seeds of a flown
	                              # recipe: only --seed and the tag move); 0 = the parent's same seed (the default)
	seed_base: int = 0            # CTRL-167 [experiment] seed_base: run s<N> flies --base-seed seed_base + N (a FRESH seed set);
	                              # 0 = the controller convention LEGACY_SEED_BASE + N (every spec before CTRL-167)
	seed_token: str = ""          # CTRL-167: with seed_base, every registry arm starts '<token>_', so tags, controller ids and
	                              # every cache keyed by them can never meet an old s<N> of the same recipe
	rivals: tuple = ()            # CTRL-167: RivalSpec, .. (trained seed-major beside the arms, one at a time, light lane)
	slots: int = 1                # CTRL-167: heavy runners (phased_ga + teacher-free + IDS flow_runner) the queue may fill;
	                              # 1 = one run at a time, the driver's behaviour before CTRL-167

	def seed_of(self, s: int) -> int:
		"""The --base-seed of run s<N>."""
		return (self.seed_base or LEGACY_SEED_BASE) + int(s)

	def preregs(self) -> tuple:
		"""The prereg paths: `prereg` is one path or a list of them (one per lever)."""
		if not self.prereg:
			return ()
		return (self.prereg,) if isinstance(self.prereg, str) else tuple(self.prereg)

	def arm(self, arm_id: str) -> ArmSpec:
		return {a.id: a for a in self.arms}[arm_id]


def _flag_ops(rows) -> tuple:
	return tuple((r[0], tuple(str(v) for v in r[1:])) for r in rows)


def _arm(d: dict) -> ArmSpec:
	return ArmSpec(id=d["id"], registry_arm=d["registry_arm"], what=d.get("what", ""), replace=_flag_ops(d.get("replace", [])),
	               add=_flag_ops(d.get("add", [])), remove=tuple(d.get("remove", [])), allow_ec=tuple(d.get("allow_ec", [])),
	               allow_ctbr=tuple(d.get("allow_ctbr", [])), pair=d.get("pair", ""),
	               command=tuple(str(x) for x in d.get("command", [])))


def _queue(e: dict, arms: tuple) -> tuple:
	if "queue" in e:
		q = tuple((x.split(":")[0], int(x.split(":")[1])) for x in e["queue"])
	else:
		seeds, ids = e.get("seeds", []), [a.id for a in arms]
		major = e.get("order", "seed-major")
		if major not in ORDERS:
			raise SystemExit(f"order {major!r} not in {ORDERS}")
		q = tuple((a, s) for s in seeds for a in ids) if major == "seed-major" else tuple((a, s) for a in ids for s in seeds)
	bad = [a for a, _ in q if a not in {x.id for x in arms}]
	if bad:
		raise SystemExit(f"queue names unknown arms {bad}")
	return q


def _prereg(raw):
	return tuple(raw) if isinstance(raw, list) else raw


def _stages(raw) -> tuple:
	for s in raw:
		base = s[:-len("+own")] if s.endswith("+own") else s   # CTRL-152: the own-law column of track / allin
		if base.split(":")[0] not in STAGE_KINDS or (base != s and base.split(":")[0] not in ("track", "allin")):
			raise SystemExit(f"scoring stage {s!r}: kind not in {STAGE_KINDS}")
	return tuple(raw)


def _check_seeds(seed_base: int, seed_token: str, parent_seed: int, arms: tuple) -> None:
	"""A fresh seed set (CTRL-167) is refused unless it can never collide with the legacy one: a base away from
	31337000 + N, the parent's flown seed pinned as the template, and a token that heads every registry arm."""
	if not seed_base:
		if seed_token:
			raise SystemExit(f"experiment.seed_token {seed_token!r} without experiment.seed_base")
		return
	if seed_base < 0 or abs(seed_base - LEGACY_SEED_BASE) < LEGACY_SEED_SPAN:
		raise SystemExit(f"experiment.seed_base {seed_base}: must be >= 0 and at least {LEGACY_SEED_SPAN} away from the legacy "
		                 f"base {LEGACY_SEED_BASE}")
	if not parent_seed:
		raise SystemExit("experiment.seed_base needs [parent] seed (the flown template the fresh seeds are built from)")
	if not seed_token or not seed_token.isalnum():
		raise SystemExit(f"experiment.seed_base needs an alphanumeric experiment.seed_token (got {seed_token!r})")
	bad = [a.registry_arm for a in arms if not a.registry_arm.startswith(f"{seed_token}_")]
	if bad:
		raise SystemExit(f"registry arms {bad} do not start with the seed token '{seed_token}_'")


def _rivals(d: dict, arms: tuple, seeds: tuple, stages: tuple) -> tuple:
	out = []
	for r in d.get("rival", []):
		rv = RivalSpec(id=r["id"], cid=r["cid"], after=r["after"], command=tuple(str(x) for x in r["command"]),
		               seeds=tuple(int(x) for x in r.get("seeds", seeds)), stages=_stages(r.get("stages", stages)),
		               what=r.get("what", ""), threads=int(r.get("threads", 2)),
		               env=tuple((k, str(v)) for k, v in r.get("env", {}).items()),
		               after_rivals=tuple(r.get("after_rivals", [])), requires=tuple(r.get("requires", [])),
		               score_ids=tuple(r["score_ids"]) if "score_ids" in r else None, gpu=bool(r.get("gpu", False)))
		if rv.after not in {a.id for a in arms}:
			raise SystemExit(f"rival {rv.id}: after {rv.after!r} is not an arm of the spec")
		if "{seed}" not in rv.cid:
			raise SystemExit(f"rival {rv.id}: cid must carry {{seed}}")
		unknown = [x for x in rv.after_rivals if x not in {o.id for o in out}]
		if unknown:
			raise SystemExit(f"rival {rv.id}: after_rivals {unknown} are not EARLIER rivals of the spec")
		out.append(rv)
	return tuple(out)


def _slots(e: dict) -> int:
	n = int(e.get("slots", 1))
	if not 1 <= n <= MAX_SLOTS:
		raise SystemExit(f"experiment.slots {n}: must be 1..{MAX_SLOTS} (the heavy-runner ceiling)")
	return n


def load(path: str) -> ExperimentSpec:
	d = tomllib.loads(Path(path).read_text())
	e, lin, sc = d["experiment"], d.get("lineage", {}), d.get("scoring", {})
	arms = tuple(_arm(a) for a in d.get("arm", []))
	kind = e.get("kind", "phased_ga")
	if kind not in KINDS:
		raise SystemExit(f"experiment.kind {kind!r} not in {KINDS}")
	if arms and (kind == "teacher_free") != all(a.command for a in arms):
		raise SystemExit(f"experiment.kind {kind!r}: every arm needs a `command` exactly when the kind is teacher_free")
	seed_base, seed_token = int(e.get("seed_base", 0)), str(e.get("seed_token", ""))
	_check_seeds(seed_base, seed_token, int(d.get("parent", {}).get("seed", 0)), arms)
	if lin and lin.get("mode") not in LINEAGE_MODES:
		raise SystemExit(f"lineage.mode {lin.get('mode')!r} not in {LINEAGE_MODES}")
	return ExperimentSpec(
		story=e["story"], log_tag=e["log_tag"], prereg=_prereg(e.get("prereg", "")), abi=int(e["abi"]),
		parent_arm=d.get("parent", {}).get("arm", ""), parent_seed=int(d.get("parent", {}).get("seed", 0)), arms=arms, queue=_queue(e, arms) if arms else (),
		lineage=LineageSpec(**{k: v for k, v in lin.items()}) if lin else LineageSpec(parent_abi=int(e["abi"]), mode="tree"),
		scoring=ScoringSpec(**{**sc, **{k: tuple(sc[k]) for k in ("periods", "probe_periods") if k in sc},
		                       "stages": _stages(sc.get("stages", []))}),
		controllers=tuple(ScoreEntry(id=c["id"], stages=_stages(c["stages"]), threads=int(c.get("threads", 2)),
		                             wait_for=c.get("wait_for", ""), env=tuple((k, str(v)) for k, v in c.get("env", {}).items()))
		                  for c in d.get("controller", [])),
		need_gb=float(e.get("need_gb", 10.0)), nice=int(e.get("nice", 5)), est_hours=float(e.get("est_hours", 1.0)),
		end_note=e.get("end_note", "in-run TEST"),
		require=tuple(d.get("invariants", {}).get("require", [])), forbid=tuple(d.get("invariants", {}).get("forbid", [])),
		kind=kind, seed_base=seed_base, seed_token=seed_token, slots=_slots(e),
		rivals=_rivals(d, arms, tuple(int(x) for x in e.get("seeds", [])), tuple(sc.get("stages", []))),
		path=str(Path(path).resolve()))   # absolute: spawn_scoring runs its child with cwd=/tmp

