"""ExperimentDriver: THE generic controller experiment driver (WNN-7). One instance per spec file.

Per run (queue order): stop files -> parent ended rc=0 -> argv = flown parent + the arm's flag delta (arm_argv) ->
invariants + resolve check (resolve_check) -> no other phased_ga alive -> memory -> ABI and .so sha unchanged ->
lineage verdict (lineage_gate) -> registry entry (BEFORE the run: scorable the moment it ends) -> START -> phased_ga ->
END (the line ctrl_seed_table parses) -> on rc=0: .done + its scoring in its OWN background flow, right away.
Score-only entries ([[controller]]) are scored in order. The driver never commits, never moves main, never pushes.
"""
import dataclasses as dc
import glob
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

from wnn.control_bench.experiment import arm_argv as AA
from wnn.control_bench.experiment import host_guard as H
from wnn.control_bench.experiment import lineage_gate as LG
from wnn.control_bench.experiment import resolve_check as RC
from wnn.control_bench.experiment.rival_lane import RivalLane
from wnn.control_bench.experiment import scoring_plan as SP
from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.registry.run_registry import RunRegistry

# A frozen prereg's status line: '**Status: FROZEN' followed by a space, '*' or '(' (NOT 'FROZEN-READY').
FROZEN_STATUS = re.compile(r"^\*\*Status: FROZEN(?![-\w])", re.M)

ROW_FIELDS = re.compile(r"stable=[^ ]+  err=[^ ]+  steady=[^ ]+|alt=[^ ]+|pos=[^ ]+|pos_hold=[^ ]+|dz_hold=[^ ]+|stable_fail=[^ ]+")
SUMMARY = {   # which output lines of each scorer the runs.log line keeps
	SP.TRACK: re.compile(r"^\[track\]"), SP.ALLIN: re.compile(r"^\[allin\]"),
	SP.ALLIN_POS: re.compile(r"^\[allin-pos\] .*pos\(non-failed\)|Error|allin_pos:"),
	SP.FAIL_PROBE: re.compile(r"^==|WHEN|SPLIT|H1 |PAIRED|failprobe\]"), SP.SAT: re.compile(r"^\[satprobe\] \S+ (all|nom) T=|^\[satprobe\] \S+ obs ->|Error"),
	SP.HOLD_TRACE: re.compile(r"^\[holdtrace\] (gate|FAIL|STABLE)|GATE FAIL|Error"),
}


class ExperimentDriver:
	def __init__(self, spec, paths: BenchPaths = None, dry: bool = False, sink=None):
		self.spec, self.P, self.dry = spec, paths or BenchPaths.from_env(), dry
		self.R = RunRegistry(self.P.registry)
		self.out_dir = self.P.story_dir(spec.story)
		self.scorers = []
		self.sink = sink   # CTRL-124: a DashboardSink (--flow-id) — every log line also goes to that flow; None = off
		self.rivals = RivalLane(self)   # CTRL-167: the [[rival]] trainings (a no-op without them)

	# --- naming ---------------------------------------------------------------------------------------------------
	def parent_tag(self, s: int) -> str:
		return self.R.tag(self.spec.parent_arm, self.spec.parent_seed or s)

	def arm_ops(self, arm_id: str, s: int):
		"""The arm's flag delta for seed s. With [parent] seed pinned, the run is the parent's flown s<seed> argv with
		--base-seed moved to this seed (spec.seed_of: 31337000 + s, the controller seed convention, or CTRL-167's
		seed_base + s, a fresh set) on top of the arm's own flags."""
		a = self.spec.arm(arm_id)
		if not self.spec.parent_seed:
			return a
		return dc.replace(a, replace=a.replace + (("--base-seed", (str(self.spec.seed_of(s)),)),))

	def tag(self, arm_id: str, s: int) -> str:
		"""A run that already ENDED rc=0 keeps its registry tag (it may have flown on an older ABI); a run still to fly
		gets the parent's tag with the flying ABI and the arm name (arm_argv.arm_tag)."""
		a = self.spec.arm(arm_id)
		if a.registry_arm in self.R.arms():
			flown = self.R.tag(a.registry_arm, s)
			if (self.P.runs / f"{flown}.done").exists():
				return flown
		return AA.arm_tag(self.parent_tag(s), self.spec.parent_arm, a.registry_arm, self.spec.abi, s)

	def cid(self, arm_id: str, s: int) -> str:
		return f"{self.spec.arm(arm_id).registry_arm}_s{s}"

	def pair_cid(self, arm_id: str, s: int) -> str:
		return f"{self.spec.arm(arm_id).pair or self.spec.parent_arm}_s{s}"

	# --- environment ------------------------------------------------------------------------------------------------
	def child_env(self, extra=()) -> dict:
		site = os.environ.get("WNN_CTRL_SITE")   # an unpacked wheel (gates, scratch re-scores); unset in production
		env = {**os.environ, "PYTHONPATH": ":".join(x for x in (site, str(self.P.src)) if x), "WNN_CONTROLLER_GPU_EVAL": "0"}
		env.pop("TRACK_UNITS", None)   # never a smoke unit cap in a driver
		return {**env, **dict(extra)}

	def train_env(self) -> dict:
		"""phased_ga's env: the GPU scorer, as every flown parent had (the old queue scripts never set
		WNN_CONTROLLER_GPU_EVAL). --select-tail needs it: the per-episode rows are GPU-scorer only. The CPU
		setting in child_env() is for the post-run scorers alone."""
		env = self.child_env()
		env.pop("WNN_CONTROLLER_GPU_EVAL", None)
		return env

	def log(self, msg: str) -> None:
		line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
		if not self.dry:
			with open(self.P.runs_log, "a") as f:
				f.write(line + "\n")
		print(line, flush=True)
		if self.sink is not None:
			self.sink.log(line)   # best effort: a dashboard outage never stops a flight

	def abort(self, why: str) -> None:
		self.log(f"{self.spec.log_tag} ABORT: {why}")
		raise SystemExit(f"{self.spec.log_tag} ABORT: {why}")

	# --- argv -------------------------------------------------------------------------------------------------------
	def build(self, arm_id: str, s: int) -> list:
		ptag, tag = self.parent_tag(s), self.tag(arm_id, s)
		if not (self.P.runs / f"{ptag}.done").exists():
			self.abort(f"{arm_id} s{s}: the parent {ptag} has not ended rc=0")
		toks = AA.build(str(self.P.run_out(ptag)), ptag, tag, self.arm_ops(arm_id, s), str(self.P.logs))
		self.check_invariants(arm_id, s, toks)
		return toks

	def check_invariants(self, arm_id: str, s: int, toks: list) -> None:
		line = " ".join(toks) + " "
		missing = [t for t in self.spec.require if t not in line]
		present = [f for f in self.spec.forbid if f in toks]
		if missing or present:
			self.abort(f"{arm_id} s{s}: invariants broken: missing {missing}, forbidden {present}")

	def resolve_problem(self, arm_id: str, s: int, toks: list) -> str:
		from wnn.control._accel import require_accel   # lazy: the driver's pure parts load without a wheel
		parent = AA.flown_argv(str(self.P.run_out(self.parent_tag(s))))
		why = RC.check_arm(parent, toks, self.arm_ops(arm_id, s))
		return why or RC.kernel_problem(*RC.kernel_dims(toks), require_accel())

	# --- scoring ----------------------------------------------------------------------------------------------------
	def run_steps(self, k: str, pair: str, stages: tuple, threads: int, env: tuple = ()) -> list:
		return [dc.replace(st, env=st.env + env) for st in SP.steps(k, pair, stages, self.spec.scoring, threads)]

	def describe_step(self, st) -> str:
		env = " ".join(f"{n}={v}" for n, v in st.env)
		return f"{env + ' ' if env else ''}{shlex.join(st.argv('python'))}"

	def execute(self, st) -> str:
		p = subprocess.run(st.argv(self.P.python), cwd="/tmp", env=self.child_env(st.env), capture_output=True, text=True)
		out = p.stdout + p.stderr
		keep = [re.sub(r" +", " ", l.strip()) for l in out.splitlines() if SUMMARY[st.module].search(l)]
		tail = "" if p.returncode == 0 else " " + " ".join(out.splitlines()[-3:])[:500]
		return f"rc={p.returncode}: {';'.join(keep)[:1100]}{tail}"

	def hold_fail_units(self, k: str) -> list:
		f = glob.glob(str(self.P.allin_data / f"{k}__all+pos-{self.spec.scoring.pos_sensor}-*__10s.npz"))
		if len(f) != 1:
			return []
		import numpy as np
		u = sorted(((int(r[4]), int(r[0])) for r in np.load(f[0])["units"] if int(r[4]) > 0), reverse=True)
		return [x for _, x in u[: self.spec.scoring.hold_trace_units]]

	def score(self, k: str, pair: str, tag: str, stages: tuple, threads: int, env: tuple = ()) -> None:
		"""Every stage of one controller, in order, inside the shared scoring slot; one runs.log line per step."""
		with H.run_slot(self.P.scoring_lock):
			for st in self.run_steps(k, pair, stages, threads, env):
				self.score_step(k, tag, st, threads)

	def score_step(self, k: str, tag: str, st, threads: int) -> None:
		if st.label != "HOLDTRACE":
			return self.log(f"{self.spec.log_tag} {st.label} {tag} {st.note}: {self.execute(st)}")
		for ht in SP.hold_trace_steps(k, self.hold_fail_units(k), self.spec.scoring, threads):
			self.log(f"{self.spec.log_tag} HOLDTRACE {ht.note}: {self.execute(ht)}")

	def score_stagewise(self, k: str, stages: tuple, threads: int, env: tuple) -> None:
		"""A rival: the slot is taken stage by stage, so a run that finished meanwhile is scored first (CTRL-183)."""
		for st in self.run_steps(k, "", stages, threads, env):
			with H.rival_slot(self.P.scoring_lock):
				self.score_step(k, k, st, threads)

	def score_run(self, arm_id: str, s: int) -> None:
		self.score(self.cid(arm_id, s), self.pair_cid(arm_id, s), self.tag(arm_id, s), self.spec.scoring.stages,
		           self.spec.scoring.threads)

	def score_controllers(self) -> None:
		for e in self.spec.controllers:
			while e.wait_for and e.wait_for not in self.P.runs_log.read_text(errors="replace"):
				time.sleep(120)
			self.score(e.id, "", e.id, e.stages, e.threads, e.env)
		self.log(f"{self.spec.log_tag} DONE score-only [{' '.join(e.id for e in self.spec.controllers)}]")

	def score_rival(self, rival_id: str, s: int) -> None:
		r = {x.id: x for x in self.spec.rivals}[rival_id]
		for k in r.scored_ids(s):
			self.score_stagewise(k, r.stages, r.threads, r.env)

	def spawn_rival_scoring(self, r, s: int) -> None:
		self.spawn(["--score-rival", f"{r.id}:{s}"], f"score_{r.controller_id(s)}.out")

	def spawn_scoring(self, arm_id: str, s: int) -> None:
		self.spawn(["--score-run", f"{arm_id}:{s}"], f"score_{arm_id}_s{s}.out")

	def spawn(self, what: list, out_name: str) -> None:
		cmd = [self.P.python, "-m", "wnn.control_bench.experiment", self.spec.path] + what
		log = open(self.out_dir / out_name, "a")
		self.scorers.append(subprocess.Popen(cmd, cwd="/tmp", env=self.child_env(), stdout=log, stderr=subprocess.STDOUT,
		                                     start_new_session=True))

	# --- flying -----------------------------------------------------------------------------------------------------
	def register(self, arm_id: str, s: int, tag: str) -> None:
		a = self.spec.arm(arm_id)
		src = f"{self.spec.story} driver ({Path(self.spec.path).name})"
		pattern = tag[: -len(str(s))] + "{s}"
		if a.registry_arm not in self.R.arms():
			self.R.ensure_arm(a.registry_arm, pattern, self.declared_seeds(arm_id), src)
		self.R.ensure_seed(a.registry_arm, s, tag, src)

	def declared_seeds(self, arm_id: str) -> list:
		"""The seeds a new registry arm declares: s1..s10 (the old default) and every seed this spec queues for it."""
		return sorted(set(range(1, 11)) | {s for a, s in self.spec.queue if a == arm_id})

	def wait_host(self, tag: str) -> None:
		"""slots 1: no other controller run alive (the old rule). slots N (CTRL-167): fewer than N heavy runners, the
		IDS worker's running flow counted, so a held IDS queue lends its slot and a running IDS flow takes it back."""
		while (H.controller_run_alive() if self.spec.slots == 1 else H.heavy_runners() >= self.spec.slots):
			self.rivals.tick()
			time.sleep(30)
		warned = False
		while H.avail_gb() < self.spec.need_gb:
			if not warned:
				self.log(f"{self.spec.log_tag} WAIT-MEM {tag}: available {H.avail_gb():.0f} GB < {self.spec.need_gb:g} GB; the controller yields to the IDS worker")
				warned = True
			time.sleep(300)

	def check_build(self, so_sha: str, tag: str) -> None:
		env = self.child_env()
		if H.abi_now(self.P.python, env) != f"{self.spec.abi} {self.spec.abi}":
			self.abort(f"not ABI {self.spec.abi} (before {tag}): {H.abi_now(self.P.python, env)}")
		if H.so_sha(self.P.python, env) != so_sha:
			self.abort(f"the ram_controller .so changed under the queue (before {tag})")
		why = LG.verdict(self.P, self.spec, so_sha)
		if why:
			self.abort(f"lineage gate (before {tag}): {why}")

	def start(self, arm_id: str, s: int, toks: list, so_sha: str):
		"""Wait for the host, check the build, register, log START and launch phased_ga; returns (tag, Popen)."""
		tag, ptag, a = self.tag(arm_id, s), self.parent_tag(s), self.arm_ops(arm_id, s)
		self.wait_host(tag)
		self.check_build(so_sha, tag)
		self.register(arm_id, s, tag)
		flags = " ".join(f"{f} {' '.join(v)}" for f, v in a.replace + a.add) + "".join(f" -{f}" for f in a.remove)
		self.log(f"START {tag} [{self.spec.log_tag} {a.what}] (ABI {self.spec.abi}, seed {self.spec.seed_of(s)}, ~{self.spec.est_hours:g} h, "
		         f"avail {H.avail_gb():.0f} GB; recipe = flown {ptag} + '{flags}')")
		with open(self.P.run_out(tag), "w") as f:   # the child keeps its own descriptor
			proc = subprocess.Popen(["nice", "-n", str(self.spec.nice), "/usr/bin/time", "-l", self.P.python, "-u", "-m",
			                         "wnn.control.phased_ga"] + toks, cwd=str(self.P.repo), env=self.train_env(),
			                        stdout=f, stderr=subprocess.STDOUT)
		return tag, proc

	def land(self, arm_id: str, s: int, tag: str, rc: int) -> None:
		"""A run's END line; on rc=0 its .done and its scoring flow."""
		out = self.P.run_out(tag)
		self.log(f"END {tag} rc={rc} maxrss={rss_of(out)} wall={wall_of(out)} [{self.spec.end_note}] {row(out)}")
		if rc == 0:
			self.done_marker(tag).touch()
			self.spawn_scoring(arm_id, s)

	def fly(self, arm_id: str, s: int, toks: list, so_sha: str) -> int:
		tag, proc = self.start(arm_id, s, toks, so_sha)
		while self.spec.rivals and proc.poll() is None:   # CTRL-167: the rival lane flies beside the run
			self.rivals.tick()
			time.sleep(30)
		rc = proc.wait()
		self.land(arm_id, s, tag, rc)
		return rc

	def reap(self, flying: list, block: bool) -> list:
		"""Land every finished run of `flying` [(arm, s, tag, proc)]; with block, wait until at least one finished."""
		while True:
			left = []
			for arm_id, s, tag, proc in flying:
				if proc.poll() is None:
					left.append((arm_id, s, tag, proc))
				else:
					self.land(arm_id, s, tag, proc.returncode)
			if not block or len(left) < len(flying) or not left:
				return left
			self.rivals.tick()
			time.sleep(30)

	def done_marker(self, tag: str) -> Path:
		return self.P.runs / f"{tag}.done"

	def stopped(self, s: int) -> str:
		if (self.out_dir / "stop").exists():
			return "stop"
		for st in self.out_dir.glob("stop_after_s*"):
			if s > int(st.name.rsplit("_s", 1)[1]):
				return st.name
		return ""

	def run_queue(self) -> None:
		so_sha = H.so_sha(self.P.python, self.child_env())
		q = " ".join(f"{a}:{s}" for a, s in self.spec.queue)
		self.log(f"{self.spec.log_tag} armed (pid {os.getpid()}, {Path(self.spec.path).name}): {self.spec.story}, queue [{q}], "
		         f"ABI {self.spec.abi} (.so {so_sha}), lineage {self.spec.lineage.mode}, slots {self.spec.slots}")
		flying = []   # slots > 1 (CTRL-167): [(arm, s, tag, Popen)] still in the air
		try:
			flying = self.fly_queue(q, so_sha, flying)
		finally:      # an abort mid-queue still lands (END line, .done, scoring) every run already in the air
			while flying:
				flying = self.reap(flying, block=True)
			self.rivals.finish()
		self.rivals.drain()   # CTRL-167: the rivals whose paired runs are done
		for p in self.scorers:
			p.wait()
		self.log(f"{self.spec.log_tag} DONE queue [{q}]")

	def overlaps(self) -> bool:
		"""Whether this queue keeps several of its OWN runs in the air (slots N); slots also bounds the box (wait_host)."""
		return self.spec.slots > 1

	def fly_queue(self, q: str, so_sha: str, flying: list) -> list:
		"""Every queued run in order; slots 1 flies each to its END, slots N keeps up to N in the air."""
		for arm_id, s in self.spec.queue:
			tag = self.tag(arm_id, s)
			if self.done_marker(tag).exists():
				continue
			self.rivals.tick()
			why = self.stopped(s)
			if why:
				self.log(f"{self.spec.log_tag} STOPPED before {tag} ({why}); queue [{q}]")
				break
			toks = self.build(arm_id, s)
			if not self.overlaps():
				self.fly(arm_id, s, toks, so_sha)
				continue
			flying[:] = self.wait_slot(flying)
			flying.append((arm_id, s) + self.start(arm_id, s, toks, so_sha))
		return flying

	def wait_slot(self, flying: list) -> list:
		"""slots N: land finished runs until ours are < N and the box has < N heavy runners (an IDS flow counts)."""
		flying = self.reap(flying, block=len(flying) >= self.spec.slots)
		while H.heavy_runners() >= self.spec.slots:
			self.rivals.tick()
			time.sleep(30)
			flying = self.reap(flying, block=False)
		return flying

	def preflight(self) -> None:
		"""A LIVE start: every prereg committed, clean and FROZEN, together naming every arm flag; the spec committed
		and clean. (A spec lists one prereg per lever when its arms are separate stories, CTRL-127.)"""
		problems = self.prereg_problems()
		if problems:
			self.abort(problems[0])

	def prereg_problems(self) -> list:
		"""Every reason a LIVE start would refuse, in check order (the dry run prints them all, the live run aborts on
		the first). FROZEN means the status line says exactly FROZEN: a 'FROZEN-READY' draft is not frozen."""
		repo, sp = str(self.P.repo), self.spec
		problems = [p for path in sp.preregs() for p in self.prereg_state(repo, path)]
		texts = [(self.P.repo / path).read_text() for path in sp.preregs()]
		problems += [f"no prereg of {list(sp.preregs())} names '{flag}'" for flag in self.arm_flags()
		             if texts and not any(flag in t for t in texts)]
		rel = os.path.relpath(sp.path, repo)
		if not H.committed_clean(repo, rel):
			problems.append(f"spec {rel} is not committed and clean")
		return problems

	def arm_flags(self) -> list:
		return [f"{f} {' '.join(v)}" for a in self.spec.arms for f, v in a.replace + a.add]

	def prereg_state(self, repo: str, path: str) -> list:
		text = (self.P.repo / path).read_text()
		if not H.committed_clean(repo, path) or not FROZEN_STATUS.search(text):
			return [f"prereg {path} is not committed, clean and FROZEN"]
		return []


def row(out: Path) -> str:
	"""genome=<headline> + its MULTI-SEED fields (the END-line tail ctrl_seed_table parses; the old drivers' row())."""
	txt = out.read_text(errors="replace").splitlines()
	g = "\n".join(m.group(0).split("=")[1] for l in txt if "stage-select] HEADLINE stage" in l
	              for m in [re.search(r"genome=[^ ]+", l)] if m)
	hits = [l for l in txt if f"HEADLINE-{g} MULTI-SEED" in l]
	if not hits:
		rx = re.compile(r"\[(test|report)-seeds\] " + re.escape(g.split("#")[0]) + " MULTI-SEED")
		hits = [l for l in txt if rx.search(l)]
	r = hits[-1] if hits else ""
	return f"genome={g} " + "".join(m + " " for m in ROW_FIELDS.findall(r))


def rss_of(out: Path) -> str:
	return "".join(f"{float(l.split()[0]) / 1e9:.2f}GB" for l in out.read_text(errors="replace").splitlines()
	               if "maximum resident set size" in l)


def wall_of(out: Path) -> str:
	m = [x for l in out.read_text(errors="replace").splitlines() if "Total wall time" in l
	     for x in re.findall(r"[0-9.]+ min", l)]
	return m[-1] if m else ""
