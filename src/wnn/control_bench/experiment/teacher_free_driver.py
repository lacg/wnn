"""TeacherFreeDriver: the generic driver for a `kind = "teacher_free"` spec (CTRL-170).

A teacher-free run is not a flown phased_ga argv plus a flag delta: it is ONE control_bench module command (the arm's
`command`, `{seed}` substituted) — e.g. teacher_free.val_gate (train at the declared budget, score on VAL, print the
gate verdict) or teacher_free.ref_score (a reference row). So, vs ExperimentDriver: no parent run, no registry entry,
no resolve check, no post-run scoring flow (the command scores itself and writes its own YAML). EVERYTHING ELSE is the
base driver's, unchanged: stop files, one controller run at a time (H.controller_run_alive: phased_ga OR teacher-free),
the memory wait, ABI + .so sha unchanged before every run, the lineage verdict (mode "tree": HEAD:src/wnn/control
pinned and clean), the FROZEN-prereg preflight, START / END lines in runs.log. The .out and .done live in the story dir.
"""
import shlex
import subprocess

from wnn.control_bench.experiment import host_guard as H
from wnn.control_bench.experiment.driver import ExperimentDriver


class TeacherFreeDriver(ExperimentDriver):
	def tag(self, arm_id: str, s: int) -> str:
		return f"{self.spec.arm(arm_id).registry_arm}_s{s}"

	def build(self, arm_id: str, s: int) -> list:
		toks = [t.replace("{seed}", str(s)) for t in self.spec.arm(arm_id).command]
		self.check_invariants(arm_id, s, toks)
		return toks

	def resolve_problem(self, arm_id: str, s: int, toks: list) -> str:
		return ""   # no parent argv to resolve against

	def run_out(self, tag: str):
		return self.out_dir / f"{tag}.out"

	def done_marker(self, tag: str):
		return self.out_dir / f"{tag}.done"

	def overlaps(self) -> bool:
		return False   # slots = 2 flies the queue BESIDE another heavy runner (wait_host), its own runs one at a time

	def spawn_scoring(self, arm_id: str, s: int) -> None:
		return None   # the command scored itself

	def argv(self, toks: list) -> list:
		return ["nice", "-n", str(self.spec.nice), "/usr/bin/time", "-l", self.P.python, "-u", "-m"] + toks

	def describe(self, arm_id: str, s: int) -> None:
		tag = self.tag(arm_id, s)
		done = self.done_marker(tag).exists()
		print(f"DRY {tag}  ~{self.spec.est_hours:g} h{'  [already DONE: skipped live]' if done else ''}")
		print(f"    what: {self.spec.arm(arm_id).what}")
		print(f"    run: {shlex.join(self.argv(self.build(arm_id, s)))}  > {self.run_out(tag)}")

	def fly(self, arm_id: str, s: int, toks: list, so_sha: str) -> int:
		tag = self.tag(arm_id, s)
		self.wait_host(tag)
		self.check_build(so_sha, tag)
		self.log(f"START {tag} [{self.spec.log_tag} {self.spec.arm(arm_id).what}] (ABI {self.spec.abi}, ~{self.spec.est_hours:g} h, "
		         f"avail {H.avail_gb():.0f} GB; run = {shlex.join(toks)})")
		self.out_dir.mkdir(parents=True, exist_ok=True)
		out = self.run_out(tag)
		with open(out, "w") as f:
			rc = subprocess.run(self.argv(toks), cwd="/tmp", env=self.child_env(), stdout=f, stderr=subprocess.STDOUT).returncode
		self.log(f"END {tag} rc={rc} [{self.spec.end_note}] {verdict_line(out)}")
		if rc == 0:   # the launcher reads a seed on it, and a re-armed queue skips the run
			self.done_marker(tag).touch()
		return rc


def verdict_line(out) -> str:
	"""The command's verdict line (val_gate: PASS / FAIL ...; ref_score: REFERENCE ...), else its last line."""
	lines = [l.strip() for l in out.read_text(errors="replace").splitlines() if l.strip()]
	hits = [l for l in lines if l.startswith(("PASS", "FAIL", "SMOKE", "REFERENCE"))]
	return (hits or lines or [""])[-1][:1100]


__all__ = ["TeacherFreeDriver"]
