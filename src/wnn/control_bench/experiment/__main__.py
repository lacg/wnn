"""python -m wnn.control_bench.experiment <spec.toml> [--dry-run | --gate | --score-run ARM:SEED | --score-only]

  (none)          a LIVE queue: preflight, then every queued run, each scored in its own flow right after END rc=0
  --dry-run       print every queued run's tag, argv, resolve check and scoring commands; touches nothing
  --gate          fly the lineage determinism gate (the box must have no phased_ga alive; ~5 min) and write its verdict
  --score-run A:S score ONE finished run (what the queue spawns after an END rc=0; also a manual re-score)
  --score-only    score the spec's [[controller]] entries (rivals, MLP heads), in order
  --score-rival R:S  score ONE trained [[rival]] seed (what the rival lane spawns after its END rc=0; also a re-score)
Stop before the next run: touch logs/controller/<story>/stop; after seed N: stop_after_s<N>.
  --flow-id N     (CTRL-124) also send every driver log line to dashboard flow N (its status_message; best effort)
"""
import argparse
import fcntl
import sys

from wnn.control_bench.experiment import host_guard as H
from wnn.control_bench.experiment import lineage_gate as LG
from wnn.control_bench.experiment import resolve_check as RC
from wnn.control_bench.experiment.driver import ExperimentDriver
from wnn.control_bench.experiment.spec import load
from wnn.control_bench.experiment.teacher_free_driver import TeacherFreeDriver


def dry_run(d: ExperimentDriver) -> None:
	sp, env = d.spec, d.child_env()
	so = H.so_sha(d.P.python, env)
	for arm_id, s in sp.queue:
		d.describe(arm_id, s) if sp.kind == "teacher_free" else dry_one(d, arm_id, s)
	for r, s in d.rivals.items():
		print(f"DRY rival {r.controller_id(s)} after {d.cid(r.after, s)} .done: nice -n 19 {RC.quote(r.argv('python', s))}")
		gates = [f"after every seed of {x}" for x in r.after_rivals] + [f"needs {f}" for f in r.requires] + (["IDS idle (GPU)"] if r.gpu else [])
		if gates:
			print(f"    gates: {'; '.join(gates)}")
		for k in r.scored_ids(s) or ():
			for st in d.run_steps(k, "", r.stages, r.threads, r.env):
				print(f"    score: {d.describe_step(st)}")
		if not r.scored_ids(s):
			print("    score: none (VAL only)")
	for e in sp.controllers:
		print(f"DRY score {e.id}" + (f" (after '{e.wait_for}')" if e.wait_for else ""))
		for st in d.run_steps(e.id, "", e.stages, e.threads, e.env):
			print(f"    score: {d.describe_step(st)}")
	tree, clean = H.control_tree(str(d.P.repo))
	print(f"DRY ABI installed: '{H.abi_now(d.P.python, env)}' (spec {sp.abi}), ram_controller .so sha {so}")
	print(f"DRY tree: HEAD:src/wnn/control = {tree} clean={clean}; lineage {sp.lineage.mode}: "
	      f"{LG.verdict(d.P, sp, so) or 'PASS'}")
	problems = d.prereg_problems()
	print(f"DRY prereg: {'OK (committed, clean, FROZEN, every arm flag named)' if not problems else ''}")
	for p in problems:
		print(f"    LIVE WOULD ABORT: {p}")
	print(f"DRY OK ({sp.log_tag}): {len(sp.queue)} runs queued (~{len(sp.queue) * sp.est_hours:g} h), {len(d.rivals.items())} rival trainings, "
	      f"{len(sp.controllers)} score-only entries; avail now {H.avail_gb():.0f} GB (need {sp.need_gb:g})")


def dry_one(d: ExperimentDriver, arm_id: str, s: int) -> None:
	tag, ptag = d.tag(arm_id, s), d.parent_tag(s)
	done = (d.P.runs / f"{tag}.done").exists()
	print(f"DRY {tag}  ~{d.spec.est_hours:g} h  [parent {ptag} {'DONE' if (d.P.runs / f'{ptag}.done').exists() else 'NOT DONE'}"
	      f"{'; this run already DONE (skipped live)' if done else ''}]")
	toks = d.build(arm_id, s)
	print(f"    argv: {RC.quote(toks)}")
	print(f"    resolve: {RC.describe(toks)}")
	print(f"    vs parent: {d.resolve_problem(arm_id, s, toks) or 'only the arm flags (+ save paths) differ'}")
	for st in d.run_steps(d.cid(arm_id, s), d.pair_cid(arm_id, s), d.spec.scoring.stages, d.spec.scoring.threads):
		print(f"    score: {d.describe_step(st)}")


def live(d: ExperimentDriver) -> None:
	d.out_dir.mkdir(parents=True, exist_ok=True)
	# One driver per log tag: a story may fly two queues side by side (CTRL-184: one per arm), never the same queue twice.
	path = d.out_dir / f"driver_{d.spec.log_tag}.lock"
	lock = open(path, "a")
	try:
		fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
	except BlockingIOError:
		raise SystemExit(f"another {d.spec.log_tag} driver holds {path}")
	d.preflight()
	for arm_id, s in d.spec.queue:
		why = d.resolve_problem(arm_id, s, d.build(arm_id, s))
		if why:
			d.abort(f"{arm_id} s{s} resolves differently from its parent beyond its flags: {why}")
	d.run_queue()


def dashboard_sink(flow_id, url: str):
	"""A DashboardSink for --flow-id (imported lazily: without the flag the driver never loads the dashboard client)."""
	if flow_id is None:
		return None
	from wnn.control_bench.dashboard.sink import DashboardSink
	return DashboardSink.connect(url, flow_id)


def main(argv) -> None:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("spec")
	g = ap.add_mutually_exclusive_group()
	g.add_argument("--dry-run", action="store_true")
	g.add_argument("--gate", action="store_true")
	g.add_argument("--score-run", default=None, metavar="ARM:SEED")
	g.add_argument("--score-only", action="store_true")
	g.add_argument("--score-rival", default=None, metavar="RIVAL:SEED")
	ap.add_argument("--flow-id", type=int, default=None, help="CTRL-124: mirror the driver log lines to this dashboard flow")
	ap.add_argument("--dashboard-url", default="https://127.0.0.1:3000")
	o = ap.parse_args(argv)
	sp = load(o.spec)
	cls = TeacherFreeDriver if sp.kind == "teacher_free" else ExperimentDriver
	d = cls(sp, dry=o.dry_run, sink=dashboard_sink(o.flow_id, o.dashboard_url))
	if sp.kind == "teacher_free" and (o.gate or o.score_run or o.score_only or o.score_rival):
		raise SystemExit("a teacher_free spec has no --gate / --score-run / --score-only: each run scores itself")
	if o.dry_run:
		dry_run(d)
	elif o.gate:
		v = LG.run(d.P, d.spec, d.parent_tag(d.spec.lineage.gate_seed))
		print(f"[lineage-gate] {'PASS' if v['passed'] else 'FAIL'} legs {v['legs']} -> {LG.gate_path(d.P, d.spec)}")
		sys.exit(0 if v["passed"] else 2)
	elif o.score_run:
		arm_id, s = o.score_run.split(":")
		d.score_run(arm_id, int(s))
	elif o.score_rival:
		rival_id, s = o.score_rival.split(":")
		d.score_rival(rival_id, int(s))
	elif o.score_only:
		d.score_controllers()
	else:
		live(d)


if __name__ == "__main__":
	main(sys.argv[1:])
