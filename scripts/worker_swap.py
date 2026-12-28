"""Reusable worker hot-swap watcher.

Waits for a flow to finish, stops the IDS/XDS worker cleanly, optionally installs
a freshly-built accelerator wheel, relaunches the worker (detached, PPID=1), and
re-queues any flow the stop interrupted — via the dashboard API, NOT raw SQL.

Replaces the old hardcoded ids_worker_swap_watcher.py (flows 4042/4041 baked in,
direct-SQL requeue). Everything is now a CLI arg; nothing is hardcoded.

Examples
--------
# Watch the currently-running flow; when it ends, swap in a new wheel + restart:
  python scripts/worker_swap.py --auto-detect-running \
      --install-wheel /path/to/ram_accelerator-*.whl --rayon-threads 10

# Wheel + its matching Python (staged as a git patch) in ONE step, so no flow
# ever starts on half the change (feedback: stage the Python with the wheel):
  python scripts/worker_swap.py --auto-detect-running \
      --install-wheel /path/to/ram_accelerator-*.whl --apply-patch staged/x.patch

# Watch a specific flow, stop only (no relaunch — manual control afterwards):
  python scripts/worker_swap.py --watch-flow 4321 --no-restart

Detach it (survives the launching session):
  python scripts/detach_launch.py <logfile> <cwd> -- python scripts/worker_swap.py ...

  Do NOT use `setsid nohup ... &` — macOS ships no setsid(1), so the shell
  fails with 127 and `&` swallows the error: you get no process at all, and
  nothing on stderr to tell you. detach_launch.py is the portable path (it
  calls setsid(2) via start_new_session=True) and prints the detached PID.

Notes
-----
* Status detection reads the SQLite DB (read-only) — robust if the dashboard
  restarts. Re-queue uses POST /api/flows/:id/restart (keeps the checkpoint), the
  canonical path that applies the lifecycle logic (CLAUDE.md Rule 2: never flip
  flow rows by hand).
* Writes a completion marker (--marker) so a monitor/cron can detect the swap and
  trigger follow-up work (this script can't send chat notifications itself).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import sqlite3
import ssl
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from wnn.dashboard_api.dashboard_yaml import DashboardYaml

from wnn.io import research_yaml as ry

TERMINAL = {"completed", "failed", "cancelled"}


def get_flow_status(db: Path, flow_id: int) -> str | None:
	con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
	try:
		row = con.execute("SELECT status FROM flows WHERE id=?", (flow_id,)).fetchone()
	finally:
		con.close()
	return row[0] if row else None


def running_flow_ids(db: Path) -> list[int]:
	con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
	try:
		rows = con.execute("SELECT id FROM flows WHERE status='running'").fetchall()
	finally:
		con.close()
	return [int(r[0]) for r in rows]


def find_worker_pid() -> int | None:
	"""PID of the Python worker interpreter (not the zsh launcher, not a shell that merely quotes the module name).
	macOS pgrep: -l -f prints the full command line; -a would mean "include ANCESTORS" there (not "print args" as on
	Linux), so with -a and no -l the old code saw no command text and returned the lowest matching PID (WNN-17,
	13/12/2026: it stopped an unrelated process instead of the worker)."""
	# "[-]m": a pattern starting with "-" would be parsed by pgrep as an option
	out = subprocess.run(["pgrep", "-lf", "[-]m wnn.ram.experiments.worke[r]"], capture_output=True, text=True).stdout
	for line in out.splitlines():
		pid_s, _, cmd = line.strip().partition(" ")
		exe = cmd.split(" ", 1)[0]
		if pid_s.isdigit() and int(pid_s) != os.getpid() and ("Python" in exe or exe.endswith("python") or "python3" in exe):
			return int(pid_s)
	return None


def flow_runner_pids() -> list[int]:
	"""PIDs of any flow_runner subprocesses (the worker's per-flow children)."""
	out = subprocess.run(["pgrep", "-f", "wnn.ram.experiments.flow_runner"],
	                     capture_output=True, text=True).stdout
	return [int(x) for x in out.split()]


def _kill_pid(pid: int, grace_secs: int, label: str) -> None:
	try:
		os.kill(pid, signal.SIGTERM)
	except ProcessLookupError:
		return
	for _ in range(grace_secs):
		time.sleep(1)
		try:
			os.kill(pid, 0)
		except ProcessLookupError:
			print(f"[swap] {label} {pid} exited cleanly", flush=True)
			return
	print(f"[swap] {label} {pid} still alive after {grace_secs}s — SIGKILL", flush=True)
	try:
		os.kill(pid, signal.SIGKILL)
	except ProcessLookupError:
		pass


def stop_worker(pid: int, grace_secs: int) -> None:
	# Snapshot the worker's flow_runner children BEFORE killing it: SIGKILL does
	# NOT propagate to children, so a worker stuck mid-gen (past its grace) would
	# orphan its flow_runner (PPID=1), leaving it running the OLD wheel alongside
	# the relaunched worker — double memory + a stale 'running' DB row. We reap
	# them explicitly. Safe because stop_worker runs BEFORE relaunch, so every
	# flow_runner here belongs to the worker being replaced.
	children = flow_runner_pids()
	print(f"[swap] SIGTERM worker PID={pid} (flow_runner children: {children or 'none'})", flush=True)
	_kill_pid(pid, grace_secs, "worker")
	for cpid in flow_runner_pids():
		if cpid in children:
			print(f"[swap] reaping orphaned flow_runner {cpid}", flush=True)
			_kill_pid(cpid, grace_secs, "flow_runner")


def patch_applies(project: Path, patch: Path) -> bool:
	r = subprocess.run(["git", "-C", str(project), "apply", "--check", str(patch.resolve())],
	                   capture_output=True, text=True)
	if r.returncode != 0:
		print(f"[swap] ⚠️ patch does not apply: {r.stderr.strip()[-600:]}", flush=True)
	return r.returncode == 0


def apply_patch(project: Path, patch: Path) -> bool:
	"""git apply the staged Python (worker DOWN). False = nothing applied."""
	if not patch_applies(project, patch):
		return False
	r = subprocess.run(["git", "-C", str(project), "apply", str(patch.resolve())], capture_output=True, text=True)
	print(f"[swap] git apply {patch.name}: rc={r.returncode} {r.stderr.strip()[-400:]}", flush=True)
	return r.returncode == 0


def revert_patch(project: Path, patch: Path) -> bool:
	"""git apply -R the staged Python, putting the tree back on the old state."""
	r = subprocess.run(["git", "-C", str(project), "apply", "-R", str(patch.resolve())],
	                   capture_output=True, text=True)
	print(f"[swap] git apply -R {patch.name}: rc={r.returncode} {r.stderr.strip()[-400:]}", flush=True)
	return r.returncode == 0


def install_wheel(venv: Path, wheel: Path) -> bool:
	"""pip install --force-reinstall the wheel. False = install failed (pip rolls
	back its own uninstall, so the OLD wheel stays importable)."""
	print(f"[swap] pip install --force-reinstall {wheel.name}", flush=True)
	pip = venv / "bin" / "pip"
	r = subprocess.run([str(pip), "install", "--force-reinstall", "--no-deps", str(wheel)],
	                   capture_output=True, text=True)
	print((r.stdout or "")[-400:], flush=True)
	if r.returncode != 0:
		print(f"[swap] ⚠️ pip install FAILED: {r.stderr[-600:]}", flush=True)
	return r.returncode == 0


@dataclass
class InstallOutcome:
	"""What step 4 (patch + wheel) actually left on disk."""
	patched: bool | None = None          # None = no --apply-patch given
	installed: Path | None = None        # the wheel now installed, or None
	install_failed: bool = False
	patch_reverted: bool | None = None   # None = no revert was needed


def _revert_after_failed_install(args, out: InstallOutcome) -> None:
	"""Install failed: undo the patch so the tree matches the OLD wheel again
	(the pre-IDS-81 code exited here, leaving patched Python + stale wheel)."""
	out.install_failed = True
	if out.patched:
		out.patch_reverted = revert_patch(args.project, args.apply_patch)
		if not out.patch_reverted:
			print("[swap] ⚠️ patch REVERT FAILED — tree is patched over the old wheel; "
			      "fix by hand before trusting any flow.", flush=True)
	print("[swap] ⚠️ wheel install failed — continuing on the OLD wheel "
	      "(requeue + relaunch still run).", flush=True)


def patch_then_install(args) -> InstallOutcome:
	"""Step 4: optional patch, then wheel (worker DOWN → safe to replace the .so).
	Patch first: if it fails, skip the wheel; if the wheel fails, revert the patch
	— the tree and the wheel never disagree (an ABI-mismatched pair fails every flow)."""
	out = InstallOutcome()
	install = args.install_wheel
	if args.apply_patch is not None:
		out.patched = apply_patch(args.project, args.apply_patch)
		if not out.patched:
			print("[swap] ⚠️ patch failed — NOT installing the wheel; relaunching on the old state.", flush=True)
			install = None
	if install is None:
		return out
	if install_wheel(args.venv, install):
		out.installed = install
	else:
		_revert_after_failed_install(args, out)
	return out


# Env vars of the OLD worker that the relaunch must keep (WNN_EVAL_IN_PLACE,
# RAYON_NUM_THREADS, ...). Without this a swap launched from a plain shell
# silently dropped them (the relaunch only inherited the swap script's env).
CARRIED_ENV_PREFIXES = ("WNN_", "RAYON_")


def worker_env(pid: int) -> dict[str, str]:
	"""The running worker's WNN_*/RAYON_* environment (ps -E), captured before stop."""
	r = subprocess.run(["ps", "-E", "-p", str(pid), "-o", "command="], capture_output=True, text=True)
	env = {}
	for tok in r.stdout.split():
		key, sep, val = tok.partition("=")
		if sep and key.startswith(CARRIED_ENV_PREFIXES) and key.replace("_", "").isalnum():
			env[key] = val
	return env


def relaunch_worker(project: Path, venv: Path, rayon: str | None, worker_args: str,
                    log: Path, carry_env: dict[str, str]) -> int | None:
	env_lines = [
		f"cd {project}",
		"unset CONDA_PREFIX",
		f"source {venv}/bin/activate",
		'export PYTHONPATH="$(pwd)/src/wnn:$PYTHONPATH"',
	]
	env = dict(carry_env)
	if rayon:
		env["RAYON_NUM_THREADS"] = rayon  # an explicit --rayon-threads wins
	env_lines += [f"export {k}={shlex.quote(v)}" for k, v in sorted(env.items())]
	rayon = env.get("RAYON_NUM_THREADS")
	env_lines.append(
		f"nohup python -u -B -m wnn.ram.experiments.worker {worker_args} "
		f"</dev/null >>{log} 2>&1 &")
	cmd = " && ".join(env_lines)
	print(f"[swap] relaunching worker (rayon={rayon or 'unset'}) → {log}", flush=True)
	subprocess.Popen(["zsh", "-c", cmd], start_new_session=True)
	time.sleep(3)
	pid = find_worker_pid()
	print(f"[swap] new worker PID={pid}", flush=True)
	return pid


def api_restart_flow(url: str, flow_id: int, verify: bool) -> bool:
	"""POST /api/flows/:id/restart {from_beginning:false} — requeue from checkpoint."""
	body = DashboardYaml.encode({"from_beginning": False})
	req = urllib.request.Request(f"{url}/api/flows/{flow_id}/restart", data=body,
	                             headers=DashboardYaml.HEADERS, method="POST")
	ctx = None
	if url.startswith("https") and not verify:
		ctx = ssl.create_default_context()
		ctx.check_hostname = False
		ctx.verify_mode = ssl.CERT_NONE
	try:
		with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
			ok = 200 <= resp.status < 300
			print(f"[swap] requeue flow {flow_id}: HTTP {resp.status}", flush=True)
			return ok
	except Exception as e:  # noqa: BLE001 — report + continue; caller logs the miss
		print(f"[swap] ⚠️ requeue flow {flow_id} failed: {e}", flush=True)
		return False


def requeue_interrupted(args, interrupted: list[int]) -> list[int]:
	"""Re-queue flows the stop interrupted, skipping any that already re-queued
	themselves. Must run while the worker is DOWN (see main, step 5)."""
	requeued = []
	for fid in interrupted:
		st = get_flow_status(args.db, fid)
		if st == "queued":
			print(f"[swap] flow {fid} already re-queued itself — leaving it", flush=True)
			requeued.append(fid)
		elif api_restart_flow(args.dashboard_url, fid, args.ssl_verify):
			requeued.append(fid)
	return requeued


def write_marker(marker: Path | None, payload: dict) -> None:
	if marker is None:
		return
	marker.write_text(ry.dumps(payload))  # YAML at the exact --marker path a watcher polls
	print(f"[swap] wrote marker {marker}", flush=True)


def resolve_watch_flow(args, db: Path) -> int:
	if getattr(args, "stop_now", False):
		running = running_flow_ids(db)
		print(f"[swap] --stop-now: stopping the worker immediately (running={running} "
		      f"will be re-queued from checkpoint).", flush=True)
		return -1
	if args.watch_flow is not None:
		return args.watch_flow
	running = running_flow_ids(db)
	if not running:
		print("[swap] --auto-detect-running: no flow is currently 'running'. "
		      "Nothing to wait for — proceeding to swap immediately.", flush=True)
		return -1
	# Watch the lowest-id running flow (FIFO head; the others requeue after stop).
	wf = min(running)
	print(f"[swap] auto-detected running flow {wf} (running={running})", flush=True)
	return wf


def main() -> int:
	ap = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	g = ap.add_mutually_exclusive_group(required=True)
	g.add_argument("--watch-flow", type=int, help="Flow ID to wait for completion.")
	g.add_argument("--auto-detect-running", action="store_true",
	               help="Watch the currently-running flow (lowest id).")
	g.add_argument("--stop-now", action="store_true",
	               help="Stop the worker IMMEDIATELY (skip waiting for the running flow); "
	                    "interrupted flows are re-queued from checkpoint.")
	ap.add_argument("--install-wheel", type=Path, default=None,
	                help="Wheel to pip-install --force-reinstall after stopping (optional).")
	ap.add_argument("--apply-patch", type=Path, default=None,
	                help="git patch of the Python that matches --install-wheel; applied while the worker "
	                     "is down, BEFORE the wheel. If it no longer applies, the wheel is NOT installed "
	                     "and the worker relaunches on the old state.")
	ap.add_argument("--rayon-threads", type=str, default=None,
	                help="RAYON_NUM_THREADS for the relaunched worker (optional).")
	ap.add_argument("--no-restart", action="store_true",
	                help="Stop the worker but do NOT relaunch (manual control).")
	ap.add_argument("--dashboard-url", default="https://localhost:3000")
	ap.add_argument("--ssl-verify", action="store_true",
	                help="Verify TLS (default: off, matching --no-ssl-verify localhost).")
	ap.add_argument("--worker-args", default="--url https://localhost:3000 --no-ssl-verify",
	                help="Args passed to the relaunched worker module.")
	ap.add_argument("--db", type=Path, default=Path("/Users/lacg/wnn/db/wnn.db"))
	ap.add_argument("--project", type=Path, default=Path("/Users/lacg/wnn"))
	ap.add_argument("--venv", type=Path, default=Path("/Users/lacg/wnn/wnn"))
	ap.add_argument("--worker-log", type=Path, default=Path("/Volumes/20260401-WDBlack-SN850X-2TB/wnn/logs/ids/worker.log"))
	ap.add_argument("--marker", type=Path, default=None,
	                help="Write a YAML completion marker here (for a monitor/cron).")
	ap.add_argument("--poll-secs", type=int, default=30)
	ap.add_argument("--grace-secs", type=int, default=20)
	args = ap.parse_args()

	if args.install_wheel is not None and not args.install_wheel.exists():
		print(f"[swap] ERROR: --install-wheel not found: {args.install_wheel}", file=sys.stderr)
		return 2

	if args.apply_patch is not None and not patch_applies(args.project, args.apply_patch):
		print(f"[swap] ERROR: --apply-patch does not apply to {args.project}", file=sys.stderr)
		return 2

	watch = resolve_watch_flow(args, args.db)

	# 1) Wait for the watched flow to reach a terminal state.
	if watch >= 0:
		print(f"[swap] watching flow {watch} (poll {args.poll_secs}s) …", flush=True)
		while True:
			st = get_flow_status(args.db, watch)
			print(f"[swap] flow {watch} status={st!r}", flush=True)
			if st is None:
				print(f"[swap] flow {watch} vanished — proceeding with swap.", flush=True)
				break
			if st in TERMINAL:
				break
			time.sleep(args.poll_secs)

	# 2) Snapshot flows the worker still owns (will be interrupted by the stop).
	interrupted = [f for f in running_flow_ids(args.db) if f != watch]

	# 3) Stop the worker.
	pid = find_worker_pid()
	carry_env = {}
	if pid is None:
		print("[swap] no worker process found (already down).", flush=True)
	else:
		carry_env = worker_env(pid)
		print(f"[swap] carrying worker env: {carry_env}", flush=True)
		stop_worker(pid, args.grace_secs)

	# 4) Optional Python patch, then wheel install (see patch_then_install).
	step4 = patch_then_install(args)
	patched, install = step4.patched, step4.installed

	# 5) Re-queue interrupted flows via the API (keep checkpoints) BEFORE the relaunch.
	# A flow_runner stopped by SIGTERM normally re-queues ITSELF ('queued'); calling
	# /restart on it after the relaunch hit a flow the new worker had already started,
	# and /restart on a RUNNING flow stops it → 'cancelled' (lost 6254 on 26/09 and
	# 6435 on 12/10). So: requeue only flows not already queued, and only while the
	# worker is still down.
	requeued = []
	if not args.no_restart:
		requeued = requeue_interrupted(args, interrupted)

	# 6) Relaunch the worker on the (possibly new) wheel.
	new_pid = None
	if args.no_restart:
		print("[swap] --no-restart: leaving the worker DOWN.", flush=True)
	else:
		new_pid = relaunch_worker(args.project, args.venv, args.rayon_threads,
		                          args.worker_args, args.worker_log, carry_env)

	write_marker(args.marker, {
		"watched_flow": watch,
		"interrupted": interrupted,
		"requeued": requeued,
		"installed_wheel": str(install) if install else None,
		"applied_patch": str(args.apply_patch) if patched and not step4.patch_reverted else None,
		"patch_failed": patched is False,
		"install_failed": step4.install_failed,
		"patch_reverted": step4.patch_reverted,
		"new_worker_pid": new_pid,
		"restarted": not args.no_restart,
	})
	print(f"[swap] DONE — watched={watch} interrupted={interrupted} requeued={requeued} "
	      f"wheel={'yes' if install else 'no'} patch={patched} install_failed={step4.install_failed} "
	      f"new_pid={new_pid}", flush=True)
	return 3 if step4.install_failed else 0


if __name__ == "__main__":
	sys.exit(main())
