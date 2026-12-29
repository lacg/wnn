"""What the tables read from runs.log (END / START lines, wall minutes, run state) and the TRUE-keys cache (moved
verbatim from scripts/ctrl_seed_table.py, CTRL-124)."""
import re
import subprocess
from datetime import datetime

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables.constants import END_RE, RECALC_END_RE, START_RE, TS_RE
from wnn.io import research_yaml as ry

END_OK_RE = re.compile(r"^\S+ END (\S+) rc=0\b")


def stamp(line: str):
	m = TS_RE.match(line)
	return datetime.fromisoformat(m.group(1).replace("Z", "+00:00")) if m else None


def parse_log(lines):
	"""{tag: (err, steady, pos, fails)} for finished runs, {tag: start time} for started runs, {tag: wall minutes}."""
	ends, starts, minutes = {}, {}, {}
	for line in lines:
		m = END_RE.search(line) or RECALC_END_RE.search(line)
		if m:
			tag = m.group(1)
			ends[tag] = (float(m.group(2)), float(m.group(3)), float(m.group(4)), int(m.group(5)))
			t0, t1 = starts.get(tag), stamp(line)
			if t0 and t1:
				minutes[tag] = (t1 - t0).total_seconds() / 60
			continue
		m = START_RE.search(line)
		if m:
			starts[m.group(1)] = stamp(line)
	return ends, starts, minutes


def finished_minutes(lines) -> dict:
	"""{run tag: wall minutes START..END} of every run that ended rc=0, teacher-free ones included (their END has no house fields, so
	parse_log does not see it). The latest START before the END counts: a stopped attempt's hours are not the run's."""
	starts, minutes = {}, {}
	for line in lines:
		if m := START_RE.search(line):
			starts[m.group(1)] = stamp(line)
		elif (m := END_OK_RE.search(line)) and starts.get(m.group(1)) and stamp(line):
			minutes[m.group(1)] = (stamp(line) - starts[m.group(1)]).total_seconds() / 60
	return minutes


def lookup(pattern: str, seed: int, ends: dict, starts: dict):
	"""(tag or None, state) for one arm at one seed."""
	rx = re.compile(pattern.replace("{s}", str(seed)))
	done = [t for t in ends if rx.search(t)]
	if done:
		return done[-1], "done"
	started = [t for t in starts if rx.search(t)]
	if not started:
		return None, "–"
	t = started[-1]
	runs = BenchPaths.from_env().runs
	void = not (runs / f"{t}.out").exists() and any((runs / "void").glob(f"{t}.out.*"))
	return None, "v" if void else "f"


def count_missing(tags, cache: dict) -> None:
	"""Count TRUE keys once for finished winners not yet in the cache (count_true_keys.py appends to it)."""
	live = BenchPaths.from_env().live_repo
	for tag in tags:
		if tag in cache:
			continue
		winners = sorted(live.glob(f"logs/controller/*/{tag}_winner.yaml.gz"))
		if winners:
			subprocess.run([str(live / "wnn/bin/python"), str(live / "scripts/count_true_keys.py"), "--winner", str(winners[-1])],
				cwd=live, env={"PYTHONPATH": str(live / "src/wnn"), "PATH": "/usr/bin:/bin"}, capture_output=True, timeout=900)


def load_cells(tags) -> dict:
	"""{tag: stored cells} for the published winners of the given finished runs: BINARY = its TRUE keys, QUAD = every cell
	but WEAK_TRUE (the unwritten read). An entry from before `stored_cells` (23/12/2026) is BINARY: its TRUE keys."""
	keys = BenchPaths.from_env().keys_cache
	read = lambda: ry.load_or(keys, {})  # noqa: E731
	cache = read()
	if any(t not in cache for t in tags):
		count_missing(tags, cache)
		cache = read()
	return {t: cache[t].get("stored_cells", cache[t]["true_keys"]) for t in tags if t in cache}
