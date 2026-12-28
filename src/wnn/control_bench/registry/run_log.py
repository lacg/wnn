"""What a flown run's own log says: its argv (-> args + EpisodeConfig), its logged END headline, its printed
per-unit rival lines. ONE implementation (WNN-7) of what lived in scripts/ctrl_gap_student_trace.run_args,
logs/controller/ctrl80/rescore_end.logged_end (untracked) and scripts/ctrl61_rival_rows.unit_rows; those scripts
import it from here.
"""
import re
import shlex
from collections import defaultdict

from wnn.control_bench.paths import BenchPaths

TEST_UNITS = tuple(range(99990101, 99990136))
PRINTED_RIVALS = ("PID[est]", "MPCOF>rate(h10)[est]")
# The logged END is the in-flight GPU scorer printed at 1 / 2 / 2 / 3 decimals; the CPU re-score reads
# +0.0008..+0.0039 deg lower on err / steady (CTRL-70/73 side finding, same sign 40/40). Tolerance = print
# rounding (half a last digit) + that known offset (ctrl80/rescore_end.py).
END_TOL = {"stable": 0.06, "err": 0.010, "steady": 0.010, "pos": 0.0015}


def run_args(tag: str, paths: BenchPaths = None):
	"""(log text, parsed phased_ga args, EpisodeConfig) of a flown run, from its .out `[argv]` line."""
	from wnn.control.phased_ga import build_arg_parser, episode_config_from_args
	P = paths or BenchPaths.from_env()
	txt = open(P.run_out(tag), errors="replace").read()
	argv = [l for l in txt.splitlines() if l.startswith("[argv]")][0][len("[argv]"):]
	a = build_arg_parser().parse_args(shlex.split(argv))
	return txt, a, episode_config_from_args(a)


def logged_argv(tag: str, paths: BenchPaths = None) -> list:
	"""A flown run's argv, from its .out `[argv]` line."""
	txt = open((paths or BenchPaths.from_env()).run_out(tag), errors="replace").read()
	return shlex.split([l for l in txt.splitlines() if l.startswith("[argv]")][0][len("[argv]"):])


def seed_argv(tag: str, paths: BenchPaths = None) -> list:
	"""logged_argv(tag); for a seed sN its arm never flew (prereg docs/ctrl170_prereg.md 33), the arm's s1 argv with s1's
	seed and paths moved to sN: an arm's seeds differ in nothing else."""
	from wnn.control_bench.experiment.spec import LEGACY_SEED_BASE
	P = paths or BenchPaths.from_env()
	stem, s = tag.rsplit("_s", 1)
	if P.run_out(tag).exists() or not P.run_out(stem + "_s1").exists():
		return logged_argv(tag, P)   # neither flown: the missing file is named by the error
	argv = [tok.replace(stem + "_s1", tag) for tok in logged_argv(stem + "_s1", P)]
	at = argv.index("--base-seed") + 1
	if argv[at] != str(LEGACY_SEED_BASE + 1) or any(f in argv for f in ("--train-seed", "--test-seed", "--val-seed")):
		raise SystemExit(f"{stem}_s1 does not follow the s<N> = {LEGACY_SEED_BASE} + N seed rule: {tag} cannot be derived from it")
	argv[at] = str(LEGACY_SEED_BASE + int(s))
	return argv


def val_units(tag: str) -> list:
	"""The run's stage-select VAL units (checked disjoint; any report-only unit refused)."""
	from wnn.control.phased_ga import build_arg_parser
	from wnn.control.val_units import checked_val_unit_seeds
	from wnn.seeds import resolve_seed_set
	a = build_arg_parser().parse_args(seed_argv(tag))
	s = resolve_seed_set(base=a.base_seed, run_index=0, train=a.train_seed, test=a.test_seed, val=a.val_seed)
	units = checked_val_unit_seeds(a, s)
	assert not any(99990101 <= u <= 99990400 for u in units), "report-only units refused"
	return units


def logged_end(tag: str, paths: BenchPaths = None):
	"""The run's last END line in runs.log -> dict(stable, err, steady, pos, fails, n_eps); None if absent."""
	P = paths or BenchPaths.from_env()
	hit = None
	for line in open(P.runs_log, errors="replace"):
		if f" END {tag} " in line:
			hit = line
	if hit is None:
		return None
	if " rc=0 " not in hit:
		raise SystemExit(f"RESCORE FAIL: {tag}: END line is not rc=0: {hit.strip()[:160]}")
	g = lambda k: float(re.search(k + r"=([\d.]+)", hit).group(1))  # noqa: E731
	f = re.search(r"stable_fail=(\d+)/(\d+)", hit)
	return dict(stable=g(" stable"), err=g(" err"), steady=g(" steady"), pos=g(" pos"), fails=int(f.group(1)),
	            n_eps=int(f.group(2)))


def unit_rows(path: str) -> dict:
	"""{rival: {unit: (stable%, err, steady, pos)}} from the MEMORY-stage test-unit blocks of a run .out."""
	rows, cur = defaultdict(dict), None
	for line in open(path, errors="replace"):
		m = re.search(r"HELD-OUT REPORT \[([^\]]+)\].*?FRESH seed (\d+)", line)
		if m:
			cur = int(m.group(2)) if m.group(1) == "MEMORY" and int(m.group(2)) in TEST_UNITS else None
			continue
		if cur is None:
			continue
		m = re.match(r"\s+vs (\S+)\s.*?stable=([\d.]+)%\s+err=([\d.]+)°\s+steady=([\d.]+)°.*?\bpos=([\d.]+)m", line)
		if m and m.group(1) in PRINTED_RIVALS and cur not in rows[m.group(1)]:
			rows[m.group(1)][cur] = tuple(float(x) for x in m.groups()[1:])
	return rows
