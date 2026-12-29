"""Per-seed controller comparison table from runs.log END lines (Luiz 19/11/2026) — ONE implementation for every
tick / report table: the M | Y | D box table and the B | F pair table.

TEST over the 35 CF2.1 units. stable % is FLOORED from the fails count (Luiz: 1 fail can never print 100%):
per seed floor to 0.1, means floor to 0.01. A cell is "f" (flying) when its run has a START and no END yet, "–" otherwise.

Usage (scripts/ctrl_seed_table.py is a CLI shim over this module, CTRL-124; also python -m wnn.control_bench.tables):
  ctrl_seed_table.py --arm 'B=_dmD_full_s{s}$|_n10D_full_s{s}$' --arm 'F=_a59_.*_ffD_F_full_s{s}$' --seeds 1-10 --style pair
  ctrl_seed_table.py --arm 'M=...' --arm 'Y=...' --arm 'D=...' --seeds 1-10 --style box \
      --ref 'MPCOF eq-info=100.00,0.691,0.165,0.357,0'
Arm patterns are regexes on the run TAG with {s} = the seed number; the LAST matching END wins.
--style pair adds Δ columns (last arm − first arm) for err / steady / pos. --delta 'X:Y' (repeatable) instead adds one
column per pair, "ΔX−Y err/steady/pos", for any two arms (e.g. --delta 'D+F:D' --delta 'Y+F:Y'); works with either style.
Label arms by their recipe (D, D+F, Y, Y+F), never a bare "B" that means different bases in different tables.

EXPERIMENT SOURCE (Luiz 28/11 evening: ONE experiment, ONE table) — THE standard controller table:
  ctrl_seed_table.py --experiment all-in                 (= --horizon 10, THE standard since 28/11 ~22:00 EST)
  ctrl_seed_table.py --experiment all-in --horizon 50    ENDURANCE check (RAPTOR 2025, 50 s) — FINAL WINNERS ONLY
  ctrl_seed_table.py --experiment all-in --horizon 120   history (the 28/11 120 s caches; not shown by default)
  ctrl_seed_table.py --experiment all-in --pos-sensor mocap   CTRL-100: "all-in + pos sensor mocap" (retrained arms,
                                                         paired with their perfect-sensing runs; rivals re-scored)
  ctrl_seed_table.py --experiment track [--cell all|nom] [--track-T 15,5.5,3.5]   CTRL-101: the figure-8 TRACKING read
                                                         (wnn.control_bench.scoring.track caches), one table per T + literature
The standard horizon is 10 s (Molchanov 2019, Crazyflie, 10 s hover; the literature spans 5-50 s: Zhang 2022 5 s,
L1Quad 2023 5 s, RAPTOR 2025 50 s). Any other horizon prints as "all-in + <H> s".
Per-seed WNN rows then come from the all-in scores (logs/controller/ctrl83/data/<k>__all__<H>s.yaml, written by
wnn.control_bench.scoring.allin), NOT the runs.log TEST END lines; cells / min still come from runs.log. Rows: the MPCOF
eq-info reference on top, the WNN arms (default l2bnmp (base), l2bnmi, l2bnmpi, l2bnm, l2bnmr, l2bnmri; legacy l2b only with --legacy-l2b; --arm
overrides), then the rivals as single rows (est-fed MPCOF, PID, LQI) and the MLP slot. A finished run whose all-in
score is not cached yet prints "p" (run python -m wnn.control_bench.scoring.allin after-end <tag>).

TIE-BREAKER columns (Luiz 23/11): `cells M (tb)` = stored cells of the published winner (experiments/h743_keys.yaml, a
missing finished winner is counted once via scripts/count_true_keys.py) and `min (tb)` = START→END wall minutes from
runs.log. They help decide between arms that TIE on the main metrics; they never outvote stable/err/steady/pos/fails.
"""
import argparse
import os
import sys

from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables.allin_read import build_allin
from wnn.control_bench.tables.constants import EXPERIMENTS, TEACHER_FREE_SENSOR
from wnn.control_bench.tables.legacy_read import build_seeds
from wnn.control_bench.tables.report import Report
from wnn.control_bench.tables.shape_read import build_shapes
from wnn.control_bench.tables.table_options import TableOptions
from wnn.control_bench.tables.teacher_free_source import R3_SPLITS, VAL
from wnn.control_bench.tables.text_renderer import render_text
from wnn.control_bench.tables.track_read import build_track
from wnn.control_bench.tables.yaml_renderer import render_yaml


def parser() -> argparse.ArgumentParser:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--arm", action="append", help="LABEL=regex-on-tag with {s} (required without --experiment)")
	ap.add_argument("--seeds", help="e.g. 1-10 or 1,3,5 (default 1-3 with --experiment)")
	ap.add_argument("--experiment", choices=tuple(EXPERIMENTS), help="score source: the cached experiment, not END lines")
	ap.add_argument("--horizon", type=float, help="episode seconds of the experiment (default: the experiment's own, 10 = THE standard; 50 = endurance, final winners only; 120 = the 28/11 history caches)")
	ap.add_argument("--legacy-l2b", action="store_true", help="with --experiment: add the legacy l2b arm")
	ap.add_argument("--style", choices=("box", "pair", "arms"), default="box")
	ap.add_argument("--ref", action="append", default=[], help="LABEL=stable,err,steady,pos,fails (one value, all arms)")
	ap.add_argument("--delta", action="append", default=[], help="X:Y arm labels -> a ΔX−Y err/steady/pos column")
	ap.add_argument("--log", default=str(BenchPaths.from_env().runs_log))
	ap.add_argument("--wide", action="store_true", help="with --experiment: the old wide arms x seeds table (default: compact summary + per-seed table)")
	ap.add_argument("--pos-sensor", metavar="SPEC", help="with --experiment (CTRL-100): the 'all-in + pos sensor SPEC' read "
		"(e.g. mocap): the sensor caches for the reference + rivals + '<arm> mocap' rows, paired with the same arms' "
		"perfect-sensing rows (default seeds 1-5)")
	ap.add_argument("--focus", help="with --experiment: comma list of arm labels for the per-seed table (default: base + flying / most-seeded arms)")
	ap.add_argument("--cell", choices=("nom", "all"), help="with --experiment track: nom (literature table) | all (THE read, default)")
	ap.add_argument("--track-T", help="with --experiment track: comma list of periods (default 15,5.5,3.5)")
	ap.add_argument("--track-split", action="store_true", help="with --experiment track: one table per T with all eight columns (default: ONE table, periods side by side; Luiz 03/12)")
	ap.add_argument("--track-seeds", action="store_true", help="with --experiment track: per-seed cells (s1 | s2 | ...) instead of the mean (Luiz 03/12: mean by default)")
	ap.add_argument("--track-shapes", metavar="S1,S2,..", help="with --experiment track (CTRL-146): ADD the path-task block "
		"after the figure tables, one table per shape read (e.g. pentagram:0.5,pentagram:1,zigzag,poly,waypoints)")
	ap.add_argument("--split", choices=(VAL, *R3_SPLITS), help="with --experiment and --pos-sensor mocap: val = the teacher-free arms and the classical rows on "
		"R3's VAL units (tuning numbers, internal); r3-no-error = the TEST table with the later R3 arms' TEST reads without the hover "
		"thrust error (what one_table.py joins); r3-test = the same with that error")
	ap.add_argument("--full-kb", action="store_true", help="with --experiment all-in: KB = the full memory with addresses and wiring (CTRL-203; the one "
		"table asks for it), not the 2-bit cells alone")
	ap.add_argument("--yaml", action="store_true", help="CTRL-124 / WNN-17: print the report as the dashboard YAML document instead of text")
	return ap


def build_report(o: TableOptions) -> Report:
	"""THE one compute path of every controller table (text and YAML render the same Report)."""
	if o.experiment == "track":
		report = build_track(o)
		return build_shapes(o, report) if o.track_shapes else report
	if o.experiment:
		return build_allin(o)
	return build_seeds(o)


def main(argv=None) -> None:
	ap = parser()
	a = ap.parse_args(argv)
	if not a.experiment and (not a.arm or not a.seeds):
		ap.error("--arm and --seeds are required without --experiment")
	if a.delta and a.style == "arms":
		ap.error("--delta does not apply to --style arms (the old script printed the legend, then crashed on the header)")
	if a.split and (not a.experiment or a.pos_sensor != TEACHER_FREE_SENSOR or a.wide or (a.arm and a.split == VAL)):
		ap.error("--split: --experiment all-in | track with --pos-sensor mocap, no --wide (val: no --arm either)")
	if a.split == VAL:
		# this process reads the VAL caches only, so a TEST row cannot enter the table
		os.environ["ALLIN_DATA"] = os.environ["TRACK_DATA"] = str(BenchPaths.from_env().r3_val_classical)
	report = build_report(TableOptions.from_args(a))
	sys.stdout.write(render_yaml(report) if a.yaml else render_text(report))


if __name__ == "__main__":
	main()
