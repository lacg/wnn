"""CTRL-214: a teacher-free flow's page shows its TEST reads, in the one table's own cells, and the hourly refresh sees a read that came
after the last runs.log line. Made-up numbers in a scratch tree, but for the last test (the real logs, skipped off-host)."""
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from wnn.control_bench.dashboard import flow_payload as F
from wnn.control_bench.dashboard import importer
from wnn.control_bench.dashboard import teacher_free_reads as R
from wnn.control_bench.dashboard.run_history import parse_history
from wnn.control_bench.paths import BenchPaths
from wnn.control_bench.tables.constants import ONE_FIG8_COLS, ONE_HOLD_COLS, ONE_REFERENCE
from wnn.control_bench.tables.day_constants import DAY_DROPPED, DAY_ROWS
from wnn.io import research_yaml as ry

ARM, PARENT = "ctrl200r3bfn", "ctrl198r3bf"
LOG = ["2026-12-20T03:28:05Z C200B armed (pid 1, ctrl200_cuts_starts_b.toml): CTRL-200, queue [r3bfn:2]",
	"2026-12-20T03:28:05Z START ctrl200r3bfn_s2 [C200B finer cuts] (ABI 118, ~5 h; run = x)",
	"2026-12-20T08:00:05Z END ctrl200r3bfn_s2 rc=0 [scored on TEST by the launcher] 2198800568  peak memory footprint",
	"2026-12-20T08:01:00Z START ctrl200r3bfn_s3 [C200B finer cuts] (ABI 118, ~5 h; run = x)"]
MINUTES = 272.0


@pytest.fixture
def bench(tmp_path, monkeypatch):
	monkeypatch.setenv("WNN_CTRL_LOGS", str(tmp_path))
	monkeypatch.setenv("WNN_REPO_ROOT", str(tmp_path))
	paths = BenchPaths.from_env()
	paths.runs.mkdir(parents=True)
	paths.runs_log.write_text("\n".join(LOG) + "\n")
	return paths


def score(paths, periods=("15", "5.5", "3.5"), no_error=False, pos=0.331):
	d, read = (paths.r3_no_thrust_error, "noerr") if no_error else (paths.logs / "ctrl200" / "data" / "test", "all")
	for sub in ("level_attitude", "path_attitude"):
		(d / sub).mkdir(parents=True, exist_ok=True)
	np.savez(paths.logs / "m.npz", output_cells=np.zeros((8000, 3), np.int64), meta=ry.dumps(dict(train_s=1.0)))
	hold = f"ctrl200r3bfn_s2_15k__{read}+pos-mocap__10s.yaml"
	ry.dump(dict(err=3.2, steady=1.0, pos=pos, fails=15, episodes=3500, track_fail=1, n_succ=3499, tilt_succ=2.0, pos_succ=0.1, artifact="m.npz"), str(d / hold))
	ry.dump(dict(fails=1, err=2.102, tilt=1.944, heading=0.392), str(d / "level_attitude" / hold))
	for t in periods:
		name = f"ctrl200r3bfn_s2_15k__track_{read}+pos-mocap_fig8_T{t}.yaml"
		ry.dump(dict(success_pct=99.7, rmse3=0.137, rmse_xy=0.129, med3=0.118, fails=9, episodes=3500, track_fail_pct=0.26), str(d / name))
		ry.dump(dict(tilt_path=4.95, heading=1.33), str(d / "path_attitude" / name))
	return d


def one_row(label, n="3"):
	return (label, n, *(f"{label}:{c}" for c in (*ONE_HOLD_COLS[1:], *ONE_FIG8_COLS)))


def reads_of(paths, n="3", no_error=()):
	r = R.TeacherFreeReads(paths)
	r.__dict__["rows"] = {R.R3_NO_ERROR: {x[0]: x for x in (one_row(ONE_REFERENCE), *no_error)},
		R.R3_TEST: {x[0]: x for x in (one_row(ONE_REFERENCE), one_row(R.LABELS[ARM], n), one_row(R.LABELS[PARENT]))}}
	return r


def payload(paths, n="3", no_error=()):
	return F.build_payload(parse_history(LOG, "C200B")["C200B"], None, False, True, paths, reads=reads_of(paths, n, no_error))


def blocks(p):
	return next(r["json"]["blocks"] for r in p["reports"] if r["kind"] == "allin")


def test_a_scored_flow_shows_its_arm_its_parent_and_mpcof(bench):
	score(bench)
	p = payload(bench)
	table, runs = blocks(p)
	assert [r[0] for r in table["rows"]] == [ONE_REFERENCE, R.LABELS[PARENT] + R.WITH_ERROR + ", parent", R.LABELS[ARM] + R.WITH_ERROR]
	assert table["rows"][2][1:] == list(one_row(R.LABELS[ARM]))[1:]   # the one table's cells, untouched
	assert R.ERROR_NOTE in str(table) and R.ONE_THRUST_NOTE not in str(table) and "WITH the random" in p["config"]["params"]["end_note"]
	assert p["config"]["params"]["results"][0]["arm"].endswith(R.WITH_ERROR)
	assert p["config"]["params"]["results"][0]["n"] == "3" and "VAL" not in str(p["reports"]) + p["config"]["params"]["end_note"]
	done, flying = (dict(zip(runs["header"][:11], r)) for r in runs["rows"])
	assert (done["thrust error"], flying["thrust error"]) == ("yes", "–")
	assert (done["TEST read"], done["training"], done["peak GB"], done["succ %"], done["err °"], done["pos m"]) == ("done", "4.5 h", "2.2", "99.97", "2.102", "0.331")
	assert runs["rows"][0][-4:-2] == ["0.118 | 0.118 | 0.118", "0.129 | 0.129 | 0.129"] and flying["TEST read"] == "no END yet" and flying["succ %"] == "–"


def test_a_run_row_carries_its_cost_and_test_numbers(bench):
	score(bench)
	run = payload(bench)["experiments"][0]
	m = run["extra_metrics"]
	assert (m["wall_min"], round(m["maxrss_gb"], 2), m["err"], m["pos"], m["stable_fail"], m["n_eps"]) == (MINUTES, 2.2, 2.102, 0.331, 1, 3500)
	assert m["stable"] == m["succ"] == run["best_accuracy"] == 99.9   # one failed flight never reads 100.0
	assert [r["kind"] for r in run["reports"]] == ["scoring"]


def test_an_unscored_run_says_so_and_keeps_its_cost(bench):
	p = payload(bench, n="0")
	assert blocks(p)[0] == {"type": "text", "text": R.NOT_YET} and p["config"]["params"]["end_note"] == R.NOT_YET
	assert blocks(p)[1]["rows"][0][1:5] == ["not scored", "–", "4.5 h", "2.2"] and p["config"]["params"]["results"] == []
	assert p["experiments"][0]["extra_metrics"]["wall_min"] == MINUTES and "stable" not in p["experiments"][0]["extra_metrics"]


def test_the_arms_row_shows_while_only_another_lane_is_scored(bench):
	text, table, runs = blocks(payload(bench))
	assert text["text"] == R.NOT_YET and table["rows"][2][0] == R.LABELS[ARM] + R.WITH_ERROR and runs["rows"][0][1] == "not scored"


def test_a_half_flown_figure8_is_unknown_not_missing(bench):
	score(bench, periods=("3.5",))
	row = blocks(payload(bench))[1]["rows"][0]
	assert row[1] == "hold only" and row[-3] == "? | ? | 0.129" and row[-4] == "? | ? | 0.118"


def test_the_read_without_the_error_replaces_the_other_one(bench):
	score(bench), score(bench, no_error=True, pos=0.222)
	p = payload(bench, no_error=(one_row(R.LABELS[ARM], "1"),))
	table, runs = blocks(p)
	assert [r[0] for r in table["rows"]] == [ONE_REFERENCE, R.LABELS[PARENT] + R.WITH_ERROR + ", parent", R.LABELS[ARM]]   # the parent was never read without it: it says so
	done = dict(zip(runs["header"][:11], runs["rows"][0]))
	assert (done["thrust error"], done["pos m"]) == ("no", "0.222") and p["experiments"][0]["extra_metrics"]["pos"] == 0.222
	assert p["config"]["params"]["end_note"].endswith("without the random hover thrust error") and p["config"]["params"]["results"][0]["n"] == "1"


def test_a_half_done_read_without_the_error_is_not_shown(bench):
	score(bench), score(bench, periods=("3.5",), no_error=True, pos=0.222)
	assert payload(bench)["experiments"][0]["extra_metrics"]["pos"] == 0.331


def test_a_parent_is_shown_in_its_arms_condition(bench):
	r = reads_of(bench, no_error=(one_row(R.LABELS[PARENT]),))
	assert [x[0] for x in r._arm_rows([ARM], "")] == [ONE_REFERENCE, R.LABELS[PARENT] + R.WITH_ERROR + ", parent", R.LABELS[ARM] + R.WITH_ERROR]
	r = reads_of(bench, no_error=(one_row(R.LABELS[ARM]), one_row(R.LABELS[PARENT])))
	rows = r._arm_rows([ARM], "")
	assert [x[0] for x in rows] == [ONE_REFERENCE, R.LABELS[PARENT] + ", parent", R.LABELS[ARM]] and R.NO_ERROR_NOTE in R.page_notes(rows)


def test_peak_memory_of_an_older_run_comes_from_its_out(bench):
	run = parse_history([LOG[1], LOG[2].split("] ")[0] + "]"], "C200B")["C200B"].runs[0]
	out = bench.logs / "x.out"
	assert R.peak_gb(run, out) is None
	out.write_text("x\n" * 9000 + "          2669251320  peak memory footprint\n")
	assert round(R.peak_gb(run, out), 2) == 2.67


def test_parents():
	assert R.parent_of(ARM, "") == PARENT and R.parent_of(ARM, "other") == "other" and R.parent_of("ctrl187r3bp", "") == ""
	assert R.parent_of("ctrl207r3bv", "") == R.R3_BASE and R.parent_of("ctrl170r3bl", "") == "" and set(R.R3_PARENTS) <= set(R.LABELS)


def test_a_late_read_makes_an_old_flow_live_again(bench):
	h = parse_history(LOG[:3], "C200B")["C200B"]
	now = datetime(2026, 12, 25, tzinfo=timezone.utc)
	assert not importer.is_live(h, bench, now)
	for p in score(bench).glob("**/*.yaml"):
		os.utime(p, ((now - timedelta(hours=2)).timestamp(),) * 2)
	assert importer.is_live(h, bench, now) and not importer.is_live(h, bench, now + timedelta(days=2))


def test_the_real_pages_print_the_one_tables_rows(monkeypatch):
	monkeypatch.setenv("CTRL114_LIT_DATA", importer.TICK_LIT_DATA)
	paths = BenchPaths.from_env()
	if not (paths.logs / "ctrl200" / "data" / "test").is_dir():
		pytest.skip("not on this host")
	reads = R.TeacherFreeReads(paths)
	with F.score_caches(F.RESCORE_ABI, paths):
		one = R.one_table.build_one().tables()[0]
		printed = {lab: list(r) for lab, r in reads.rows_of(R.R3_NO_ERROR).items()}   # the arms the one table no longer shows keep their numbers on their pages
		with_error = {lab + R.WITH_ERROR: list(r) for lab, r in reads.rows_of(R.R3_TEST).items()}
		assert all(printed[r[0]] == list(r) for r in one.rows)
		for p in importer.runs_log_payloads({"C196A", "C198B", "C200B"}, True, paths):
			table = blocks(p)[0]
			assert table["header"] == list(one.header) and len(table["rows"]) == 3
			for r in table["rows"]:
				lab = r[0].removesuffix(", parent")
				assert r[1:] == (printed | with_error)[lab][1:], lab
	assert reads.minutes["ctrl200r3bfn_s2"] > 200


DAY_ARM = "ctrl223r3bfqd"
DAY_LOG = [x.replace("ctrl200r3bfn", DAY_ARM).replace("C200B", "C223DB") for x in LOG]


def score_day(paths, periods=("15", "5.5", "3.5")):
	"""The same made-up reads under the ordinary day's names."""
	old, new = score(paths, periods), paths.logs / "ctrl223" / "data" / "test"
	for p in old.glob("**/*.yaml"):
		q = new / p.relative_to(old).parent / p.name.replace("ctrl200r3bfn", DAY_ARM).replace("__all+", "__day+").replace("track_all+", "track_day+")
		q.parent.mkdir(parents=True, exist_ok=True)
		p.rename(q)


def day_payload(paths, scored=True):
	reads, day = R.TeacherFreeReads(paths), [one_row(R.DAY_REFERENCE), one_row(R.LABELS["ctrl216r3bfd"])]
	reads.__dict__["rows"] = {R.DAY: {x[0]: x for x in day + ([one_row(R.LABELS[DAY_ARM], "1")] if scored else [])}}   # a row of the old conditions would be a KeyError
	return F.build_payload(parse_history(DAY_LOG, "C223DB")["C223DB"], None, False, True, paths, reads=reads)


def test_an_ordinary_day_flow_shows_its_reads_beside_the_days_rows(bench):
	score_day(bench)
	p = day_payload(bench)
	table, runs = blocks(p)
	assert [r[0] for r in table["rows"]] == [R.DAY_REFERENCE, R.LABELS["ctrl216r3bfd"] + ", parent", R.LABELS[DAY_ARM]]
	assert len(table["header"]) == 1 + len(ONE_HOLD_COLS) + len(ONE_FIG8_COLS) and "tilt stable" not in str(table)   # the page's own columns
	done = dict(zip(runs["header"][:11], runs["rows"][0]))
	assert (done["TEST read"], done["thrust error"], done["succ %"], done["pos m"]) == ("done", R.DAY, "99.97", "0.331")
	assert p["config"]["params"]["end_note"].endswith("ordinary day (CTRL-219)") and R.NOT_YET not in str(p)


def test_an_ordinary_day_run_not_read_yet_says_so(bench):
	assert blocks(day_payload(bench, scored=False))[0]["text"] == R.NOT_YET


def test_an_arm_dropped_from_the_tables_keeps_its_pages():
	dropped = {r.run.removesuffix("_s{s}_15k") for r in DAY_DROPPED}
	assert {"ctrl223r3bfqd", "ctrl224r3bfqgd", "ctrl225r3bfqcd", "ctrl226r3bfqwd", "ctrl231r3bfqmd"} <= dropped <= set(R.DAY_ARMS) and not {r.run for r in DAY_DROPPED} & {r.run for r in DAY_ROWS}


def test_the_days_parents():
	assert R.parent_of("ctrl208r3bqd", "") == R.DAY_BASE and R.parent_of(R.DAY_BASE, "") == "" and R.parent_of(DAY_ARM, "") == "ctrl216r3bfd"
	assert set(R.DAY_PARENTS) <= set(R.DAY_ARMS) and not set(R.DAY_ARMS) & {run for run, _, _ in R.R3_TEST_RUNS}
