"""IDS swap-2 smoke CONFIRMATION (Luiz 01/12/2026). The 30/11 smoke (7642 cache OFF vs 7643 cache ON) matched on every
test_summaries cell and every GA Neurons iteration, but 5 of 23 grid_search rows differed in their running-best
columns (the final grid row and the picked winner were identical). Hypothesis: the grid's best-so-far depends on the
order its parallel points finish, independent of the cache. Test: ONE more cache-OFF clone (-cacheoff2); compare it
with 7642 (cache OFF).

  CONFIRMED  = cacheoff2 vs 7642: test_summaries + GA rows identical AND grid running-best rows differ, final grid
               row identical  -> the grid difference exists with the cache OFF too -> not a cache defect
  REFUTED    = cacheoff2 grid rows == 7642 grid rows exactly -> the cache changed the grid -> stand down
  OTHER      = anything else (GA / test_summaries differ) -> stand down

  --queue     POST the cacheoff2 flow via the dashboard API (Rule 2), verify, queue
  --verdict   after it completed: print the comparison, exit 0 = CONFIRMED, 1 = REFUTED/OTHER"""
import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import queue_ids_smoke_swap2 as S  # noqa: E402
import queue_ids56_vote_share_ab as Q  # noqa: E402
import queue_ids78_79_unswr as P  # noqa: E402

FIRST_OFF = 7642
TAG = "cacheoff2"


def queue(db) -> None:
	b = S.body(db, False)
	b["name"] = f"{S.NAME}-{TAG}"
	b["description"] = b["description"].replace("Pair: the -cacheoff / -cacheon flows must be bit-identical",
		f"CONFIRMATION repeat of {FIRST_OFF} (cache OFF twice): is the grid running-best order-dependent?")
	Q.check(b["name"], b["config"]["params"])
	P.queue(db, [b])


def rows(db, fid: int) -> dict:
	it = db.execute("""select e.phase_type, i.iteration_num, i.best_ce, i.best_f1, i.best_fpr
		from iterations i join experiments e on e.id = i.experiment_id where e.flow_id=?
		order by e.sequence_order, i.iteration_num""", (fid,)).fetchall()
	ts = db.execute("""select e.phase_type, t.test_point, t.genome_type, t.genome_hash, t.threshold_metadata
		from test_summaries t join experiments e on e.id = t.experiment_id where t.flow_id=?
		order by e.sequence_order, t.test_point, t.genome_type""", (fid,)).fetchall()
	return {"grid": [r for r in it if r[0] == "grid_search"], "ga": [r for r in it if r[0] != "grid_search"], "tests": ts}


def verdict(db) -> int:
	fid, status = db.execute("select id, status from flows where name=?", (f"{S.NAME}-{TAG}",)).fetchone()
	assert status == "completed", (fid, status)
	a, b = rows(db, FIRST_OFF), rows(db, fid)
	same = {k: a[k] == b[k] for k in a}
	ndiff = sum(x != y for x, y in zip(a["grid"], b["grid"]))
	final_same = bool(a["grid"]) and a["grid"][-1] == b["grid"][-1]
	print(f"{FIRST_OFF} (off) vs {fid} (off2): tests {'IDENTICAL' if same['tests'] else 'DIFFER'} ({len(a['tests'])}) · "
		f"GA rows {'IDENTICAL' if same['ga'] else 'DIFFER'} ({len(a['ga'])}) · grid rows differing {ndiff}/{len(a['grid'])} · "
		f"final grid row {'identical' if final_same else 'DIFFERS'}")
	if same["tests"] and same["ga"] and ndiff > 0 and final_same:
		print("CONFIRMED: two cache-OFF runs differ in the grid running-best too -> the 30/11 smoke difference is grid ordering, not the cache")
		return 0
	print("REFUTED" if same["tests"] and same["ga"] and ndiff == 0 else "OTHER", "-> stand down")
	return 1


if __name__ == "__main__":
	ap = argparse.ArgumentParser()
	g = ap.add_mutually_exclusive_group(required=True)
	g.add_argument("--queue", action="store_true")
	g.add_argument("--verdict", action="store_true")
	a = ap.parse_args()
	db = sqlite3.connect(Q.DB, uri=True)
	if a.queue:
		queue(db)
	else:
		sys.exit(verdict(db))
