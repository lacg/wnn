"""CTRL-183: the shared scoring slot and the position pass.

  1. a waiting RUN is scored before a rival's next stage; two scorers never hold the slot together;
  2. a rival takes the slot stage by stage, a run keeps it for all its stages;
  3. allin_pos: 0 non-failed episodes write an empty pos_ok (it was a ZeroDivisionError); a normal merge is unchanged;
  4. traced_pos: the scorer's f32 step mean, refused when the traced err or side is not the full call's.
Run: pytest tests/control_bench_ctrl183_scoring_queue_test.py   (no wheel, no caches)
"""
import contextlib
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from wnn.control_bench.experiment import driver as D  # noqa: E402
from wnn.control_bench.experiment import host_guard as H  # noqa: E402
from wnn.control_bench.scoring import allin_pos as P  # noqa: E402

FORK = mp.get_context("fork")


def _say(log, line):
	with open(log, "a") as f:   # one append per event: the file order is the order the lock saw
		f.write(line + "\n")


def _rival(lock, log, first_in):
	for i in range(3):
		with H.rival_slot(lock):
			_say(log, f"in rival{i}")
			first_in.set()
			time.sleep(0.6)
			_say(log, f"out rival{i}")


def _run(lock, log):
	with H.run_slot(lock):
		_say(log, "in run")
		time.sleep(0.2)
		_say(log, "out run")


def test_a_waiting_run_goes_before_the_rivals_next_stage(tmp_path):
	lock, log, first_in = tmp_path / "scoring.lock", tmp_path / "events", FORK.Event()
	rival = FORK.Process(target=_rival, args=(lock, log, first_in))
	rival.start()
	assert first_in.wait(10)
	run = FORK.Process(target=_run, args=(lock, log))
	run.start()
	rival.join(20), run.join(20)
	assert log.read_text().split("\n")[:-1] == [f"{w} {who}" for who in ("rival0", "run", "rival1", "rival2") for w in ("in", "out")]


class _Driver(D.ExperimentDriver):
	def __init__(self):   # only what score / score_stagewise read
		self.P = type("Paths", (), {"scoring_lock": "LOCK"})

	def run_steps(self, k, pair, stages, threads, env=()):
		return list(stages)

	def score_step(self, k, tag, st, threads):
		self.seen.append(st)


@pytest.mark.parametrize("call,want", [
	(lambda d: d.score("k", "", "k", ("a", "b"), 1), ["+run", "a", "b", "-run"]),
	(lambda d: d.score_stagewise("k", ("a", "b"), 1, ()), ["+rival", "a", "-rival", "+rival", "b", "-rival"])])
def test_slot_span(monkeypatch, call, want):
	d = _Driver()
	d.seen = []

	def slot(name):
		@contextlib.contextmanager
		def f(path):
			d.seen.append(f"+{name}")
			yield
			d.seen.append(f"-{name}")
		return f
	monkeypatch.setattr(H, "run_slot", slot("run"))
	monkeypatch.setattr(H, "rival_slot", slot("rival"))
	call(d)
	assert d.seen == want


@pytest.mark.parametrize("fails,rows,pos_ok", [(3500, lambda u: [u, 0.0, 0], None), (1750, lambda u: [u, 5.0, 50], 0.1)])
def test_merge(monkeypatch, tmp_path, capsys, fails, rows, pos_ok):
	stem = str(tmp_path / "mlpdwcb2_s1__all__10s")
	monkeypatch.setattr(P, "base", lambda k, h: stem)
	P.ry.dump(dict(fails=fails, pos=2.11, episodes=3500), stem + ".yaml")
	P.ry.dump([rows(u) for u in P.UNITS], stem + ".posok.part0of1.yaml")
	P.merge("mlpdwcb2_s1", 10.0)
	d = P.ry.load(stem + ".yaml")
	assert d["pos"] == 2.11 and d["episodes_ok"] == 3500 - fails
	assert d["pos_ok"] is None if pos_ok is None else d["pos_ok"] == pytest.approx(pos_ok)
	assert "pos(non-failed)" in capsys.readouterr().out   # the driver's summary line


def _trace(err_deg, failed, steps=4):
	R = np.zeros((steps, P.TRACE_ROW))
	R[:, 13], R[:, 14], R[:, 35], R[:, 36] = 0.3, 0.4, np.radians(err_deg), failed
	return R


def test_traced_pos_gates():
	R = _trace(2.0, 0)
	err = float(np.degrees(float(np.float32(np.radians(2.0)))))
	assert P.traced_pos("e", R, err, False) == pytest.approx(0.5, abs=1e-6)
	with pytest.raises(SystemExit):
		P.traced_pos("e", R, err + 0.01, False)   # another episode
	with pytest.raises(SystemExit):
		P.traced_pos("e", R, err, True)           # the wrong side
	assert P.traced_pos("e", _trace(80.0, 1)[:2], P.SENT, True) == pytest.approx(0.5, abs=1e-6)   # diverged: / the steps it flew
