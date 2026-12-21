"""RivalLane: the spec's [[rival]] trainings, flown seed-major beside the phased_ga arms (CTRL-167).

One rival training at a time, nice 19 (a LIGHT runner: 2 threads, torch on MPS only while the GPU is idle via the
trainers' own gpu_gate; never counted against the heavy slots). Rival sN starts once its paired arm's sN is .done (the
trainer reads that run's argv); among the ready items the lowest seed goes first. On END rc=0 the lane writes
'MLP <id> TRAIN done (<N> min)' to runs.log (the line the tables' train-minutes column reads), touches
<story dir>/<id>.done and scores the id in its own flow (`--score-rival RIVAL:SEED`). The driver calls tick() from
every wait it already has, so the lane needs no thread.

CTRL-168 gates (the DWC rows): `after_rivals` (every seed of an earlier rival done: the B1 pick after the s1-s3 grid,
B1 --hp fixed after the pick), `requires` (files in the id's payload dir: the pick file), `score_ids` (() = nothing is
scored: the grid reads VAL only; the pick scores the s1-s3 heads it deploys) and `gpu` (start only while no IDS flow
runs: B2).
"""
import os
import subprocess
import time

from wnn.control_bench.experiment import host_guard as H


class RivalLane:
	def __init__(self, driver):
		self.d = driver
		self.flying = None   # (rival, seed, Popen, t0)

	def items(self) -> list:
		"""Every (rival, seed) in seed-major order."""
		rv = self.d.spec.rivals
		return [(r, s) for s in sorted({s for r in rv for s in r.seeds}) for r in rv if s in r.seeds]

	def done_marker(self, r, s):
		return self.d.out_dir / f"{r.controller_id(s)}.done"

	def ready(self, r, s) -> bool:
		paired = self.d.done_marker(self.d.tag(r.after, s)).exists()
		return (paired and not self.done_marker(r, s).exists() and not self.d.stopped(s) and self.rivals_done(r)
		        and self.files_ready(r, s) and (not r.gpu or self.ids_idle()))

	def rivals_done(self, r) -> bool:
		by_id = {x.id: x for x in self.d.spec.rivals}
		return all(self.done_marker(by_id[x], n).exists() for x in r.after_rivals for n in by_id[x].seeds)

	def files_ready(self, r, s) -> bool:
		if not r.requires:
			return True
		from wnn.control_bench.registry import mlp_ids as M
		base = os.path.dirname(M.payload_path(r.controller_id(s)))
		return all(os.path.exists(os.path.join(base, f)) for f in r.requires)

	def ids_idle(self) -> bool:
		return H._count(H.IDS_FLOW) == 0

	def pending(self) -> list:
		return [(r, s) for r, s in self.items() if not self.done_marker(r, s).exists()]

	def tick(self) -> None:
		"""Land a finished rival training; start the next ready one."""
		if self.flying is not None:
			if self.flying[2].poll() is None:
				return
			self.land()
		nxt = next(((r, s) for r, s in self.items() if self.ready(r, s)), None)
		if nxt is not None:
			self.start(*nxt)

	def start(self, r, s) -> None:
		cid = r.controller_id(s)
		self.d.log(f"{self.d.spec.log_tag} RIVAL-START {cid} [{r.what}] (paired {self.d.cid(r.after, s)})")
		with open(self.d.out_dir / f"train_{cid}.out", "w") as f:
			proc = subprocess.Popen(["nice", "-n", "19"] + r.argv(self.d.P.python, s), cwd="/tmp",
			                        env=self.d.child_env(r.env), stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
		self.flying = (r, s, proc, time.time())

	def land(self) -> None:
		r, s, proc, t0 = self.flying
		self.flying = None
		cid, minutes = r.controller_id(s), round((time.time() - t0) / 60)
		self.d.log(f"{self.d.spec.log_tag} RIVAL-END {cid} rc={proc.returncode} ({minutes} min)")
		if proc.returncode == 0:
			if cid.startswith("mlp"):   # a trained head (not the pick step): the tables' train-minutes line
				self.d.log(f"MLP {cid} TRAIN done ({minutes} min)")
			self.done_marker(r, s).touch()
			if r.scored_ids(s):
				self.d.spawn_rival_scoring(r, s)

	def drain(self) -> None:
		"""After the arms: fly every rival whose paired run is done (the rest stay pending, logged)."""
		while True:
			self.tick()
			if self.flying is None:
				break
			time.sleep(30)
		left = self.pending()
		if left:
			self.d.log(f"{self.d.spec.log_tag} RIVALS pending (paired run not done or stopped): "
			           f"{' '.join(r.controller_id(s) for r, s in left)}")

	def finish(self) -> None:
		"""An abort: land the rival in the air (its END line and scoring) before the driver exits."""
		if self.flying is not None:
			self.flying[2].wait()
			self.land()
