"""CTRL-170: the Python half of the teacher-free arms R3 and route 1 (needs the ABI-112 controller wheel).

  1. the HOLD gate (hold_gate.py): the three criteria and their edges, err / stable never gated;
  2. RewardWriteConfig R3 arms (r3q / r3b): perturb on, declared 5,000 iterations, refusals; R / R2 arms unchanged;
  3. RolloutImprovementConfig (rpiq / rpib): declared defaults, RPI-B writes through the vote round, QUAD refuses a vote;
  4. run_setup: the CTRL-170 arms are the HOLD arms and file under ctrl170; the HOLD argv transformation;
  5. the wheel exports the CTRL-170 entry points and TeacherFreeGuard leaves them open;
  6. route 1's declared HOLD SWITCH (W 10 -> W = H = 50 once, after round 2, if pooled acceptance < 5 %);
  7. the reference-row scorer's plumbing (ref_score.py / scoring_cell.py) without flying anything.
Run: python tests/control_bench_ctrl170_teacher_free_test.py   (or pytest)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import wnn.control._accel as A  # noqa: E402
from wnn.control.reward_write_config import RewardWriteConfig, gate_iterations  # noqa: E402
from wnn.control.rollout_improvement_config import RolloutImprovementConfig  # noqa: E402
from wnn.control.teacher_free_guard import TeacherFreeGuard  # noqa: E402
from wnn.control_bench.teacher_free import hold_gate as H  # noqa: E402
from wnn.control_bench.teacher_free import run_setup as S  # noqa: E402


def _scored(ret, track_fail, pos_rows, err=30.0, stable=0.0):
	return dict(sf_return=ret, track_fail=track_fail, err=err, stable=stable, rows=[dict(pos=p) for p in pos_rows])


EMPTIES = [dict(sf_return=v) for v in (800.0, 810.0, 820.0, 790.0, 830.0)]   # mean 810, SD ~15.8 -> bar ~857.4


def test_hold_gate_criteria():
	v = H.verdict(_scored(900.0, 0.15, [0.3, 0.4, 0.6]), EMPTIES)
	assert v["passed"] and v["criteria"] == dict(a=True, b=True, c=True)
	assert abs(v["succ"] - 0.85) < 1e-12 and v["pos_median"] == 0.4
	assert not H.verdict(_scored(850.0, 0.15, [0.3]), EMPTIES)["criteria"]["a"]
	assert not H.verdict(_scored(900.0, 0.21, [0.3]), EMPTIES)["criteria"]["b"]
	assert H.verdict(_scored(900.0, 0.20, [0.3]), EMPTIES)["criteria"]["b"]          # succ 80 % passes
	assert not H.verdict(_scored(900.0, 0.1, [0.4, 0.6, 0.7]), EMPTIES)["criteria"]["c"]
	assert H.verdict(_scored(900.0, 0.1, [0.5]), EMPTIES)["criteria"]["c"]            # 0.5 m passes
	# err / stable never gate: a teacher-referenced disaster still passes
	assert H.verdict(_scored(900.0, 0.1, [0.3], err=60.0, stable=0.0), EMPTIES)["passed"]
	assert "teacher-referenced" in H.line(_scored(900.0, 0.1, [0.3]), v)


def test_r3_config():
	q = RewardWriteConfig.for_arm("r3q")
	assert q.perturb and q.accumulate and q.iterations == 5000 and q.bank_delta == 0.0625 and q.memory_mode == "QUAD_WEIGHTED"
	assert RewardWriteConfig.for_arm("r3b").memory_mode == "BINARY"
	assert gate_iterations("r3q") == 5000 and gate_iterations("r2q") == 20000 and gate_iterations("rq") == 300
	assert not RewardWriteConfig.for_arm("r2q").perturb and not RewardWriteConfig.for_arm("rq").perturb
	for bad in (dict(arm="r2q", accumulate=True, perturb=True), dict(arm="r3q", accumulate=True, perturb=False),
	            dict(arm="r3q", accumulate=True, perturb=True, bank_delta=0.0)):
		try:
			RewardWriteConfig(**bad)
			raise AssertionError(f"accepted {bad}")
		except ValueError:
			pass



def test_r3q_fix_config_and_log_text():
	"""R3-Q fix (controller ABI 112): step_evidence default "reset" (the declared rule), "keep" accepted, anything else
	refused; R3 reads no eps (logged n/a), R / R2 do; the commit phrase carries `saturated` only when the row has it."""
	from wnn.control.reward_write_trainer import RewardWriteTrainer as T
	q = RewardWriteConfig.for_arm("r3q")
	assert q.step_evidence == "reset" and RewardWriteConfig.for_arm("r3q", step_evidence="keep").step_evidence == "keep"
	try:
		RewardWriteConfig.for_arm("r3q", step_evidence="decay")
		raise AssertionError("accepted step_evidence decay")
	except ValueError:
		pass
	assert not q.reads_eps and not RewardWriteConfig.for_arm("r3b").reads_eps
	assert RewardWriteConfig.for_arm("r2b").reads_eps and RewardWriteConfig.for_arm("rq").reads_eps
	assert T.eps_text(dict(eps=None)) == "n/a" and T.eps_text(dict(eps=0.05)) == "0.050"
	row = dict(committed=3, changed=2, cap=10, capped=1)
	assert T.commit_text(row) == "committed 3 changed 2 (cap 10, withheld 1)"
	assert T.commit_text(dict(row, saturated=7)) == "committed 3 saturated 7 changed 2 (cap 10, withheld 1)"

def test_rpi_config():
	q = RolloutImprovementConfig.for_arm("rpiq")
	assert (q.rounds, q.points, q.delta, q.hold, q.horizon, q.draws, q.dead_band, q.vote_share) == (20, 2000, 0.0625, 10, 50, 2, 0.0, None)
	assert RolloutImprovementConfig.for_arm("rpib").vote_share == 0.1
	for bad in (dict(arm="rpiq", vote_share=0.1), dict(arm="rpiq", draws=3), dict(arm="rpiq", hold=60, horizon=50)):
		try:
			RolloutImprovementConfig(**bad)
			raise AssertionError(f"accepted {bad}")
		except ValueError:
			pass


def test_run_setup_hold_arms():
	assert set(S.HOLD_ARMS) == {"r3q", "r3b", "rpiq", "rpib"}
	assert S.story_of("r3q") == S.story_of("rpib") == "ctrl170" and S.story_of("r2q") == "ctrl147"
	argv = ["--track", "fig8", "--track-eval-T", "5.5", "--track-hold-frac", "0.25"]
	held = S.hold_argv(argv)
	assert held == ["--track", "fig8", "--track-hold-frac", "1.0"]
	assert all(a in S.ARMS for a in S.HOLD_ARMS)


def test_wheel_exports_and_guard_leaves_them_open():
	assert A.ABI_VERSION >= 103  # the CTRL-170 exports landed in 103
	names = ("reward_write_iteration_bank", "output_bank_asymmetry", "rollout_improvement_round")
	with TeacherFreeGuard():
		for n in names:
			assert hasattr(A, n), n
			assert getattr(getattr(A, n), "__name__", "") != "blocked", n


def _rows(*pairs):
	return [dict(labels=l, branched=b) for l, b in pairs]


def test_rpi_hold_switch_rule():
	k = RolloutImprovementConfig.for_arm("rpiq")
	assert (k.switch_after, k.switch_acceptance) == (2, 0.05)
	assert k.switches_hold(_rows((40, 2000), (50, 2000)), 10)          # 2.25 % < 5 %
	assert not k.switches_hold(_rows((100, 2000), (100, 2000)), 10)    # exactly 5 % does not switch
	assert not k.switches_hold(_rows((0, 2000)), 10)                   # only after round 2
	assert not k.switches_hold(_rows((0, 2000), (0, 2000), (0, 2000)), 10)   # and only then
	assert not k.switches_hold(_rows((0, 2000), (0, 2000)), 50)        # already W = H
	assert not RolloutImprovementConfig(arm="rpiq", switch_acceptance=0.0).switches_hold(_rows((0, 2000), (0, 2000)), 10)


def test_rpi_trainer_switches_once():
	from wnn.control.rollout_improvement_trainer import RolloutImprovementTrainer

	class Cfg:
		dt = 0.001
	logs = []
	t = RolloutImprovementTrainer(None, Cfg(), RolloutImprovementConfig.for_arm("rpiq"), log=logs.append)
	t.history = _rows((10, 2000), (20, 2000))
	t.maybe_switch()
	assert (t.hold, t.switched_at) == (50, 2) and "HOLD SWITCH" in logs[0]
	t.history += _rows((0, 2000))
	t.maybe_switch()
	assert len(logs) == 1 and t.hold == 50


def test_ref_score_plumbing():
	from dataclasses import fields
	from wnn.control_bench.teacher_free import ref_score as RS
	from wnn.control_bench.teacher_free.run_setup import TeacherFreeRun
	from wnn.control_bench.teacher_free.scoring_cell import ScoringCell
	o = RS.parse(["--ref", "r2lq", "--seed", "1"])
	assert (o.ref, o.replicates, o.val_units) == ("r2lq", 5, None)
	assert RS.r2l_artifact("r2lq", 1).endswith("/ctrl147/data/ctrl147r2lq_s1_m100000.npz")
	# R2L-B (Luiz 21/12): the BINARY twin, on the r2b setup
	assert RS.parse(["--ref", "r2lb"]).ref == "r2lb" and RS.R2L_ARMS["r2lb"] == "r2b"
	assert RS.r2l_artifact("r2lb", 1).endswith("/ctrl147/data/ctrl147r2lb_s1_m100000.npz")
	# a ScoringCell carries every field val_gate.score_units / replicate_units read from a TeacherFreeRun
	need = {"tag", "a", "ec0", "seeds", "spec", "genome", "thresholds"}
	assert need <= {f.name for f in fields(ScoringCell)} and need <= {f.name for f in fields(TeacherFreeRun)}
	held = S.hold_argv(["--steps", "5000", "--track-eval-T", "5.5", "--track-hold-frac", "0.25"])
	assert held == ["--steps", "5000", "--track-hold-frac", "1.0"]   # replaced, never duplicated


if __name__ == "__main__":
	for name, fn in list(globals().items()):
		if name.startswith("test_") and callable(fn):
			fn()
			print(f"ok  {name}")
