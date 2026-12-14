"""The scoring stages of a run / a score-only controller -> the exact commands (WNN-7: the ONLY place scoring commands
are built; the old per-story drivers each carried their own score_track / allin_mocap / probe / sat / hold_trace).

Stage syntax (ExperimentSpec.scoring.stages / ScoreEntry.stages):
  track:<cell>[@T1,T2..][/each]   scoring/track.py score <k> --T <periods> --cell <cell>; /each = one call per period
  allin                            scoring/allin.py score <k> --horizon 10 --pos-sensor <sensor>
  allin_pos                        scoring/allin_pos.py <k> --horizon 10
  probe                            per probe period: fail_probe dump <pair> / dump <k> / report <k> --vs <pair>
  sat | sat_pair                   probes/sat_probe.py <k | pair> --T <sat_T> --cell all
  satobs                           probes/sat_probe.py <k> --student-obs 32 --student-T 3.5,5.5,hold (CTRL-127: every
                                   input row's own observed values vs its cuts, quantiles; JSON in ctrl116/diag)
  <track | allin stage>+own        CTRL-152: the same command + --err-ref own — the err° / steady° column against the
                                   row's own teacher law ('+ref-own' cache), beside THE read (never replacing it)
  hold_trace                       probes/hold_trace.py <k> --unit <u> for the run's worst hold-fail units (runtime)
Every step's env is exactly what the old drivers passed (the gate compares them): the sensor env where the scorer
needs it, RAYON_NUM_THREADS = the stage threads, nice 15; the fail-probe report reads caches only (no env, no nice).
"""
import dataclasses as dc
from dataclasses import dataclass


@dataclass(frozen=True)
class ScoreStep:
	label: str          # the runs.log word: TRACK, ALLIN, PROBE, SAT, HOLDTRACE
	module: str         # python -m <module>
	args: tuple
	env: tuple          # ((name, value), ..) on top of the driver's child env
	nice: bool = True
	note: str = ""      # what the log line says before the result

	def argv(self, python: str) -> list:
		return (["nice", "-n", "15"] if self.nice else []) + [python, "-m", self.module] + list(self.args)


TRACK = "wnn.control_bench.scoring.track"
ALLIN = "wnn.control_bench.scoring.allin"
ALLIN_POS = "wnn.control_bench.scoring.allin_pos"
FAIL_PROBE = "wnn.control_bench.probes.fail_probe"
SAT = "wnn.control_bench.probes.sat_probe"
HOLD_TRACE = "wnn.control_bench.probes.hold_trace"
SATOBS_T = "3.5,5.5,hold"   # CTRL-127: the student-obs periods (hold = hover)


def _g(t) -> str:
	return f"{float(t):g}"


def _track(k, stage, sc, threads):
	head, _, rest = stage.partition(":")
	cell, _, mode = rest.partition("/")
	cell, _, ts = cell.partition("@")
	periods = [float(x) for x in ts.split(",")] if ts else list(sc.periods)
	env = (("ALLIN_POS_SENSOR", sc.pos_sensor), ("RAYON_NUM_THREADS", str(threads)))
	groups = [[t] for t in periods] if mode == "each" else [periods]
	return [ScoreStep("TRACK", TRACK, ("score", k, "--T", ",".join(_g(t) for t in g), "--cell", cell), env,
	                  note=f"track {cell}" + (f" T={_g(g[0])}" if mode == "each" else "")) for g in groups]


def _probe(k, pair, sc, threads):
	"""dump pair / dump k / report k --vs pair, all on the scoring sensor: report reads the dumps by their sensor tag, so
	it needs ALLIN_POS_SENSOR too (no RAYON: it only reads JSON). Without it report looked for truth dumps (C127Q s1 rc=1)."""
	env = (("ALLIN_POS_SENSOR", sc.pos_sensor), ("RAYON_NUM_THREADS", str(threads)))
	out = []
	for t in sc.probe_periods:
		T = _g(t)
		out += [ScoreStep("PROBE", FAIL_PROBE, ("dump", pair, "--T", T, "--cell", "all"), env, note=f"{k} all T={T} vs {pair}"),
		        ScoreStep("PROBE", FAIL_PROBE, ("dump", k, "--T", T, "--cell", "all"), env, note=f"{k} all T={T} vs {pair}"),
		        ScoreStep("PROBE", FAIL_PROBE, ("report", k, "--T", T, "--cell", "all", "--vs", pair),
		                  (("ALLIN_POS_SENSOR", sc.pos_sensor),), nice=False,
		                  note=f"{k} all T={T} vs {pair}")]
	return out


def steps(k: str, pair: str, stages: tuple, sc, threads: int) -> list:
	"""Every command of the stages for controller k (pair = its probe / SAT partner, '' for none)."""
	env = (("ALLIN_POS_SENSOR", sc.pos_sensor), ("RAYON_NUM_THREADS", str(threads)))
	out = []
	for stage in stages:
		if stage.endswith("+own"):   # CTRL-152: the own-law column of a track / allin stage
			own = [dc.replace(st, args=st.args + ("--err-ref", "own"), note=st.note + " [own teacher law]")
			       for st in steps(k, pair, (stage[:-len("+own")],), sc, threads)]
			if not all(st.module in (TRACK, ALLIN) for st in own):
				raise ValueError(f"stage {stage!r}: +own applies to track / allin stages only")
			out += own
			continue
		kind = stage.split(":")[0]
		if kind == "track":
			out += _track(k, stage, sc, threads)
		elif kind == "allin":
			out.append(ScoreStep("ALLIN", ALLIN, ("score", k, "--horizon", "10", "--pos-sensor", sc.pos_sensor),
			                     (("RAYON_NUM_THREADS", str(threads)),), note=f"(hold all-in 10 s + pos sensor {sc.pos_sensor})"))
		elif kind == "allin_pos":
			out.append(ScoreStep("ALLIN", ALLIN_POS, (k, "--horizon", "10"), env, note="pos over the non-failed episodes"))
		elif kind == "probe":
			out += _probe(k, pair, sc, threads)
		elif kind in ("sat", "sat_pair"):
			who = k if kind == "sat" else pair
			out.append(ScoreStep("SAT", SAT, (who, "--T", _g(sc.sat_T), "--cell", "all"), env,
			                     note=who + ("" if kind == "sat" else " (pair partner)")))
		elif kind == "satobs":
			out.append(ScoreStep("SAT", SAT, (k, "--student-obs", "32", "--student-T", SATOBS_T, "--seed", "116"),
			                     (("RAYON_NUM_THREADS", str(threads)),), note=f"{k} student obs"))
		elif kind == "hold_trace":
			out.append(ScoreStep("HOLDTRACE", HOLD_TRACE, (k, "--unit", "<hold-fail unit>"), env,
			                     note=f"up to {sc.hold_trace_units} worst hold-fail units, resolved after ALLIN"))
	return out


def hold_trace_steps(k: str, units: list, sc, threads: int) -> list:
	env = (("ALLIN_POS_SENSOR", sc.pos_sensor), ("RAYON_NUM_THREADS", str(threads)))
	return [ScoreStep("HOLDTRACE", HOLD_TRACE, (k, "--unit", str(u)), env, note=f"{k} u{u}") for u in units]
