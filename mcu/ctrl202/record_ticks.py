#!/usr/bin/env python3
"""CTRL-202: replay the standard TEST flights and record every tick a controller sees and commands.

The controller workspace (core + controller, repo read-only) is copied to --work, tick_rec.rs and its call sites are added
to the COPY, and fly_ticks.py runs inside a cargo test whose `ram_controller` module is that build: the standard scorers
fly, no wheel is built or installed. fly_ticks.py checks every flown unit against the stored TEST read.

Every R3-B memory and CTRL-204 rival first flies the two starts of start_flights.rs. --rival-export instead writes the C ports'
constants, the tuned MPCOF's tables and its flights from the same starts.

  python mcu/ctrl202/record_ticks.py --work DIR --out DIR --controllers "r3b:187:1,mpcof,pid" --cells hold,fig8_3.5
"""
import argparse
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ACCEL = REPO / "src/wnn/ram/strategies/accelerator"
VENV = Path("/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv")

# (file, text that must occur exactly once, replacement): the call sites, on the copy only.
PATCHES = (
	("lib.rs", "#[pymodule]\nfn ram_controller(m: &Bound<'_, PyModule>) -> PyResult<()>\n{\n",
	 "#[cfg(test)]\nmod tick_rec;\n#[cfg(test)]\nmod ctrl51_export;\n#[cfg(test)]\nmod rival_export;\n#[cfg(test)]\nmod start_flights;\n#[pymodule]\nfn ram_controller(m: &Bound<'_, PyModule>) -> PyResult<()>\n{\n"
	 "\t#[cfg(test)]\n\tm.add_function(wrap_pyfunction!(crate::tick_rec::c202_flush, m)?)?;\n"),
	("wnn_pilot.rs", "\tc.seed_att_estimator(q);\n",
	 "\tc.seed_att_estimator(q);\n\t#[cfg(test)]\n\tcrate::tick_rec::wnn_begin(ep, q, yaw_from_quat_rs(q), s1.map_or(0.0, |s| s.collective_pwm(ep, anchor.gravity, anchor.k_thrust)));\n"),
	("wnn_pilot.rs", "\t(c.step(gyro, accel, target), pre)\n",
	 "\tlet pwm = c.step(gyro, accel, target);\n\t#[cfg(test)]\n\tif let Some(s1) = s1\n\t{\n\t\tlet (m, v) = (sim.pos_obs(), c.vert_obs());\n"
	 "\t\tcrate::tick_rec::wnn_tick(gyro, accel, target, [v[0], s1.target_altitude - m[2], m[5], v[1]], c, c.horiz_obs(), &pwm);\n\t}\n\t(pwm, pre)\n"),
	("rival_pilot.rs", "\t\tself.alt_int = self.alt_int0;\n",
	 "\t\tself.alt_int = self.alt_int0;\n\t\t#[cfg(test)]\n\t\tcrate::tick_rec::rival_begin(init_q);\n"),
	("rival_pilot.rs", "\t\tlet cmd = match self.over_rate.as_mut()\n",
	 "\t\tlet mut rec_target = trk_cmd.map_or(law.target, |c| c.target);\n\t\tlet mut rec_label = [0.0f64; 4];\n\t\tlet cmd = match self.over_rate.as_mut()\n"),
	("rival_pilot.rs", "\t\t\t\tlet label = self.teacher.ctbr_label(q, gyro, tgt, law.ctbr_outer_hold, coll)?;\n",
	 "\t\t\t\tlet label = self.teacher.ctbr_label(q, gyro, tgt, law.ctbr_outer_hold, coll)?;\n\t\t\t\trec_target = tgt;\n\t\t\t\trec_label = label;\n"),
	("rival_pilot.rs", "\t\tOk(RivalDecision {",
	 "\t\t#[cfg(test)]\n\t\tcrate::tick_rec::rival_tick(crate::tick_rec::RivalTick {\n"
	 "\t\t\tf32s: [&gyro[..], &accel[..], &q[..], &la[..], &[s1.map_or(0.0, |c| c.target_altitude) - mz, mvz, mx, my, mvx, mvy][..]].concat(),\n"
	 "\t\t\ttrack: sim.reference().map(|(tab, k)| {\n\t\t\t\tlet (e, ev) = tab.errors(k, [mx, my, mz, mvx, mvy, mvz]);\n"
	 "\t\t\t\tlet ff = tab.feed_forward(k, law.track_law.as_ref().map_or(0.0, |l| l.k_d()));\n\t\t\t\t[e[0], e[1], ev[0], ev[1], ff[0], ff[1]]\n\t\t\t}),\n"
	 "\t\t\ttarget: rec_target,\n\t\t\tlabel: rec_label,\n\t\t\tpwm: [cmd[0] as f32, cmd[1] as f32, cmd[2] as f32, cmd[3] as f32],\n\t\t\talt_shaped: alt_law.0,\n\t\t});\n"
	 "\t\t#[cfg(not(test))]\n\t\tlet _ = (rec_target, rec_label);\n\t\tOk(RivalDecision {"),
	# CTRL-204's fair rivals: their ticks, and both kinds of scorer first fly the starts when fly_ticks.py asks.
	("rival_probe.rs", '\t\tself.fair.as_mut().expect("checked").decide(law, sim.reference(), &m).map(Some)\n',
	 '\t\tlet f = self.fair.as_mut().expect("checked");\n\t\tlet pwm = f.decide(law, sim.reference(), &m)?;\n'
	 "\t\t#[cfg(test)]\n\t\tcrate::start_flights::fair_tick(f, sim.reference(), &m, &pwm);\n\t\tOk(Some(pwm))\n"),
	("fair_outer.rs", "\tfn feed_forward(&self,", "\tpub(crate) fn feed_forward(&self,"),
	("fair_pilot.rs", "\tpub(crate) fn reset(&mut self)\n",
	 "\t#[cfg(test)]\n\tpub(crate) fn rec_state(&self) -> ([f32; 2], [f64; 3], f64)\n\t{\n\t\t(self.target, self.rate_sp, self.coll)\n\t}\n\n"
	 "\t#[cfg(test)]\n\tpub(crate) fn rec_feed_forward(&self, tab: &RefTable, k: usize) -> [[f64; 2]; 2]\n\t{\n"
	 "\t\tlet at = k + self.outer.lead();\n\t\t[self.outer.feed_forward(tab, at), self.outer.feed_forward(tab, at.saturating_sub(self.every))]\n\t}\n\n"
	 "\tpub(crate) fn reset(&mut self)\n"),
	("cpu_score.rs", "\t// G5: what the per-step attitude error is measured against (LEVEL = legacy).\n",
	 "\t#[cfg(test)]\n\tcrate::start_flights::wnn_starts(c, stage1, target, anchor);\n"
	 "\t// G5: what the per-step attitude error is measured against (LEVEL = legacy).\n"),
	("dagger_train.rs", '\tcrate::track_fail::TrackFailAcc::check_m(fail_m, "score_classical_baseline")',
	 "\t#[cfg(test)]\n\tcrate::start_flights::fair_starts(fair.as_ref(), (alt_pd_omega, alt_pd_zeta, alt_pd_max_delta), nominal_mass_kg(af_pid_hover_n, 0.0, af_gravity), alt_integral, (est_kp, est_ki));\n"
	 '\tcrate::track_fail::TrackFailAcc::check_m(fail_m, "score_classical_baseline")'),
	("track_law.rs", "\t/// The tilt at row k against a state [x, y, z, vx, vy, vz].\n",
	 "\t#[cfg(test)]\n\tpub(crate) fn k_d(&self) -> f64\n\t{\n\t\tself.k_d\n\t}\n\n\t/// The tilt at row k against a state [x, y, z, vx, vy, vz].\n"),
)


def copy_workspace(rs: Path):
	"""core + controller + lockfile into a private workspace, patched."""
	for sub in ("core", "controller"):
		shutil.rmtree(rs / sub, ignore_errors=True)
		shutil.copytree(ACCEL / sub, rs / sub, ignore=shutil.ignore_patterns("target"))
	shutil.copy(ACCEL / "Cargo.lock", rs / "Cargo.lock")
	(rs / "Cargo.toml").write_text('[workspace]\nmembers = ["core", "controller"]\nresolver = "2"\n')
	shutil.copy(REPO / "rust-toolchain.toml", rs / "rust-toolchain.toml")
	for module in (HERE / "tick_rec.rs", HERE / "rival_export.rs", HERE / "start_flights.rs", HERE.parent / "ctrl51/ctrl51_export.rs"):
		shutil.copy(module, rs / "controller" / module.name)
	for name, old, new in PATCHES:
		p = rs / "controller" / name
		text = p.read_text()
		if text.count(old) != 1:
			raise SystemExit(f"{name}: expected one {old!r}, found {text.count(old)}")
		p.write_text(text.replace(old, new))


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--work", type=Path, required=True)
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--controllers", default="")
	ap.add_argument("--rival-export", action="store_true")
	ap.add_argument("--cells", default="hold,fig8_3.5")
	ap.add_argument("--units", default="99990101,99990118")
	ap.add_argument("--episodes", type=int, default=4, help="episodes recorded per unit (every one of the 100 is flown)")
	ap.add_argument("--starts", type=Path, help="where the flights from the starts go (<name>_nominal|upset.f64, starts.yaml); default --out")
	ap.add_argument("--start-episodes", type=int, default=20, help="flights per start (CTRL-211: more; the first 20 are always CTRL-202's)")
	ap.add_argument("--start-records", type=int, default=20, help="how many of them are recorded tick by tick")
	ap.add_argument("--keep-workspace", action="store_true")
	o = ap.parse_args()
	rs = o.work / "rs"
	rs.mkdir(parents=True, exist_ok=True)
	for d in (o.out, o.starts or o.out):
		d.mkdir(parents=True, exist_ok=True)
	if not o.keep_workspace:
		copy_workspace(rs)
	site = next((VENV / "lib").glob("python3*")) / "site-packages"
	home = subprocess.run([VENV / "bin/python", "-c", "import sys; print(sys.base_prefix)"], capture_output=True, text=True, check=True).stdout.strip()
	env = dict(os.environ, CARGO_TARGET_DIR=str(rs / "target"), CARGO_BUILD_JOBS="2", PYO3_PYTHON=str(VENV / "bin/python"), PYTHONHOME=home,
	           PYTHONPATH=f"{REPO / 'src'}:{REPO / 'src/wnn'}:{site}", RAYON_NUM_THREADS="1", WNN_CONTROLLER_GPU_EVAL="0", ALLIN_POS_SENSOR="mocap",
	           C202_SCRIPT=str(HERE / "fly_ticks.py"), C202_OUT=str(o.out), C202_CONTROLLERS=o.controllers, C202_CELLS=o.cells,
	           C202_UNITS=o.units, C202_EPS=str(o.episodes if not o.rival_export else 1000), C202_RIVAL_DIR=str(o.starts or o.out),
	           C202_START_EPISODES=str(o.start_episodes), C202_START_RECORDS=str(o.start_records))
	test = "c202_export_rivals" if o.rival_export else "c202_run_script"
	cmd = ["nice", "-n", "15", "cargo", "test", "--release", "-p", "ram_controller", "--lib", "--no-default-features", test, "--", "--nocapture"]
	raise SystemExit(subprocess.run(cmd, cwd=rs, env=env).returncode)


if __name__ == "__main__":
	main()
