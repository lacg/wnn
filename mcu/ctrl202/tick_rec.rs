//! CTRL-202: flight-tick recorder. NOT part of the repo's crate: mcu/ctrl202/record_ticks.py copies the controller
//! workspace to a scratch directory, adds this module and three call sites to the COPY, and runs the standard scorers
//! there (cargo test, no wheel). Rows are fixed-width little-endian f64 (every f32 is exact in f64).
//!
//! Row = COLS f64. col 0 = kind: 0 a WNN episode begins, 1 a WNN tick, 2 a rival episode begins, 3 a rival tick.
//!   0: ep, q0 x4, yaw0, collective anchor
//!   1: gyro3 accel3 target3 | coll alt_raw vz alt_shaped | horiz4 | ref4 | decision | cells (8 x 32 fired bits) | sp4 | pwm4 | nf, feats
//!   2: ep, q0 x4
//!   3: gyro3 accel3 q4 applied_prev4 | alt_raw vz | x y vx vy | tracking e2 ev2 ff2 | target3 as planned | coll p q r | pwm4 | alt_shaped
//! A fair rival (start_flights.rs fair_tick) writes kind 3 with applied_prev = its rate setpoint and collective, coll p = the feed-forward one decision ago.
//! Only episodes below $C202_EPS are written, to $C202_FILE (append); one rayon thread, so the order is the scorer's.

use std::cell::RefCell;
use std::io::Write;

pub(crate) const COLS: usize = 96;

thread_local! {
	static ON: RefCell<(bool, u64)> = const { RefCell::new((false, 0)) };
	static ROW: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn var(k: &str) -> String
{
	std::env::var(k).unwrap_or_default()
}

fn flush()
{
	ROW.with(|r| {
		let mut r = r.borrow_mut();
		if !r.is_empty()
		{
			let mut f = std::fs::OpenOptions::new().create(true).append(true).open(var("C202_FILE")).expect("C202_FILE");
			f.write_all(&r).unwrap();
			r.clear();
		}
	});
}

fn push(v: &[f64])
{
	assert!(v.len() <= COLS, "tick_rec: {} columns", v.len());
	ROW.with(|r| {
		let mut r = r.borrow_mut();
		for i in 0..COLS
		{
			r.extend_from_slice(&v.get(i).copied().unwrap_or(0.0).to_le_bytes());
		}
	});
	if ROW.with(|r| r.borrow().len()) > (1 << 24)
	{
		flush();
	}
}

fn on() -> bool
{
	ON.with(|o| o.borrow().0)
}

fn wide(v: &[f32]) -> impl Iterator<Item = f64> + '_
{
	v.iter().map(|&x| x as f64)
}

pub(crate) fn wnn_begin(ep: usize, q: [f32; 4], yaw: f32, anchor: f32)
{
	flush();
	let take = !var("C202_FILE").is_empty() && ep < var("C202_EPS").parse::<usize>().unwrap_or(0);
	ON.with(|o| o.borrow_mut().0 = take);
	if take
	{
		push(&[0.0, ep as f64, q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64, yaw as f64, anchor as f64]);
	}
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn wnn_tick(gyro: [f32; 3], accel: [f32; 3], target: [f32; 3], vert: [f32; 4], c: &crate::controller::WnnController, horiz: [f32; 4], pwm: &[f32])
{
	if !on()
	{
		return;
	}
	let mut v = vec![1.0];
	v.extend(wide(&gyro).chain(wide(&accel)).chain(wide(&target)).chain(wide(&vert)).chain(wide(&horiz)).chain(wide(&c.ref_obs())));
	v.push(c.diag_last_step_was_decision() as u8 as f64);
	let mut bits = [0u32; 8];
	for (n, &cell) in c.get_last_output_cells().iter().enumerate()
	{
		bits[n / 32] |= ((cell == 1) as u32) << (n % 32);
	}
	v.extend(bits.iter().map(|&b| b as f64));
	v.extend(c.ctbr_held_setpoint().expect("CTBR controller"));
	v.extend(wide(pwm));
	let f = c.get_last_feature_vector();
	v.push(f.len() as f64);
	v.extend(wide(&f));
	push(&v);
}

/// A rival pilot does not know its episode index: count the begins since $C202_FILE last changed.
pub(crate) fn rival_begin(q: [f32; 4])
{
	flush();
	let file = var("C202_FILE");
	let fresh = !std::path::Path::new(&file).exists();
	let take = ON.with(|o| {
		let mut o = o.borrow_mut();
		o.1 = if fresh { 0 } else { o.1 + 1 };
		o.0 = !file.is_empty() && o.1 < var("C202_EPS").parse::<u64>().unwrap_or(0);
		*o
	});
	if take.0
	{
		push(&[2.0, take.1 as f64, q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64]);
		flush();
	}
}

pub(crate) struct RivalTick
{
	pub(crate) f32s: Vec<f32>, // gyro3 accel3 q4 applied4 alt_raw vz x y vx vy
	pub(crate) track: Option<[f64; 6]>,
	pub(crate) target: [f32; 3],
	pub(crate) label: [f64; 4],
	pub(crate) pwm: [f32; 4],
	pub(crate) alt_shaped: f32,
}

pub(crate) fn rival_tick(r: RivalTick)
{
	if !on()
	{
		return;
	}
	assert_eq!(r.f32s.len(), 20);
	let mut v = vec![3.0];
	v.extend(wide(&r.f32s));
	v.push(r.track.is_some() as u8 as f64);
	v.extend(r.track.unwrap_or([0.0; 6]));
	v.extend(wide(&r.target));
	v.extend(r.label);
	v.extend(wide(&r.pwm));
	v.push(r.alt_shaped as f64);
	push(&v);
}

/// The rest of this episode is not recorded.
pub(crate) fn stop()
{
	ON.with(|o| o.borrow_mut().0 = false);
}

/// End of a scorer call: the last episode's rows.
#[pyo3::pyfunction]
pub fn c202_flush()
{
	flush();
}

/// Runs $C202_SCRIPT in an embedded interpreter whose `ram_controller` is THIS build.
#[test]
fn c202_run_script()
{
	use crate::ram_controller;
	pyo3::append_to_inittab!(ram_controller);
	pyo3::prepare_freethreaded_python();
	let script = var("C202_SCRIPT");
	pyo3::Python::with_gil(|py| {
		use pyo3::prelude::*;
		let run = py.import("runpy").and_then(|m| m.call_method1("run_path", (script, py.None(), "__main__")));
		if let Err(e) = run
		{
			e.print(py);
			panic!("the driver script failed");
		}
	});
}
