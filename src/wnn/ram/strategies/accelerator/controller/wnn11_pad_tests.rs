//! WNN-11 pad hazards (design section 2): a `-1` connection pad is the ram_core convention for a
//! narrower neuron right-aligned in a wider stride (`neuron_memory::address_over`: up to 64 bits a
//! pad reads as a 0 bit, i.e. a leading zero, so the address is the narrow neuron's own name).
//!
//! Today's controller never emits a pad (every genome sampler draws indices in [0, space) and
//! `to_connections` concatenates non-negative prefixes), so these fixes are flag-off bit-identical.
//! P2 (variable width) will emit them; these tests pin the two sites that mishandled them:
//!   (a) controller_rollout.metal `forward_state` / `out_neuron_addr`: `(uint)-1` fails the sensor
//!       range test and fell into the recurrent/fire-bit branch, reading `prev_state` / `new_state`
//!       out of bounds;
//!   (b) controller_training `projected_address`: `input_bits[-1 as usize]`.
//! Measured before the fix (09/12/2026, M4 Max): (b) panicked; (a) passed parity anyway, because
//! the out-of-bounds thread-memory read returned 0 there (= the pad convention by luck). The fix
//! removes the undefined behaviour; the parity + pad-invariance tests pin the defined result.

use crate::abi32_tests::{assert_parity_steps, cfg, cpu, gpu, DT};
use crate::att_err_ref::AttErrRef;
use crate::controller::WnnController;
use crate::plant_opts::PlantOpts;
use rand::{rngs::SmallRng, Rng, SeedableRng};

const NUM_FEATURES: usize = 18;
const BPF: usize = 3;
const WINDOW: usize = 2;
const MOTORS: usize = 4;
const LEVELS: usize = 4;
const SN: usize = 2;
const STEPS: usize = 300;

/// The abi32 stage-2 fixture with SN state neurons, every neuron `pad` leading `-1`s before its
/// own `width` connections (`pad = 0` = today's layout). Pads draw nothing, so for one `seed` a
/// padded and an unpadded twin hold the SAME connections and the SAME cells at the SAME addresses.
fn controller(seed: u64, width: usize, pad: usize) -> WnnController
{
	let frame_bits = NUM_FEATURES * BPF;
	let mut rng = SmallRng::seed_from_u64(seed);
	let thresholds = thresholds(&mut rng, frame_bits);
	let state = padded_rows(&mut rng, SN, width, pad, WINDOW * frame_bits + SN);
	let output = padded_rows(&mut rng, MOTORS * LEVELS, width, pad, frame_bits + SN);
	let c = WnnController::new_core(
		MOTORS, LEVELS, BPF, WINDOW, SN, width + pad, width + pad, thresholds, state, output,
		true, 0.05, 0.98, 1.0,
		false, false, true, false, false, false, false, false,
		0.99, 1.0, DT, false, 1, ram_core::neuron_memory::BINARY, None, None, 0.05, false, 0.30,
		true, true, true,
		true, true,
		false, 1,
	)
	.expect("padded fixture must construct");
	write_cells(&c, &mut rng, width);
	c
}

fn thresholds(rng: &mut SmallRng, frame_bits: usize) -> Vec<f32>
{
	(0..frame_bits)
		.map(|i| match i / BPF
		{
			9 | 10 => rng.gen_range(-0.3f32..0.3),
			f if f >= 11 => rng.gen_range(-0.6f32..0.6),
			_ => rng.gen_range(-5.0f32..5.0),
		})
		.collect()
}

fn padded_rows(rng: &mut SmallRng, neurons: usize, width: usize, pad: usize, space: usize) -> Vec<i64>
{
	let mut out = Vec::with_capacity(neurons * (width + pad));
	for _ in 0..neurons
	{
		out.extend(std::iter::repeat(-1i64).take(pad));
		out.extend((0..width).map(|_| rng.gen_range(0..space) as i64));
	}
	out
}

/// Every narrow address of every neuron written (so the policy reacts to every connected bit,
/// pads included if they were misread), state and output alike.
fn write_cells(c: &WnnController, rng: &mut SmallRng, width: usize)
{
	for n in 0..SN
	{
		(0..1u64 << width).for_each(|a| _ = c.write_state_cell_internal(n, a, rng.gen_bool(0.5) as u8));
	}
	for n in 0..MOTORS * LEVELS
	{
		(0..1u64 << width).for_each(|a| _ = c.write_output_cell_internal(n, a, rng.gen_bool(0.5) as u8));
	}
}

/// The padded rows are a leading-zero version of the narrow rows: same rng stream, so the narrow
/// twin draws the identical connections and cells.
fn twins(seed: u64) -> (WnnController, WnnController)
{
	(controller(seed, 6, 0), controller(seed, 6, 3))
}

#[test]
fn padded_rows_match_cpu_and_gpu()
{
	let (_, padded) = twins(41);
	let s1 = cfg(PlantOpts::OFF, AttErrRef::LEVEL);
	if cfg!(target_os = "macos")
	{
		assert!(gpu(&padded, &s1, 1).is_some(), "Metal must run here, or this parity test is CPU-only and proves nothing");
	}
	assert_parity_steps(&padded, &s1, STEPS, "wnn11 padded rows");
}

#[test]
fn pads_are_leading_zeros_on_cpu_and_gpu()
{
	let (narrow, padded) = twins(43);
	let s1 = cfg(PlantOpts::OFF, AttErrRef::LEVEL);
	assert_eq!(bits(&cpu(&narrow, &s1, STEPS)), bits(&cpu(&padded, &s1, STEPS)), "CPU: a padded neuron must score as its narrow self");
	if let (Some(gn), Some(gp)) = (gpu(&narrow, &s1, STEPS), gpu(&padded, &s1, STEPS))
	{
		assert_eq!(bits(&gn), bits(&gp), "GPU: a padded neuron must score as its narrow self");
	}
}

/// Bit patterns, so a NaN hold row (no episode reached the window) compares equal to itself.
fn bits(row: &[f64]) -> Vec<u64>
{
	row.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn projected_address_reads_a_pad_as_a_leading_zero()
{
	let input = [true, false, true, true];
	let narrow = [0i64, 2, 3];
	let padded = [-1i64, -1, 0, 2, 3];
	let want = crate::controller_training::projected_address(&narrow, &input, 3);
	assert_eq!(want, 0b111);
	assert_eq!(crate::controller_training::projected_address(&padded, &input, 5), want, "pads are leading zeros");
	assert_eq!(crate::controller_training::projected_address(&[0, -1, 2], &input, 3), 0b101, "an interior pad is a 0 bit");
}
