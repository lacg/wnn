//! WNN-11 variable per-neuron width of the controller OUTPUT layer
//! (docs/wnn11_feature_specialised_neurons_design.md section 4, option A).
//!
//! The layer keeps ONE stride (`output_bits_per_neuron`, population-uniform, so `gpu_dims()` and
//! every `n * obpn` index stay valid). A narrower neuron is RIGHT-ALIGNED in its row behind
//! `stride - width` leading `-1` pads, the ram_core convention (`neuron_memory::address_over`: up
//! to 64 bits a pad is a leading zero, so the address IS the narrow neuron's own name; every CPU
//! reader, the rollout shader and the EDRA solvers treat a pad as a forced 0).
//!
//! The widths are DERIVED from the rows, never stored twice: a row is `[-1; stride - w] ++ own`
//! with every `own` connection >= 0. An interior or trailing pad, an all-pad row and a padded row
//! above the raw-address regime (where names are hashes and the GPU twin is not pad-stripping)
//! are refused. Rows without pads (every genome before WNN-11, wide ones included) give
//! `width == stride` for every neuron, and nothing downstream changes.

use ram_core::neuron_memory::WIDE_ADDRESS_THRESHOLD;

/// Per output neuron, the number of real (non-pad) connections of its stride-wide row.
pub(crate) fn output_widths_of(connections: &[i64], stride: usize) -> Result<Vec<u16>, String>
{
	if stride == 0
	{
		return Ok(Vec::new());
	}
	let widths = connections.chunks(stride).enumerate().map(|(n, row)| row_width(n, row)).collect::<Result<Vec<u16>, String>>()?;
	if stride > WIDE_ADDRESS_THRESHOLD && widths.iter().any(|&w| w as usize != stride)
	{
		return Err(format!("output stride {stride} > {WIDE_ADDRESS_THRESHOLD} bits cannot carry pads (variable width caps at the raw-address regime)"));
	}
	Ok(widths)
}

/// One row: leading pads, then only real connections.
fn row_width(neuron: usize, row: &[i64]) -> Result<u16, String>
{
	let pads = row.iter().take_while(|&&c| c < 0).count();
	if pads == row.len()
	{
		return Err(format!("output neuron {neuron}: every connection is a pad (width 0)"));
	}
	if row[pads..].iter().any(|&c| c < 0)
	{
		return Err(format!("output neuron {neuron}: a pad after a real connection (pads must be leading: {row:?})"));
	}
	Ok((row.len() - pads) as u16)
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn unpadded_rows_are_full_width()
	{
		assert_eq!(output_widths_of(&[3, 1, 4, 1, 5, 9], 3), Ok(vec![3, 3]));
		assert_eq!(output_widths_of(&vec![0; 130], 65), Ok(vec![65, 65]), "wide unpadded rows stay legal");
	}

	#[test]
	fn leading_pads_set_the_width()
	{
		assert_eq!(output_widths_of(&[-1, -1, 7, -1, 2, 8, 0, 1, 2], 3), Ok(vec![1, 2, 3]));
	}

	#[test]
	fn interior_trailing_and_all_pad_rows_are_refused()
	{
		assert!(output_widths_of(&[1, -1, 2], 3).is_err());
		assert!(output_widths_of(&[1, 2, -1], 3).is_err());
		assert!(output_widths_of(&[-1, -1, -1], 3).is_err());
	}

	#[test]
	fn a_padded_row_above_the_raw_regime_is_refused()
	{
		let mut row = vec![0i64; 65];
		row[0] = -1;
		assert!(output_widths_of(&row, 65).is_err());
	}
}
