//! WNN-15 slice a2: the BIT-IDENTITY pins of the GA-Memory v1 cell-value operators across their
//! move into ram_core::learn (docs/wnn15_learning_rule_plugs_design.md §6.3(ii)).
//!
//! memory_ops::{mutate_values (QUAD and 2-state), crossover_values, random_values (hi 2 and 4),
//! crossover_values_keyed} at fixed coordinates; the digest covers every output byte. The expected
//! value was taken on the pre-move tree (wnn15-learn-plugs-a1 @ 5ba4afbd1, controller ABI 91) and
//! must never be re-pinned to make a refactor pass.

use crate::memory_ops::{crossover_values, crossover_values_keyed, mutate_values, random_values, LAYER_OUTPUT, LAYER_STATE};

/// FNV-1a over a byte stream.
fn fnv(h: &mut u64, bytes: &[u8])
{
	for &b in bytes
	{
		*h ^= b as u64;
		*h = h.wrapping_mul(0x0000_0100_0000_01b3);
	}
}

fn digest() -> u64
{
	let mut h = 0xcbf2_9ce4_8422_2325u64;
	let base: Vec<u8> = (0..4096u32).map(|i| ((i * 7 + 3) % 4) as u8).collect();
	for (quad, rate, layer) in [(true, 0.3, LAYER_STATE), (false, 0.3, LAYER_OUTPUT), (true, 1.0, LAYER_OUTPUT)]
	{
		let mut v = base.clone();
		mutate_values(&mut v, quad, rate, 0x15a2, 3, 7, layer);
		fnv(&mut h, &v);
	}
	let other: Vec<u8> = base.iter().map(|&x| 3 - x).collect();
	fnv(&mut h, &crossover_values(&base, &other, 0x15a2, 4, 9, LAYER_OUTPUT));
	for hi in [2u8, 4u8]
	{
		fnv(&mut h, &random_values(3000, hi, 0x15a2, 5, 11, LAYER_STATE));
	}
	let an: Vec<u32> = (0..2000u32).map(|i| i % 17).collect();
	let aa: Vec<u64> = (0..2000u64).map(|i| i * 3).collect();
	let bn: Vec<u32> = (0..1500u32).map(|i| i % 17).collect();
	let ba: Vec<u64> = (0..1500u64).map(|i| i * 4).collect();
	let bv: Vec<u8> = (0..1500u32).map(|i| (i % 4) as u8).collect();
	fnv(&mut h, &crossover_values_keyed(&an, &aa, &base[..2000], &bn, &ba, &bv, 0x15a2, 6, 13, LAYER_OUTPUT));
	h
}

#[test]
fn wnn15_pin_ga_memory_v1_operators_bit_identical()
{
	let d = digest();
	eprintln!("WNN15_G_V1_PIN digest={d:#018x}");
	assert_eq!(d, PIN_V1_OPERATORS, "the GA-Memory v1 operators moved ({d:#018x} vs pinned {PIN_V1_OPERATORS:#018x})");
}

const PIN_V1_OPERATORS: u64 = 0x44a9_794a_d891_8ddf;
