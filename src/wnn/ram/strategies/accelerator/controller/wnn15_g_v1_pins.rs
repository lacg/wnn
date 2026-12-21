//! WNN-15 slice a2: the BIT-IDENTITY pins of the GA-Memory v1 cell-value operators across their
//! move into ram_core::learn (docs/wnn15_learning_rule_plugs_design.md §6.3(ii)).
//!
//! memory_ops::{mutate_values (QUAD and 2-state), crossover_values_keyed} at fixed
//! coordinates; the digest covers every output byte. The expected value was taken on the pre-move tree
//! (wnn15-learn-plugs-a1 @ 5ba4afbd1, controller ABI 91) and must never be re-pinned to make a refactor pass.
//!
//! CTRL-171 (ABI 107) deleted random_values (no caller left once memory_random_values lost its last Python
//! user), so its bytes left the digest. The new value was taken in ONE tree together with the old one
//! (ctrl171-dedupe @ 546003189: digest with random_values = 0x44a9_794a_d891_8ddf, the ABI 91 pin, and
//! without = 0xe758_2a7f_30d0_7d35), so it is anchored to the same pre-move operators. Then crossover_values
//! went the same way (its only caller was memory_crossover_values, removed in ABI 107 too): taken in one tree
//! (ctrl171-dedupe @ 8997bdc7a: with = 0xe758_2a7f_30d0_7d35 passing, without = 0xe0a9_d1ae_dd2f_186c).

use crate::memory_ops::{crossover_values_keyed, mutate_values, LAYER_OUTPUT, LAYER_STATE};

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

const PIN_V1_OPERATORS: u64 = 0xe0a9_d1ae_dd2f_186c;
