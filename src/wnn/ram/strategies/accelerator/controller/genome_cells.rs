// ============================================================================
// GenomeCells — the opaque Rust-side cell store for controller genomes.
//
// Stage B of the Rust-first cell migration: Python's MemoryPayload becomes a
// thin wrapper around THIS handle, so genome cells live in six flat Rust
// vectors and never cross the FFI boundary as per-cell Python tuples on any
// hot path:
//
//   * clone       -> memcpy of six Vecs (was: four numpy array copies through
//                    Python, ~60-120 of them per GA generation);
//   * remaps      -> cell_remap::* in place (was: per-cell Python loops);
//   * mutation /  -> memory_ops::* in place (was: whole-layer Vec<u8> round-
//     crossover      trips plus list() re-boxing per offspring);
//   * fingerprint -> a 128-bit digest (was: tobytes() copies of every buffer,
//                    tens of MB per elite per generation);
//   * train init  -> dagger_train reads the columns directly (was: one 3-int
//                    tuple per cell per genome per generation).
//
// NARROW STORAGE (11/08/2026). The columns are width-adaptive: neuron ids
// store as u16 and addresses as u32 whenever every element fits (b<=32 —
// every recipe flown to date), promoting to u32/u64 automatically on the
// first wider element. 13 B/cell -> 7 B/cell, ~2.2 GB across an sn=8
// population whose cells the measurement showed are mostly COLD resident
// data. The WIRE AND IDENTITY FORMATS DO NOT CHANGE: `pack_layer` widens to
// the same i64/i128 row stream (disk yaml.gz byte-identical), `digest` feeds
// the same u32/u64 LE byte stream (fingerprints identical), and the numpy /
// triple materialisations present u32/u64 exactly as before. Mutation-time
// consumers (cell_remap / memory_ops) take wide slices, so ops widen ONE
// genome transiently and re-narrow on store — the same peak-one-genome shape
// as the streamed checkpoint encode.
//
// Python materialisation (numpy views / triples) still exists for YAML
// serialisation, tests, and diagnostics — but only on demand, never as the
// storage format.
//
// ORDER IS IDENTITY. The buffers are ordered; every remap preserves the
// first-encounter order contract of cell_remap.rs, and the digest hashes the
// buffers in order. Two payloads with the same cells in a different order are
// different genomes — exactly as with MemoryPayload's tobytes() fingerprint.
// ============================================================================

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;

use crate::cell_remap;
use crate::memory_ops;

// ---- width-adaptive columns ------------------------------------------------

/// Neuron-id column: u16 storage until an id needs u32.
#[derive(Clone)]
pub enum NeurCol
{
	W16(Vec<u16>),
	W32(Vec<u32>),
}

impl Default for NeurCol
{
	fn default() -> Self
	{
		NeurCol::W16(Vec::new())
	}
}

impl NeurCol
{
	pub fn len(&self) -> usize
	{
		match self
		{
			NeurCol::W16(v) => v.len(),
			NeurCol::W32(v) => v.len(),
		}
	}
	pub fn is_empty(&self) -> bool
	{
		self.len() == 0
	}
	#[inline]
	pub fn get(&self, i: usize) -> u32
	{
		match self
		{
			NeurCol::W16(v) => v[i] as u32,
			NeurCol::W32(v) => v[i],
		}
	}
	pub fn reserve(&mut self, n: usize)
	{
		match self
		{
			NeurCol::W16(v) => v.reserve(n),
			NeurCol::W32(v) => v.reserve(n),
		}
	}
	/// Push with automatic one-way promotion (u16 -> u32) on the first wide id.
	pub fn push(&mut self, x: u32)
	{
		if let NeurCol::W16(v) = self
		{
			if x <= u16::MAX as u32
			{
				v.push(x as u16);
				return;
			}
			let mut wide: Vec<u32> = v.iter().map(|&e| e as u32).collect();
			wide.push(x);
			*self = NeurCol::W32(wide);
			return;
		}
		if let NeurCol::W32(v) = self
		{
			v.push(x)
		}
	}
	pub fn iter(&self) -> Box<dyn Iterator<Item = u32> + '_>
	{
		match self
		{
			NeurCol::W16(v) => Box::new(v.iter().map(|&e| e as u32)),
			NeurCol::W32(v) => Box::new(v.iter().copied()),
		}
	}
	/// Wide copy for cell_remap / memory_ops call sites (transient, one genome).
	pub fn to_wide(&self) -> Vec<u32>
	{
		self.iter().collect()
	}
	/// Narrowing ingress: stores u16 iff every element fits.
	pub fn from_wide(v: Vec<u32>) -> Self
	{
		if v.iter().all(|&e| e <= u16::MAX as u32)
		{
			NeurCol::W16(v.into_iter().map(|e| e as u16).collect())
		}
		else
		{
			NeurCol::W32(v)
		}
	}
}

/// Address column: u32 storage until an address needs u64 (b > 32).
#[derive(Clone)]
pub enum AddrCol
{
	W32(Vec<u32>),
	W64(Vec<u64>),
}

impl Default for AddrCol
{
	fn default() -> Self
	{
		AddrCol::W32(Vec::new())
	}
}

impl AddrCol
{
	pub fn len(&self) -> usize
	{
		match self
		{
			AddrCol::W32(v) => v.len(),
			AddrCol::W64(v) => v.len(),
		}
	}
	pub fn is_empty(&self) -> bool
	{
		self.len() == 0
	}
	#[inline]
	pub fn get(&self, i: usize) -> u64
	{
		match self
		{
			AddrCol::W32(v) => v[i] as u64,
			AddrCol::W64(v) => v[i],
		}
	}
	pub fn reserve(&mut self, n: usize)
	{
		match self
		{
			AddrCol::W32(v) => v.reserve(n),
			AddrCol::W64(v) => v.reserve(n),
		}
	}
	/// Push with automatic one-way promotion (u32 -> u64) on the first wide address.
	pub fn push(&mut self, x: u64)
	{
		if let AddrCol::W32(v) = self
		{
			if x <= u32::MAX as u64
			{
				v.push(x as u32);
				return;
			}
			let mut wide: Vec<u64> = v.iter().map(|&e| e as u64).collect();
			wide.push(x);
			*self = AddrCol::W64(wide);
			return;
		}
		if let AddrCol::W64(v) = self
		{
			v.push(x)
		}
	}
	pub fn iter(&self) -> Box<dyn Iterator<Item = u64> + '_>
	{
		match self
		{
			AddrCol::W32(v) => Box::new(v.iter().map(|&e| e as u64)),
			AddrCol::W64(v) => Box::new(v.iter().copied()),
		}
	}
	/// Wide copy for cell_remap / memory_ops call sites (transient, one genome).
	pub fn to_wide(&self) -> Vec<u64>
	{
		self.iter().collect()
	}
	/// Narrowing ingress: stores u32 iff every element fits.
	pub fn from_wide(v: Vec<u64>) -> Self
	{
		if v.iter().all(|&e| e <= u32::MAX as u64)
		{
			AddrCol::W32(v.into_iter().map(|e| e as u32).collect())
		}
		else
		{
			AddrCol::W64(v)
		}
	}
}

#[pyclass]
#[derive(Clone, Default)]
pub struct GenomeCells
{
	// state layer: parallel columns, one row per cell
	pub sn: NeurCol,
	pub sa: AddrCol,
	pub sv: Vec<u8>,
	// output layer
	pub on_: NeurCol,
	pub oa: AddrCol,
	pub ov: Vec<u8>,
}

fn overflow_err(e: cell_remap::AddrOverflow) -> PyErr
{
	PyOverflowError::new_err(format!("cell address {} exceeds u64 after remap", e.0))
}

/// FNV-1a over one buffer into two independent u64 lanes; a length separator
/// between buffers prevents concatenation ambiguity.
fn fnv_feed(lanes: &mut [u64; 2], bytes: &[u8])
{
	const P1: u64 = 0x0000_0100_0000_01B3;
	const P2: u64 = 0x9E37_79B9_7F4A_7C15;
	for &b in bytes
	{
		lanes[0] = (lanes[0] ^ b as u64).wrapping_mul(P1);
		lanes[1] = (lanes[1] ^ b as u64).wrapping_mul(P2);
	}
	for &b in (bytes.len() as u64).to_le_bytes().iter()
	{
		lanes[0] = (lanes[0] ^ b as u64).wrapping_mul(P1);
		lanes[1] = (lanes[1] ^ b as u64).wrapping_mul(P2);
	}
}

/// Digest identity: the byte streams MUST stay what the u32/u64 storage
/// produced (LE element bytes, length separator = WIDE byte count), whatever
/// width the column stores at — else the same cells would fingerprint
/// differently across storage widths.
fn fnv_feed_neur(lanes: &mut [u64; 2], col: &NeurCol)
{
	const P1: u64 = 0x0000_0100_0000_01B3;
	const P2: u64 = 0x9E37_79B9_7F4A_7C15;
	for e in col.iter()
	{
		for b in e.to_le_bytes()
		{
			lanes[0] = (lanes[0] ^ b as u64).wrapping_mul(P1);
			lanes[1] = (lanes[1] ^ b as u64).wrapping_mul(P2);
		}
	}
	for b in ((col.len() * 4) as u64).to_le_bytes()
	{
		lanes[0] = (lanes[0] ^ b as u64).wrapping_mul(P1);
		lanes[1] = (lanes[1] ^ b as u64).wrapping_mul(P2);
	}
}

fn fnv_feed_addr(lanes: &mut [u64; 2], col: &AddrCol)
{
	const P1: u64 = 0x0000_0100_0000_01B3;
	const P2: u64 = 0x9E37_79B9_7F4A_7C15;
	for e in col.iter()
	{
		for b in e.to_le_bytes()
		{
			lanes[0] = (lanes[0] ^ b as u64).wrapping_mul(P1);
			lanes[1] = (lanes[1] ^ b as u64).wrapping_mul(P2);
		}
	}
	for b in ((col.len() * 8) as u64).to_le_bytes()
	{
		lanes[0] = (lanes[0] ^ b as u64).wrapping_mul(P1);
		lanes[1] = (lanes[1] ^ b as u64).wrapping_mul(P2);
	}
}

// ---- base64 (standard alphabet, padded) — byte-compatible with Python's
// base64.b64encode/b64decode; hand-rolled to avoid a dependency for ~40 lines.

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_encode(data: &[u8]) -> String
{
	let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
	for chunk in data.chunks(3)
	{
		let b = [
			chunk[0],
			*chunk.get(1).unwrap_or(&0),
			*chunk.get(2).unwrap_or(&0),
		];
		let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
		out.push(B64_ALPHABET[(n >> 18) as usize & 63] as char);
		out.push(B64_ALPHABET[(n >> 12) as usize & 63] as char);
		out.push(
			if chunk.len() > 1
			{
				B64_ALPHABET[(n >> 6) as usize & 63] as char
			}
			else
			{
				'='
			},
		);
		out.push(
			if chunk.len() > 2
			{
				B64_ALPHABET[n as usize & 63] as char
			}
			else
			{
				'='
			},
		);
	}
	out
}

fn b64_decode(s: &str) -> Result<Vec<u8>, String>
{
	let mut rev = [255u8; 256];
	for (i, &c) in B64_ALPHABET.iter().enumerate()
	{
		rev[c as usize] = i as u8;
	}
	let bytes: Vec<u8> = s.bytes().filter(|&c| c != b'\n' && c != b'\r').collect();
	if bytes.len() % 4 != 0
	{
		return Err(format!("base64 length {} not a multiple of 4", bytes.len()));
	}
	let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
	for chunk in bytes.chunks(4)
	{
		let pad = chunk.iter().rev().take_while(|&&c| c == b'=').count();
		let mut n: u32 = 0;
		for (i, &c) in chunk.iter().enumerate()
		{
			let v = if c == b'=' { 0 } else { rev[c as usize] };
			if v == 255
			{
				return Err(format!("invalid base64 byte {c}"));
			}
			n |= (v as u32) << (18 - 6 * i);
		}
		out.push((n >> 16) as u8);
		if pad < 2
		{
			out.push((n >> 8) as u8);
		}
		if pad < 1
		{
			out.push(n as u8);
		}
	}
	Ok(out)
}

/// One layer's triples → the pack_int_columns byte stream: row-major
/// (neuron, addr, value) as i64 LE, or 16-byte i128 LE when any address
/// exceeds i64::MAX (the >63-bit-genome case). Returns (b64, n_rows, is_i128).
/// Iterates the narrow columns directly — the byte stream is identical to the
/// old u32/u64-storage encoding because both widen per row here.
fn pack_layer(n: &NeurCol, a: &AddrCol, v: &[u8]) -> (String, usize, bool)
{
	let wide = a.iter().any(|x| x > i64::MAX as u64);
	let mut bytes = Vec::with_capacity(n.len() * 3 * if wide { 16 } else { 8 });
	for i in 0..n.len()
	{
		if wide
		{
			bytes.extend((n.get(i) as i128).to_le_bytes());
			bytes.extend((a.get(i) as i128).to_le_bytes());
			bytes.extend((v[i] as i128).to_le_bytes());
		}
		else
		{
			bytes.extend((n.get(i) as i64).to_le_bytes());
			bytes.extend((a.get(i) as i64).to_le_bytes());
			bytes.extend((v[i] as i64).to_le_bytes());
		}
	}
	(b64_encode(&bytes), n.len(), wide)
}

/// Inverse of pack_layer; validates the row count and the u64/u32/QSR ranges.
fn unpack_layer(
	b64: &str,
	n_rows: usize,
	i128fmt: bool,
	what: &str,
) -> Result<(NeurCol, AddrCol, Vec<u8>), String>
{
	let raw = b64_decode(b64)?;
	let w = if i128fmt { 16 } else { 8 };
	if raw.len() != n_rows * 3 * w
	{
		return Err(format!(
			"{what}: packed length {} != n*3*{w} = {}",
			raw.len(),
			n_rows * 3 * w
		));
	}
	let read = |i: usize| -> i128 {
		let off = i * w;
		if i128fmt
		{
			i128::from_le_bytes(raw[off..off + 16].try_into().unwrap())
		}
		else
		{
			i64::from_le_bytes(raw[off..off + 8].try_into().unwrap()) as i128
		}
	};
	let mut on = NeurCol::default();
	let mut oa = AddrCol::default();
	let mut ov = Vec::with_capacity(n_rows);
	on.reserve(n_rows);
	oa.reserve(n_rows);
	for r in 0..n_rows
	{
		let (n_, a_, v_) = (read(r * 3), read(r * 3 + 1), read(r * 3 + 2));
		if !(0..=u32::MAX as i128).contains(&n_)
		{
			return Err(format!("{what}: neuron {n_} out of u32 range"));
		}
		if !(0..=u64::MAX as i128).contains(&a_)
		{
			// Cells are u64-keyed end-to-end; a legacy >2^64 relic must fail
			// loudly, exactly as from_triples does.
			return Err(format!("{what}: address {a_} out of u64 range"));
		}
		if !(0..=255).contains(&v_)
		{
			return Err(format!("{what}: value {v_} out of u8 range"));
		}
		on.push(n_ as u32);
		oa.push(a_ as u64);
		ov.push(v_ as u8);
	}
	Ok((on, oa, ov))
}

/// WNN-11: a neuron's own address width — its entry of `widths` (a variable-width output layer,
/// stride-padded), else the layer's uniform `bits` (every pre-WNN-11 genome).
fn neuron_bits(widths: Option<&[u32]>, n: u32, bits: u32) -> u32
{
	widths.and_then(|w| w.get(n as usize).copied()).unwrap_or(bits)
}

/// The address fits the neuron's own 2^bits space (bits >= 64: no address check).
fn fits(a: u64, bits: u32) -> bool
{
	bits >= 64 || (a as u128) < (1u128 << bits)
}

fn validate_layer(
	n: &NeurCol,
	a: &AddrCol,
	v: &[u8],
	n_neurons: u32,
	bits: u32,
	widths: Option<&[u32]>,
	what: &str,
) -> PyResult<()>
{
	use std::collections::HashSet;
	let mut seen: HashSet<(u32, u64)> = HashSet::with_capacity(n.len());
	for i in 0..n.len()
	{
		if !seen.insert((n.get(i), a.get(i)))
		{
			return Err(PyValueError::new_err(format!("duplicate {what} cell key")));
		}
		if n.get(i) >= n_neurons
		{
			return Err(PyValueError::new_err(format!(
				"{what} cell neuron out of range"
			)));
		}
		if !fits(a.get(i), neuron_bits(widths, n.get(i), bits))
		{
			return Err(PyValueError::new_err(format!(
				"{what} cell address exceeds 2^bits (of its neuron)"
			)));
		}
		if v[i] > 3
		{
			return Err(PyValueError::new_err(format!(
				"{what} cell value not QSR 0..3"
			)));
		}
	}
	Ok(())
}


/// A layer is WIDE when its address width exceeds ram_core's
/// WIDE_ADDRESS_THRESHOLD before or after a mutation: its addresses are hashes,
/// so cells cannot be remapped — only dropped and relearned. `None` = unknown
/// (legacy caller), treated as narrow so historical behaviour is unchanged.
fn wide_layer(old_bits: Option<u32>, new_bits: Option<u32>) -> bool
{
	let t = ram_core::neuron_memory::WIDE_ADDRESS_THRESHOLD as u32;
	old_bits.map_or(false, |b| b > t) || new_bits.map_or(false, |b| b > t)
}

impl GenomeCells
{
	fn clear_state(&mut self)
	{
		(self.sn, self.sa, self.sv) = (NeurCol::default(), AddrCol::default(), Vec::new());
	}

	fn clear_output(&mut self)
	{
		(self.on_, self.oa, self.ov) = (NeurCol::default(), AddrCol::default(), Vec::new());
	}

	/// The narrow (<= 64-bit) state-layer half of remove_state_neuron: drop
	/// neuron k's cells, reindex above it, excise its pf-bit prefix window.
	fn remove_state_neuron_narrow(&mut self, k: u32, p_lsb_s: u32, pf: u32)
	{
		let mut n2 = Vec::with_capacity(self.sn.len());
		let mut a2 = Vec::with_capacity(self.sa.len());
		let mut v2 = Vec::with_capacity(self.sv.len());
		for i in 0..self.sn.len()
		{
			if self.sn.get(i) == k
			{
				continue;
			}
			n2.push(
				if self.sn.get(i) > k
				{
					self.sn.get(i) - 1
				}
				else
				{
					self.sn.get(i)
				},
			);
			a2.push(self.sa.get(i));
			v2.push(self.sv[i]);
		}
		let (n, a, v) = cell_remap::remap_delete_bit_window(&n2, &a2, &v2, p_lsb_s, pf);
		(self.sn, self.sa, self.sv) = (NeurCol::from_wide(n), AddrCol::from_wide(a), v);
	}
}

#[pymethods]
impl GenomeCells
{
	/// Drop-in for the deleted Python MemoryPayload: same 4-arg constructor
	/// (universes as (neuron, address) pair lists, values as int lists), with
	/// all-empty defaults so `GenomeCells()` is the "no cells" placeholder.
	#[new]
	#[pyo3(signature = (state_universe=Vec::new(), output_universe=Vec::new(),
	                    state_values=Vec::new(), output_values=Vec::new()))]
	pub fn py_new(
		state_universe: Vec<(u32, u64)>,
		output_universe: Vec<(u32, u64)>,
		state_values: Vec<u8>,
		output_values: Vec<u8>,
	) -> PyResult<Self>
	{
		let (sn, sa): (Vec<u32>, Vec<u64>) = state_universe.into_iter().unzip();
		let (on_, oa): (Vec<u32>, Vec<u64>) = output_universe.into_iter().unzip();
		Self::from_columns(sn, sa, state_values, on_, oa, output_values)
	}

	/// Inverse of to_triples(). Rows may be tuples OR lists (YAML round-trip).
	/// Addresses are u64-keyed end-to-end; >= 2^64 raises OverflowError, loudly.
	#[staticmethod]
	pub fn from_triples(
		state_triples: Vec<Vec<i128>>,
		output_triples: Vec<Vec<i128>>,
	) -> PyResult<Self>
	{
		fn cols(rows: Vec<Vec<i128>>, what: &str) -> PyResult<(Vec<u32>, Vec<u64>, Vec<u8>)>
		{
			let mut n = Vec::with_capacity(rows.len());
			let mut a = Vec::with_capacity(rows.len());
			let mut v = Vec::with_capacity(rows.len());
			for row in rows
			{
				if row.len() != 3
				{
					return Err(PyValueError::new_err(format!(
						"{what} triple has {} fields, expected 3",
						row.len()
					)));
				}
				if !(0..=u32::MAX as i128).contains(&row[0])
				{
					return Err(PyValueError::new_err(format!(
						"{what} neuron {} out of u32 range",
						row[0]
					)));
				}
				if !(0..=u64::MAX as i128).contains(&row[1])
				{
					return Err(PyOverflowError::new_err(format!(
						"{what} address {} out of u64 range (cells are u64-keyed)",
						row[1]
					)));
				}
				if !(0..=255).contains(&row[2])
				{
					return Err(PyValueError::new_err(format!(
						"{what} value {} out of u8 range",
						row[2]
					)));
				}
				n.push(row[0] as u32);
				a.push(row[1] as u64);
				v.push(row[2] as u8);
			}
			Ok((n, a, v))
		}
		let (sn, sa, sv) = cols(state_triples, "state")?;
		let (on_, oa, ov) = cols(output_triples, "output")?;
		Self::from_columns(sn, sa, sv, on_, oa, ov)
	}

	/// Transition affordance: the payload IS the handle now, so `.handle` is
	/// identity — keeps external diagnostics written against the wrapper alive.
	#[getter]
	pub fn handle(slf: PyRef<'_, Self>) -> Py<Self>
	{
		slf.into()
	}

	/// Python-facing clone (the MemoryPayload method name).
	#[pyo3(name = "clone")]
	pub fn py_clone(&self) -> Self
	{
		Clone::clone(self)
	}

	/// MemoryPayload.fingerprint(): the dedup identity tuple (= digest()).
	pub fn fingerprint(&self) -> (u64, u64)
	{
		self.digest()
	}

	/// Total cells across both layers — O(1).
	pub fn cell_count(&self) -> usize
	{
		self.sn.len() + self.on_.len()
	}

	/// Construct from six columns. The cold ingress (deserialize / tests /
	/// universe genesis); hot paths never build cells from Python data.
	#[staticmethod]
	pub fn from_columns(
		sn: Vec<u32>,
		sa: Vec<u64>,
		sv: Vec<u8>,
		on_: Vec<u32>,
		oa: Vec<u64>,
		ov: Vec<u8>,
	) -> PyResult<Self>
	{
		if sn.len() != sa.len() || sn.len() != sv.len()
		{
			return Err(PyValueError::new_err("state values/universe misaligned"));
		}
		if on_.len() != oa.len() || on_.len() != ov.len()
		{
			return Err(PyValueError::new_err("output values/universe misaligned"));
		}
		Ok(Self {
			sn: NeurCol::from_wide(sn),
			sa: AddrCol::from_wide(sa),
			sv,
			on_: NeurCol::from_wide(on_),
			oa: AddrCol::from_wide(oa),
			ov,
		})
	}

	pub fn clone_cells(&self) -> Self
	{
		self.clone()
	}

	/// (state_cells, output_cells) counts — O(1), no materialisation.
	pub fn counts(&self) -> (usize, usize)
	{
		(self.sn.len(), self.on_.len())
	}

	/// 128-bit content digest of the ordered buffers (dedup identity).
	/// Width-invariant: feeds the wide (u32/u64) LE byte stream whatever the
	/// storage width, so it equals the pre-narrowing digest bit-for-bit.
	pub fn digest(&self) -> (u64, u64)
	{
		let mut lanes = [0xcbf2_9ce4_8422_2325u64, 0x51_7cc1_b727_220a_95u64];
		fnv_feed_neur(&mut lanes, &self.sn);
		fnv_feed_addr(&mut lanes, &self.sa);
		fnv_feed(&mut lanes, &self.sv);
		fnv_feed_neur(&mut lanes, &self.on_);
		fnv_feed_addr(&mut lanes, &self.oa);
		fnv_feed(&mut lanes, &self.ov);
		(lanes[0], lanes[1])
	}

	// ---- materialisation (cold paths: YAML, tests, diagnostics) -------------

	pub fn to_triples(&self) -> (Vec<(u32, u64, u8)>, Vec<(u32, u64, u8)>)
	{
		let st = (0..self.sn.len())
			.map(|i| (self.sn.get(i), self.sa.get(i), self.sv[i]))
			.collect();
		let ot = (0..self.on_.len())
			.map(|i| (self.on_.get(i), self.oa.get(i), self.ov[i]))
			.collect();
		(st, ot)
	}

	#[getter(state_universe)]
	pub fn state_universe_np<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u64>>>
	{
		let mut flat = Vec::with_capacity(self.sn.len() * 2);
		for i in 0..self.sn.len()
		{
			flat.push(self.sn.get(i) as u64);
			flat.push(self.sa.get(i));
		}
		Ok(flat.into_pyarray(py).reshape([self.sn.len(), 2])?)
	}

	#[getter(output_universe)]
	pub fn output_universe_np<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u64>>>
	{
		let mut flat = Vec::with_capacity(self.on_.len() * 2);
		for i in 0..self.on_.len()
		{
			flat.push(self.on_.get(i) as u64);
			flat.push(self.oa.get(i));
		}
		Ok(flat.into_pyarray(py).reshape([self.on_.len(), 2])?)
	}

	#[getter(state_values)]
	pub fn state_values_np<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>>
	{
		self.sv.clone().into_pyarray(py)
	}

	#[getter(output_values)]
	pub fn output_values_np<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>>
	{
		self.ov.clone().into_pyarray(py)
	}

	/// Both layers packed as pack_int_columns-compatible byte streams, entirely
	/// in Rust: ((b64, n, is_i128) state, (…) output). The Python packer built
	/// one 3-int tuple per cell first (~1.3 GB transient per big genome, per
	/// genome per stage-checkpoint save — the 12/07 OOM's neighbourhood).
	pub fn export_packed(&self) -> ((String, usize, bool), (String, usize, bool))
	{
		(
			pack_layer(&self.sn, &self.sa, &self.sv),
			pack_layer(&self.on_, &self.oa, &self.ov),
		)
	}

	/// Inverse of export_packed — YAML load without materialising triples.
	#[staticmethod]
	pub fn from_packed(
		state_b64: &str,
		state_n: usize,
		state_i128: bool,
		output_b64: &str,
		output_n: usize,
		output_i128: bool,
	) -> PyResult<Self>
	{
		let (sn, sa, sv) =
			unpack_layer(state_b64, state_n, state_i128, "state").map_err(PyValueError::new_err)?;
		let (on_, oa, ov) =
			unpack_layer(output_b64, output_n, output_i128, "output").map_err(PyValueError::new_err)?;
		Ok(Self {
			sn,
			sa,
			sv,
			on_,
			oa,
			ov,
		})
	}

	// ---- validity (mirrors recurrent_genome._check_layer) -------------------

	/// `output_widths` (WNN-11, ABI 87): per output neuron its own width in a stride-padded
	/// variable-width layer; None = the uniform `output_bits` (bit-identical to ABI 86).
	#[pyo3(signature = (state_neurons, state_bits, output_neurons, output_bits, output_widths=None))]
	pub fn validate(
		&self,
		state_neurons: u32,
		state_bits: u32,
		output_neurons: u32,
		output_bits: u32,
		output_widths: Option<Vec<u32>>,
	) -> PyResult<()>
	{
		validate_layer(
			&self.sn,
			&self.sa,
			&self.sv,
			state_neurons,
			state_bits,
			None,
			"state",
		)?;
		validate_layer(
			&self.on_,
			&self.oa,
			&self.ov,
			output_neurons,
			output_bits,
			output_widths.as_deref(),
			"output",
		)
	}

	// ---- remaps (in place; bit-exact via cell_remap) ------------------------
	// cell_remap takes wide slices; each remap widens THIS genome's columns
	// transiently (peak = one genome, same shape as the streamed save) and
	// re-narrows on store.
	//
	// WIDE LAYERS (> 64 address bits, 29/08/2026): above WIDE_ADDRESS_THRESHOLD
	// the address is a HASH of the tuple (ram_core::neuron_memory), not its
	// integer, so the bit arithmetic every remap below relies on (A -> A*2^d,
	// prefix insertion, window excision) has nothing to act on. The rule is
	// DROP-AND-RELEARN: a layer that is wide before OR after the mutation
	// forgets its carried cells and re-populates from the next training pass —
	// the same fate a neuron already meets when its CONNECTIVITY changes
	// (drop_changed_*). Callers pass the layer's address width before and after;
	// `None` (legacy callers) keeps the historical remap, which is only correct
	// at <= 64 bits — the staged Python passes the widths.

	#[pyo3(signature = (d, old_bits=None, new_bits=None))]
	pub fn remap_bits_state(&mut self, d: i64, old_bits: Option<u32>, new_bits: Option<u32>) -> PyResult<()>
	{
		if wide_layer(old_bits, new_bits)
		{
			self.clear_state();
			return Ok(());
		}
		let (wn, wa) = (self.sn.to_wide(), self.sa.to_wide());
		let (n, a, v) = if d > 0
		{
			cell_remap::remap_grow(&wn, &wa, &self.sv, d as u32).map_err(overflow_err)?
		}
		else
		{
			cell_remap::remap_shrink(&wn, &wa, &self.sv, (-d) as u32)
		};
		(self.sn, self.sa, self.sv) = (NeurCol::from_wide(n), AddrCol::from_wide(a), v);
		Ok(())
	}

	#[pyo3(signature = (d, old_bits=None, new_bits=None))]
	pub fn remap_bits_output(&mut self, d: i64, old_bits: Option<u32>, new_bits: Option<u32>) -> PyResult<()>
	{
		if wide_layer(old_bits, new_bits)
		{
			self.clear_output();
			return Ok(());
		}
		let (wn, wa) = (self.on_.to_wide(), self.oa.to_wide());
		let (n, a, v) = if d > 0
		{
			cell_remap::remap_grow(&wn, &wa, &self.ov, d as u32).map_err(overflow_err)?
		}
		else
		{
			cell_remap::remap_shrink(&wn, &wa, &self.ov, (-d) as u32)
		};
		(self.on_, self.oa, self.ov) = (NeurCol::from_wide(n), AddrCol::from_wide(a), v);
		Ok(())
	}

	/// STATE neurogenesis of +k / -k neurons: prefix reshapes in BOTH layers;
	/// on shrink, removed state neurons' own cells are dropped first.
	/// Mirrors RecurrentArchGenome._remap_state_neuro exactly.
	#[pyo3(signature = (k, sw, ow, pf, removed_floor, state_bits_old=None, state_bits_new=None, output_bits_old=None, output_bits_new=None))]
	pub fn state_neuro(
		&mut self,
		k: i64,
		sw: u32,
		ow: u32,
		pf: u32,
		removed_floor: u32,
		state_bits_old: Option<u32>,
		state_bits_new: Option<u32>,
		output_bits_old: Option<u32>,
		output_bits_new: Option<u32>,
	) -> PyResult<()>
	{
		// Neurogenesis reshapes the prefix of BOTH layers; each layer decides
		// independently whether it can carry (narrow) or must relearn (wide).
		let state_wide = wide_layer(state_bits_old, state_bits_new);
		let output_wide = wide_layer(output_bits_old, output_bits_new);
		if state_wide
		{
			self.clear_state();
		}
		if output_wide
		{
			self.clear_output();
		}
		if state_wide && output_wide
		{
			return Ok(());
		}
		if k > 0
		{
			if !state_wide
			{
				let (wn, wa) = (self.sn.to_wide(), self.sa.to_wide());
				let (n, a, v) = cell_remap::remap_prefix_grow(&wn, &wa, &self.sv, k as u32, sw, pf)
					.map_err(overflow_err)?;
				(self.sn, self.sa, self.sv) = (NeurCol::from_wide(n), AddrCol::from_wide(a), v);
			}
			if !output_wide
			{
				let (wn, wa) = (self.on_.to_wide(), self.oa.to_wide());
				let (n, a, v) = cell_remap::remap_prefix_grow(&wn, &wa, &self.ov, k as u32, ow, pf)
					.map_err(overflow_err)?;
				(self.on_, self.oa, self.ov) = (NeurCol::from_wide(n), AddrCol::from_wide(a), v);
			}
		}
		else
		{
			if !state_wide
			{
				let (wn, wa) = (self.sn.to_wide(), self.sa.to_wide());
				let (n, a, v) = cell_remap::drop_neurons_ge(&wn, &wa, &self.sv, removed_floor);
				let (n, a, v) = cell_remap::remap_prefix_shrink(&n, &a, &v, (-k) as u32, sw, pf);
				(self.sn, self.sa, self.sv) = (NeurCol::from_wide(n), AddrCol::from_wide(a), v);
			}
			if !output_wide
			{
				let (wn, wa) = (self.on_.to_wide(), self.oa.to_wide());
				let (n, a, v) = cell_remap::remap_prefix_shrink(&wn, &wa, &self.ov, (-k) as u32, ow, pf);
				(self.on_, self.oa, self.ov) = (NeurCol::from_wide(n), AddrCol::from_wide(a), v);
			}
		}
		Ok(())
	}

	/// Surgical removal of state neuron k: drop its cells, reindex higher state
	/// neurons down by one, excise its pf-bit prefix window from every address
	/// in BOTH layers. Mirrors RecurrentArchGenome.remove_state_neuron.
	#[pyo3(signature = (k, p_lsb_s, p_lsb_o, pf, state_bits=None, output_bits=None))]
	pub fn remove_state_neuron(
		&mut self,
		k: u32,
		p_lsb_s: u32,
		p_lsb_o: u32,
		pf: u32,
		state_bits: Option<u32>,
		output_bits: Option<u32>,
	)
	{
		// Widths BEFORE the excision (after = before - pf, narrower, so "before"
		// alone decides). A wide layer cannot excise a bit window from a hash.
		let state_wide = wide_layer(state_bits, None);
		let output_wide = wide_layer(output_bits, None);
		if state_wide
		{
			self.clear_state();
		}
		if output_wide
		{
			self.clear_output();
		}
		if !state_wide
		{
			self.remove_state_neuron_narrow(k, p_lsb_s, pf);
		}
		if !output_wide
		{
			let (wn, wa) = (self.on_.to_wide(), self.oa.to_wide());
			let (n, a, v) = cell_remap::remap_delete_bit_window(&wn, &wa, &self.ov, p_lsb_o, pf);
			(self.on_, self.oa, self.ov) = (NeurCol::from_wide(n), AddrCol::from_wide(a), v);
		}
	}

	pub fn drop_output_neurons_ge(&mut self, limit: u32)
	{
		let (wn, wa) = (self.on_.to_wide(), self.oa.to_wide());
		let (n, a, v) = cell_remap::drop_neurons_ge(&wn, &wa, &self.ov, limit);
		(self.on_, self.oa, self.ov) = (NeurCol::from_wide(n), AddrCol::from_wide(a), v);
	}

	/// OUTPUT neurogenesis (bank-growth fix): move every output cell to its
	/// neuron's new index (`old_to_new`, -1 = neuron removed), so Lamarckian cells
	/// keep driving the bank / level / E-I half they were trained for.
	pub fn reindex_output_neurons(&mut self, old_to_new: Vec<i64>)
	{
		let (wn, wa) = (self.on_.to_wide(), self.oa.to_wide());
		let (n, a, v) = cell_remap::reindex_neurons(&wn, &wa, &self.ov, &old_to_new);
		(self.on_, self.oa, self.ov) = (NeurCol::from_wide(n), AddrCol::from_wide(a), v);
	}

	pub fn drop_changed_state(&mut self, changed: Vec<u32>)
	{
		let (wn, wa) = (self.sn.to_wide(), self.sa.to_wide());
		let (n, a, v) = cell_remap::drop_changed_neurons(&wn, &wa, &self.sv, &changed);
		(self.sn, self.sa, self.sv) = (NeurCol::from_wide(n), AddrCol::from_wide(a), v);
	}

	pub fn drop_changed_output(&mut self, changed: Vec<u32>)
	{
		let (wn, wa) = (self.on_.to_wide(), self.oa.to_wide());
		let (n, a, v) = cell_remap::drop_changed_neurons(&wn, &wa, &self.ov, &changed);
		(self.on_, self.oa, self.ov) = (NeurCol::from_wide(n), AddrCol::from_wide(a), v);
	}

	/// Inheritance filter (arch_strategy._filter_inherited_cells): keep a cell iff
	/// its neuron survives in the child, its address fits the child's 2^bits space
	/// (addresses are u64 by construction, so bits >= 64 means no address check),
	/// and its neuron's wiring did not change. WNN-11 (ABI 87): `output_widths` = the
	/// child's per-neuron output widths (a cell must fit ITS neuron's 2^width); None =
	/// the uniform `output_bits` (bit-identical to ABI 86).
	#[allow(clippy::too_many_arguments)]
	#[pyo3(signature = (state_neurons, state_bits, changed_state, output_neurons, output_bits, changed_output, output_widths=None))]
	pub fn filter_inherited(
		&self,
		state_neurons: u32,
		state_bits: u32,
		changed_state: Vec<u32>,
		output_neurons: u32,
		output_bits: u32,
		changed_output: Vec<u32>,
		output_widths: Option<Vec<u32>>,
	) -> Self
	{
		use std::collections::HashSet;
		let cs: HashSet<u32> = changed_state.into_iter().collect();
		let co: HashSet<u32> = changed_output.into_iter().collect();
		let ow = output_widths.as_deref();
		let keep = |n: u32, a: u64, limit: u32, bits: u32, changed: &HashSet<u32>| {
			n < limit && fits(a, bits) && !changed.contains(&n)
		};
		let mut out = Self::default();
		for i in 0..self.sn.len()
		{
			if keep(
				self.sn.get(i),
				self.sa.get(i),
				state_neurons,
				state_bits,
				&cs,
			)
			{
				out.sn.push(self.sn.get(i));
				out.sa.push(self.sa.get(i));
				out.sv.push(self.sv[i]);
			}
		}
		for i in 0..self.on_.len()
		{
			if keep(
				self.on_.get(i),
				self.oa.get(i),
				output_neurons,
				neuron_bits(ow, self.on_.get(i), output_bits),
				&co,
			)
			{
				out.on_.push(self.on_.get(i));
				out.oa.push(self.oa.get(i));
				out.ov.push(self.ov[i]);
			}
		}
		out
	}

	// ---- GA-MEMORY value operators (same memory_ops the Python called) ------

	/// Nudge ~rate of the values one step, both layers, in place. Identical
	/// draws to the old memory_mutate_values(values, quad, rate, seed, 0, 0, L)
	/// calls — same function, same coordinates, zero FFI payload.
	pub fn mutate_values(&mut self, quad: bool, rate: f64, seed: u64)
	{
		memory_ops::mutate_values(
			&mut self.sv,
			quad,
			rate,
			seed,
			0,
			0,
			memory_ops::LAYER_STATE,
		);
		memory_ops::mutate_values(
			&mut self.ov,
			quad,
			rate,
			seed,
			0,
			0,
			memory_ops::LAYER_OUTPUT,
		);
	}

	/// Address-KEYED value crossover in place: self's universe is the base (the
	/// child cloned parent `a`, so self's values ARE a's values); where `b`
	/// holds the same (neuron, address) key, adopt b's value with p=0.5.
	pub fn crossover_values_from(&mut self, b: PyRef<GenomeCells>, seed: u64)
	{
		self.sv = memory_ops::crossover_values_keyed(
			&self.sn.to_wide(),
			&self.sa.to_wide(),
			&self.sv,
			&b.sn.to_wide(),
			&b.sa.to_wide(),
			&b.sv,
			seed,
			0,
			0,
			memory_ops::LAYER_STATE,
		);
		self.ov = memory_ops::crossover_values_keyed(
			&self.on_.to_wide(),
			&self.oa.to_wide(),
			&self.ov,
			&b.on_.to_wide(),
			&b.oa.to_wide(),
			&b.ov,
			seed,
			0,
			0,
			memory_ops::LAYER_OUTPUT,
		);
	}

	/// Indices where values differ from `other` (Tabu move tokens). Universes
	/// are index-aligned in the MEMORY phase (frozen architecture).
	pub fn diff_indices(&self, other: PyRef<GenomeCells>) -> (Vec<u32>, Vec<u32>)
	{
		let sd = self
			.sv
			.iter()
			.zip(other.sv.iter())
			.enumerate()
			.filter(|(_, (a, b))| a != b)
			.map(|(i, _)| i as u32)
			.collect();
		let od = self
			.ov
			.iter()
			.zip(other.ov.iter())
			.enumerate()
			.filter(|(_, (a, b))| a != b)
			.map(|(i, _)| i as u32)
			.collect();
		(sd, od)
	}
}

// ---- tests -----------------------------------------------------------------

#[cfg(test)]
mod narrow_tests
{
	use super::*;

	/// The OLD digest (pre-narrowing): FNV-1a over concatenated LE bytes of
	/// u32 neuron / u64 addr / u8 value buffers. Reproduced here verbatim so
	/// the width-invariance contract is pinned by test, not by comment.
	fn old_digest(sn: &[u32], sa: &[u64], sv: &[u8], on_: &[u32], oa: &[u64], ov: &[u8])
		-> (u64, u64)
	{
		let mut lanes = [0xcbf2_9ce4_8422_2325u64, 0x51_7cc1_b727_220a_95u64];
		let b32 = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
		let b64_ = |v: &[u64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
		fnv_feed(&mut lanes, &b32(sn));
		fnv_feed(&mut lanes, &b64_(sa));
		fnv_feed(&mut lanes, sv);
		fnv_feed(&mut lanes, &b32(on_));
		fnv_feed(&mut lanes, &b64_(oa));
		fnv_feed(&mut lanes, ov);
		(lanes[0], lanes[1])
	}

	fn sample() -> (Vec<u32>, Vec<u64>, Vec<u8>, Vec<u32>, Vec<u64>, Vec<u8>)
	{
		(
			vec![0, 1, 7],
			vec![5, 1 << 20, (1 << 30) - 1],
			vec![1, 2, 3],
			vec![2, 65_000],
			vec![9, 1 << 31],
			vec![0, 3],
		)
	}

	#[test]
	fn narrow_storage_engages_for_small_values()
	{
		let (sn, sa, sv, on_, oa, ov) = sample();
		let g = GenomeCells::from_columns(sn, sa, sv, on_, oa, ov).unwrap();
		assert!(
			matches!(g.sn, NeurCol::W16(_)),
			"small neuron ids must store u16"
		);
		assert!(
			matches!(g.sa, AddrCol::W32(_)),
			"b<=32 addresses must store u32"
		);
		assert!(matches!(g.oa, AddrCol::W32(_)));
	}

	#[test]
	fn digest_is_width_invariant()
	{
		// Narrow-stored cells must fingerprint EXACTLY as the old u32/u64
		// storage did — dedup identity may never depend on storage width.
		let (sn, sa, sv, on_, oa, ov) = sample();
		let g = GenomeCells::from_columns(
			sn.clone(),
			sa.clone(),
			sv.clone(),
			on_.clone(),
			oa.clone(),
			ov.clone(),
		)
		.unwrap();
		assert!(
			matches!(g.sa, AddrCol::W32(_)),
			"precondition: narrow storage"
		);
		assert_eq!(g.digest(), old_digest(&sn, &sa, &sv, &on_, &oa, &ov));
		// And a genuinely wide genome (promoted columns) must ALSO match.
		let sa_wide = vec![5u64, 1 << 40, u64::MAX];
		let gw = GenomeCells::from_columns(
			sn.clone(),
			sa_wide.clone(),
			sv.clone(),
			on_.clone(),
			oa.clone(),
			ov.clone(),
		)
		.unwrap();
		assert!(
			matches!(gw.sa, AddrCol::W64(_)),
			"precondition: wide storage"
		);
		assert_eq!(gw.digest(), old_digest(&sn, &sa_wide, &sv, &on_, &oa, &ov));
	}

	#[test]
	fn push_promotion_preserves_prefix()
	{
		let mut a = AddrCol::default();
		a.push(7);
		a.push(u32::MAX as u64); // still narrow
		assert!(matches!(a, AddrCol::W32(_)));
		a.push(u32::MAX as u64 + 1); // first wide element -> promote
		assert!(matches!(a, AddrCol::W64(_)));
		assert_eq!(
			(a.get(0), a.get(1), a.get(2)),
			(7, u32::MAX as u64, u32::MAX as u64 + 1)
		);
		let mut n = NeurCol::default();
		n.push(3);
		n.push(u16::MAX as u32 + 1);
		assert!(matches!(n, NeurCol::W32(_)));
		assert_eq!((n.get(0), n.get(1)), (3, u16::MAX as u32 + 1));
	}

	#[test]
	fn packed_round_trip_narrow_and_wide()
	{
		let (sn, sa, sv, on_, oa, ov) = sample();
		let g = GenomeCells::from_columns(sn, sa, sv, on_, oa, ov).unwrap();
		let ((sb, sn_n, sw), (ob, on_n, ow)) = g.export_packed();
		assert!(!sw && !ow, "b<=63 packs as i64 rows");
		let h = GenomeCells::from_packed(&sb, sn_n, sw, &ob, on_n, ow).unwrap();
		assert_eq!(g.digest(), h.digest(), "pack/unpack must preserve identity");
		assert_eq!(h.counts(), (3, 2));
	}
}

#[cfg(test)]
mod wide_layer_tests
{
	use super::*;

	fn cells() -> GenomeCells
	{
		GenomeCells::from_columns(
			vec![0, 1],
			vec![5, 9],
			vec![1, 2],
			vec![0, 3],
			vec![7, 1 << 40],
			vec![3, 1],
		)
		.unwrap()
	}

	/// WNN-11: a variable-width output layer checks each cell against ITS neuron's 2^width;
	/// None (or widths == the layer's bits) is the ABI 86 uniform check.
	#[test]
	fn per_neuron_widths_bound_output_cells()
	{
		let g = GenomeCells::from_columns(vec![], vec![], vec![], vec![0, 1, 1], vec![0b111, 0b11, 0b1111], vec![3, 1, 3]).unwrap();
		assert!(g.validate(0, 0, 2, 4, None).is_ok(), "uniform 4 bits: all fit");
		assert!(g.validate(0, 0, 2, 4, Some(vec![4, 4])).is_ok(), "widths == layer bits: identical");
		assert!(g.validate(0, 0, 2, 4, Some(vec![3, 2])).is_err(), "neuron 1 is 2 bits wide: 0b1111 does not fit");
		let kept = g.filter_inherited(0, 0, vec![], 2, 4, vec![], Some(vec![3, 2]));
		assert_eq!(kept.to_triples().1, vec![(0, 0b111, 3), (1, 0b11, 1)], "the cell beyond its neuron's width goes");
		let uniform = g.filter_inherited(0, 0, vec![], 2, 4, vec![], None);
		assert_eq!(uniform.to_triples(), g.filter_inherited(0, 0, vec![], 2, 4, vec![], Some(vec![4, 4])).to_triples());
	}

	#[test]
	fn narrow_remap_is_unchanged_with_and_without_widths()
	{
		let mut legacy = cells();
		legacy.remap_bits_output(1, None, None).unwrap();
		let mut with_widths = cells();
		with_widths.remap_bits_output(1, Some(40), Some(41)).unwrap();
		assert_eq!(legacy.to_triples(), with_widths.to_triples());
		assert_eq!(with_widths.counts(), (2, 4), "grow by 1 doubles output cells");
	}

	#[test]
	fn wide_layer_drops_and_relearns_only_that_layer()
	{
		let mut g = cells();
		g.remap_bits_output(2, Some(96), Some(98)).unwrap();
		assert_eq!(g.counts(), (2, 0), "wide output layer forgets; state untouched");

		let mut g = cells();
		g.remap_bits_state(-1, Some(70), Some(69)).unwrap();
		assert_eq!(g.counts(), (0, 2), "wide state layer forgets; output untouched");

		// Crossing the threshold in either direction is wide.
		let mut g = cells();
		g.remap_bits_output(1, Some(64), Some(65)).unwrap();
		assert_eq!(g.counts(), (2, 0));
		let mut g = cells();
		g.remap_bits_output(-1, Some(65), Some(64)).unwrap();
		assert_eq!(g.counts(), (2, 0));
		// Exactly 64 is still narrow (raw address).
		let mut g = cells();
		g.remap_bits_output(1, Some(63), Some(64)).unwrap();
		assert_eq!(g.counts(), (2, 4));
	}

	#[test]
	fn state_neuro_and_remove_respect_per_layer_width()
	{
		let mut g = cells();
		g.state_neuro(1, 4, 4, 2, 0, Some(70), Some(72), Some(20), Some(22)).unwrap();
		assert_eq!(g.counts().0, 0, "wide state layer dropped");
		assert!(g.counts().1 > 0, "narrow output layer carried");

		let mut g = cells();
		g.remove_state_neuron(0, 0, 0, 2, Some(20), Some(80));
		assert!(g.counts().0 > 0, "narrow state layer carried (neuron 1 survives)");
		assert_eq!(g.counts().1, 0, "wide output layer dropped");
	}
}
