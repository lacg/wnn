//! YAML everywhere (WNN-13, NO JSON — YAML ONLY).
//!
//! The dashboard speaks YAML on every wire (HTTP bodies, WebSocket frames) and stores YAML text in
//! every document column (flows.config_json, test_summaries.threshold_metadata, ...). The column
//! NAMES keep their historical `_json` suffix; their CONTENT is YAML. JSON is a subset of YAML, so a
//! legacy row the migration has not reached yet still parses through `from_text`.
//!
//! - `Value` / `Mapping`: the dynamic document type (serde_norway, the maintained serde_yaml fork).
//! - `to_text` / `from_text`: one YAML document <-> a serde type (columns, frames).
//! - `to_value`: any Serialize -> `Value` (the `yaml!` macro's engine).
//! - `Yaml<T>`: the axum body extractor + response (see `body.rs`).

mod body;
mod emit;

pub use body::{YAML_CONTENT_TYPE, Yaml};
pub use serde_norway::{Mapping, Value};

/// Serialize to one YAML document that YAML 1.1 and 1.2 readers type identically (see `emit.rs`).
pub fn to_text<T: serde::Serialize + ?Sized>(value: &T) -> Result<String, serde_norway::Error>
{
	Ok(emit::emit(&serde_norway::to_value(value)?))
}

/// Parse one YAML (or legacy JSON) document.
pub fn from_text<T: serde::de::DeserializeOwned>(text: &str) -> Result<T, serde_norway::Error>
{
	serde_norway::from_str(text)
}

/// Any Serialize -> `Value`. Infallible for the plain data the dashboard builds (maps with string
/// keys, numbers, strings, options); a failure is a programming error, reported as a string value
/// so a response is never silently dropped.
pub fn to_value<T: serde::Serialize + ?Sized>(value: &T) -> Value
{
	serde_norway::to_value(value).unwrap_or_else(|e| Value::String(format!("<unserializable: {e}>")))
}

/// Build a YAML `Value` like `serde_json::json!` did, for the two shapes the dashboard uses:
/// `yaml!({"key": expr, ...})` (a mapping, insertion-ordered; nest with an inner `yaml!({...})`)
/// and `yaml!(expr)` (any Serialize).
#[macro_export]
macro_rules! yaml {
	({ $($key:literal : $val:expr),* $(,)? }) => {{
		#[allow(unused_mut)]
		let mut map = $crate::yaml::Mapping::new();
		$( map.insert($crate::yaml::Value::String(($key).to_string()), $crate::yaml::to_value(&$val)); )*
		$crate::yaml::Value::Mapping(map)
	}};
	($val:expr) => {
		$crate::yaml::to_value(&$val)
	};
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn floats_round_trip_bit_exact()
	{
		let values = [0.1_f64, 1.0 / 3.0, 1e-7, 1e16, 2.5e-308, f64::MAX, -0.0, 0.45374998450279236];
		let text = to_text(&values.to_vec()).unwrap();
		let back: Vec<f64> = from_text(&text).unwrap();
		for (a, b) in values.iter().zip(back.iter())
		{
			assert_eq!(a.to_bits(), b.to_bits(), "{a} -> {text}");
		}
	}

	#[test]
	fn legacy_json_documents_parse()
	{
		let v: Value = from_text(r#"{"a": 1, "b": [1.5, "x", null, true], "c": {"d": 1e-07}}"#).unwrap();
		assert_eq!(v["a"].as_i64(), Some(1));
		assert_eq!(v["b"][0].as_f64(), Some(1.5));
		assert!(v["b"][2].is_null());
		assert_eq!(v["c"]["d"].as_f64(), Some(1e-7));
	}

	#[test]
	fn ambiguous_strings_stay_strings()
	{
		// YAML 1.1 readers (PyYAML) would read these as bools/numbers/dates if left plain.
		let strings = ["yes", "no", "on", "off", "y", "n", "1e3", "2026-12-11", "1:20", "null", "~", "0x10", ".5"];
		let text = to_text(&strings.to_vec()).unwrap();
		let back: Vec<String> = from_text(&text).unwrap();
		assert_eq!(back, strings.to_vec(), "{text}");
	}

	#[test]
	fn macro_builds_ordered_mapping()
	{
		let id = 7_i64;
		let v = yaml!({"id": id, "name": "x", "nested": yaml!({"ok": true})});
		assert_eq!(to_text(&v).unwrap(), "id: 7\nname: x\nnested:\n  ok: true\n");
	}
}
