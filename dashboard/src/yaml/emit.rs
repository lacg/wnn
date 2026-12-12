//! The dashboard's YAML emitter: one document that EVERY reader types identically (WNN-13).
//!
//! serde_norway's serializer is YAML 1.2: it leaves `off`, `yes`, `on`, `y`, `1:20`, `1_000` plain,
//! and PyYAML (YAML 1.1, the worker's reader) then reads booleans / ints where the dashboard meant
//! strings — the migration's independent check caught `ids_encoding_dedupe: off` turning into False.
//! So the dashboard emits its own text from the `Value` tree, with rules safe under 1.1 AND 1.2:
//! - a string is plain only when it starts with a letter or `_`, uses `[A-Za-z0-9_./ -]`, has no
//!   trailing space, and is not a 1.1/1.2 bool/null word; everything else is double-quoted with
//!   JSON-compatible escapes (a JSON string is a valid YAML double-quoted scalar);
//! - floats are shortest-round-trip with a dot in the mantissa and a signed exponent (`1.0e-7`,
//!   `1.5e+16`), the only form both the 1.1 and 1.2 float rules accept; non-finite = `.nan`/`.inf`;
//! - block mappings/sequences, 2-space indent; empty collections `{}` / `[]`.

use std::fmt::Write;

use serde_norway::Value;

/// Bool / null words of YAML 1.1 and 1.2, plus the JSON non-finite words wnn.io's loader reads as
/// floats (compared lowercased, so every case variant counts).
const RESERVED_WORDS: &[&str] = &["y", "n", "yes", "no", "on", "off", "true", "false", "null", "~", "nan", "inf", "infinity"];

pub fn emit(value: &Value) -> String
{
	let mut out = String::new();
	match value
	{
		Value::Mapping(m) if !m.is_empty() => emit_mapping(&mut out, m, 0),
		Value::Sequence(s) if !s.is_empty() => emit_sequence(&mut out, s, 0),
		other =>
		{
			out.push_str(&scalar(other));
			out.push('\n');
		}
	}
	out
}

fn is_block(value: &Value) -> bool
{
	match value
	{
		Value::Mapping(m) => !m.is_empty(),
		Value::Sequence(s) => !s.is_empty(),
		Value::Tagged(t) => is_block(&t.value),
		_ => false,
	}
}

fn pad(out: &mut String, indent: usize)
{
	out.extend(std::iter::repeat_n(' ', indent));
}

fn emit_mapping(out: &mut String, map: &serde_norway::Mapping, indent: usize)
{
	for (key, value) in map
	{
		pad(out, indent);
		out.push_str(&scalar(key));
		out.push(':');
		emit_child(out, value, indent);
	}
}

fn emit_sequence(out: &mut String, seq: &[Value], indent: usize)
{
	for item in seq
	{
		pad(out, indent);
		out.push('-');
		match item
		{
			// "- k: v" with the rest of the mapping aligned under the first key
			Value::Mapping(m) if !m.is_empty() =>
			{
				let mut body = String::new();
				emit_mapping(&mut body, m, indent + 2);
				out.push(' ');
				out.push_str(&body[indent + 2..]);
			}
			_ => emit_child(out, item, indent),
		}
	}
}

/// After `key:` or `-`: a scalar on the same line, a collection on the next lines (indent + 2).
fn emit_child(out: &mut String, value: &Value, indent: usize)
{
	let value = match value
	{
		Value::Tagged(t) =>
		{
			let _ = write!(out, " {}", t.tag);
			&t.value
		}
		v => v,
	};
	match value
	{
		Value::Mapping(m) if is_block(value) =>
		{
			out.push('\n');
			emit_mapping(out, m, indent + 2);
		}
		Value::Sequence(s) if is_block(value) =>
		{
			out.push('\n');
			emit_sequence(out, s, indent + 2);
		}
		other =>
		{
			out.push(' ');
			out.push_str(&scalar(other));
			out.push('\n');
		}
	}
}

fn scalar(value: &Value) -> String
{
	match value
	{
		Value::Null => "null".into(),
		Value::Bool(b) => b.to_string(),
		Value::Number(n) if n.is_i64() || n.is_u64() => n.to_string(),
		Value::Number(n) => float(n.as_f64().unwrap_or(f64::NAN)),
		Value::String(s) => string(s),
		Value::Mapping(_) => "{}".into(),
		Value::Sequence(_) => "[]".into(),
		Value::Tagged(t) => format!("{} {}", t.tag, scalar(&t.value)),
	}
}

pub(crate) fn float(v: f64) -> String
{
	if v.is_nan()
	{
		return ".nan".into();
	}
	if v.is_infinite()
	{
		return if v > 0.0 { ".inf".into() } else { "-.inf".into() };
	}
	// Debug = shortest round-trip; scientific outside 1e-5..1e16 ("1e-7", "1.5e16").
	let text = format!("{v:?}");
	let Some((mantissa, exponent)) = text.split_once('e')
	else
	{
		return text;
	};
	let mantissa = if mantissa.contains('.') { mantissa.to_string() } else { format!("{mantissa}.0") };
	let exponent = if exponent.starts_with('-') { exponent.to_string() } else { format!("+{exponent}") };
	format!("{mantissa}e{exponent}")
}

pub(crate) fn plain_safe(s: &str) -> bool
{
	let Some(first) = s.chars().next()
	else
	{
		return false;
	};
	(first.is_ascii_alphabetic() || first == '_')
		&& !s.ends_with(' ')
		&& s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '/' | ' ' | '-'))
		&& !RESERVED_WORDS.contains(&s.to_ascii_lowercase().as_str())
}

fn string(s: &str) -> String
{
	if plain_safe(s)
	{
		return s.to_string();
	}
	let mut out = String::with_capacity(s.len() + 2);
	out.push('"');
	for c in s.chars()
	{
		match c
		{
			'"' => out.push_str("\\\""),
			'\\' => out.push_str("\\\\"),
			'\n' => out.push_str("\\n"),
			'\r' => out.push_str("\\r"),
			'\t' => out.push_str("\\t"),
			c if (c as u32) < 0x20 || c == '\u{7f}' || c == '\u{85}' || c == '\u{2028}' || c == '\u{2029}' || c == '\u{feff}' =>
			{
				let _ = write!(out, "\\u{:04x}", c as u32);
			}
			c => out.push(c),
		}
	}
	out.push('"');
	out
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn floats_carry_a_dot_and_a_signed_exponent()
	{
		assert_eq!(float(1e-7), "1.0e-7");
		assert_eq!(float(1.5e16), "1.5e+16");
		assert_eq!(float(1.0), "1.0");
		assert_eq!(float(0.45374998450279236), "0.45374998450279236");
		assert_eq!(float(-0.0), "-0.0");
		assert_eq!(float(f64::NEG_INFINITY), "-.inf");
	}

	#[test]
	fn yaml_1_1_typed_words_are_quoted()
	{
		for s in ["off", "On", "YES", "n", "~", "null", "1:20", "1_000", "2026-12-11", "0x10", ".5", "", "a: b", "x ", "#c", "-a"]
		{
			assert!(!plain_safe(s), "{s:?} must be quoted");
		}
		for s in ["grid_search", "unsw-nb15", "random_3way", "Grid Search (neurons x bits)".split(' ').next().unwrap(), "a/b.c"]
		{
			assert!(plain_safe(s), "{s:?} may stay plain");
		}
	}

	#[test]
	fn nested_document_round_trips_through_serde_norway()
	{
		let text = r#"{"a": {"b": [1, 2.5, "off", null, {"c": "x\ny \"q\""}, [], {}]}, "d": [[1, 2], {"e": true}], "f": 1e-07, "g": "üñí ×"}"#;
		let v: Value = serde_norway::from_str(text).unwrap();
		let yaml = emit(&v);
		let back: Value = serde_norway::from_str(&yaml).unwrap();
		assert_eq!(back, v, "{yaml}");
		assert!(yaml.contains("- \"off\""), "{yaml}");
		assert!(yaml.contains("- e: true"), "{yaml}");
	}

	#[test]
	fn sequence_of_mappings_is_compact()
	{
		let v: Value = serde_norway::from_str(r#"[{"id": 1, "x": {"z": [1]}}, {"id": 2}]"#).unwrap();
		assert_eq!(emit(&v), "- id: 1\n  x:\n    z:\n      - 1\n- id: 2\n");
	}
}
