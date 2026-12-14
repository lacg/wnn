//! One-shot migration of the document columns from JSON text to YAML text (WNN-13).
//!
//!   wnn-dashboard migrate-yaml <path/to/wnn.db> [--batch N] [--dry-run]
//!
//! - Converts every row whose column text is still JSON-shaped (starts with `{` or `[`). YAML written
//!   by serde_norway is block style, so a converted row never starts with `{`/`[` again — except an
//!   empty `{}` / `[]`, which is the same text in both formats and is rewritten identically.
//! - Round-trip proof per row, before anything is written: parse the legacy text (JSON is YAML),
//!   emit YAML, parse the YAML back, and require the two documents to be equal. One mismatch aborts
//!   the whole batch (nothing in it is written) and the run, naming table/column/rowid.
//! - Bare JSON `NaN` / `Infinity` / `-Infinity` tokens (Python's json.dumps writes them) are not YAML
//!   floats; they are rewritten to `.nan` / `.inf` / `-.inf` outside string literals before parsing,
//!   so they stay floats instead of silently becoming strings.
//! - Resumable and idempotent: each batch is one transaction; re-running continues with the rows
//!   that are still JSON-shaped. Keyed by rowid (every table here has an INTEGER PRIMARY KEY).
//! - Run it with the dashboard and the worker STOPPED, on a backed-up DB (see the WNN-13 runbook).

use anyhow::{Result, bail};
use sqlx::Row;
use sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions};
use std::str::FromStr;

use crate::yaml::Value;

/// Every column that holds a serialized document. Names keep their legacy `_json` suffix.
pub const DOCUMENT_COLUMNS: &[(&str, &str)] = &[
	("flows", "config_json"),
	("experiments", "params_json"),
	("experiments", "extra_metrics_json"),
	("experiments", "gating_results"),
	("test_summaries", "threshold_metadata"),
	("checkpoints", "genome_stats_json"),
	("gating_runs", "config_json"),
	("gating_runs", "results_json"),
	("combined_test_summaries", "per_stage_ce_json"),
	("combined_test_summaries", "per_stage_acc_json"),
	("genomes", "tiers_json"),
	("genomes", "hf_config_json"),
	("flow_reports", "json"),
	("seed_runs", "extra_json"),
];

pub struct MigrationArgs
{
	pub db_path: String,
	pub batch: i64,
	pub dry_run: bool,
}

#[derive(Default)]
struct ColumnTally
{
	converted: u64,
	rewritten_nonfinite: u64,
}

pub fn parse_args(args: &[String]) -> Result<MigrationArgs>
{
	let mut out = MigrationArgs { db_path: String::new(), batch: 2000, dry_run: false };
	let mut it = args.iter();
	while let Some(a) = it.next()
	{
		match a.as_str()
		{
			"--dry-run" => out.dry_run = true,
			"--batch" => out.batch = it.next().map(|v| v.parse()).transpose()?.unwrap_or(2000),
			p if out.db_path.is_empty() => out.db_path = p.to_string(),
			other => bail!("unexpected argument {other:?}"),
		}
	}
	if out.db_path.is_empty()
	{
		bail!("usage: wnn-dashboard migrate-yaml <path/to/wnn.db> [--batch N] [--dry-run]");
	}
	Ok(out)
}

pub async fn run(args: &MigrationArgs) -> Result<()>
{
	let options = SqliteConnectOptions::from_str(&format!("sqlite://{}", args.db_path))?
		.journal_mode(sqlx::sqlite::SqliteJournalMode::Wal)
		.busy_timeout(std::time::Duration::from_secs(30));
	let pool = SqlitePoolOptions::new().max_connections(1).connect_with(options).await?;
	for (table, column) in DOCUMENT_COLUMNS
	{
		if !column_exists(&pool, table, column).await?
		{
			println!("[migrate-yaml] {table}.{column}: absent, skipped");
			continue;
		}
		let tally = migrate_column(&pool, table, column, args).await?;
		let remaining = count_json_shaped(&pool, table, column).await?;
		println!(
			"[migrate-yaml] {table}.{column}: converted {} (non-finite tokens rewritten in {}), JSON-shaped left {remaining}{}",
			tally.converted,
			tally.rewritten_nonfinite,
			if args.dry_run { " [dry-run]" } else { "" }
		);
	}
	pool.close().await;
	Ok(())
}

async fn column_exists(pool: &sqlx::SqlitePool, table: &str, column: &str) -> Result<bool>
{
	let n: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM pragma_table_info(?) WHERE name = ?")
		.bind(table)
		.bind(column)
		.fetch_one(pool)
		.await?;
	Ok(n > 0)
}

/// `{}` / `[]` are identical in both formats, so they do not count as unconverted.
fn json_shaped_sql(column: &str) -> String
{
	format!("{column} IS NOT NULL AND substr(ltrim({column}), 1, 1) IN ('{{', '[') AND trim({column}) NOT IN ('{{}}', '[]')")
}

async fn count_json_shaped(pool: &sqlx::SqlitePool, table: &str, column: &str) -> Result<i64>
{
	let sql = format!("SELECT COUNT(*) FROM {table} WHERE {}", json_shaped_sql(column));
	Ok(sqlx::query_scalar(&sql).fetch_one(pool).await?)
}

async fn migrate_column(pool: &sqlx::SqlitePool, table: &str, column: &str, args: &MigrationArgs) -> Result<ColumnTally>
{
	let select = format!(
		"SELECT rowid AS rid, {column} AS doc FROM {table} WHERE rowid > ? AND {} ORDER BY rowid LIMIT ?",
		json_shaped_sql(column)
	);
	let update = format!("UPDATE {table} SET {column} = ? WHERE rowid = ?");
	let mut tally = ColumnTally::default();
	let mut cursor: i64 = 0;
	loop
	{
		let rows = sqlx::query(&select).bind(cursor).bind(args.batch).fetch_all(pool).await?;
		let Some(last) = rows.last()
		else
		{
			return Ok(tally);
		};
		cursor = last.get("rid");
		let mut converted = Vec::with_capacity(rows.len());
		for row in &rows
		{
			let rid: i64 = row.get("rid");
			let legacy: String = row.get("doc");
			let (yaml, nonfinite) = convert(&legacy).map_err(|e| anyhow::anyhow!("{table}.{column} rowid {rid}: {e}"))?;
			tally.rewritten_nonfinite += nonfinite as u64;
			converted.push((rid, yaml));
		}
		if !args.dry_run
		{
			let mut tx = pool.begin().await?;
			for (rid, yaml) in &converted
			{
				sqlx::query(&update).bind(yaml).bind(rid).execute(&mut *tx).await?;
			}
			tx.commit().await?;
		}
		tally.converted += converted.len() as u64;
	}
}

/// Legacy JSON text -> YAML text, with the round-trip equality proof. Returns (yaml, had_nonfinite).
pub fn convert(legacy: &str) -> Result<(String, bool)>
{
	let (normalized, nonfinite) = rewrite_nonfinite_tokens(legacy);
	let original: Value = crate::yaml::from_text(&normalized).map_err(|e| anyhow::anyhow!("legacy parse: {e}"))?;
	let yaml = crate::yaml::to_text(&original)?;
	let back: Value = crate::yaml::from_text(&yaml).map_err(|e| anyhow::anyhow!("re-parse: {e}"))?;
	if back != original
	{
		bail!("round-trip mismatch");
	}
	Ok((yaml, nonfinite))
}

/// Replace bare `NaN`, `Infinity`, `-Infinity` (outside JSON string literals) by YAML's `.nan`,
/// `.inf`, `-.inf`.
fn rewrite_nonfinite_tokens(text: &str) -> (std::borrow::Cow<'_, str>, bool)
{
	if !text.contains("NaN") && !text.contains("Infinity")
	{
		return (std::borrow::Cow::Borrowed(text), false);
	}
	let mut out = String::with_capacity(text.len());
	let (mut in_string, mut escaped, mut changed) = (false, false, false);
	let mut rest = text;
	while let Some(ch) = rest.chars().next()
	{
		if in_string
		{
			in_string = escaped || ch != '"';
			escaped = !escaped && ch == '\\';
		}
		else if ch == '"'
		{
			in_string = true;
		}
		else if let Some((token, yaml)) = [("-Infinity", "-.inf"), ("Infinity", ".inf"), ("NaN", ".nan")]
			.into_iter()
			.find(|(token, _)| rest.starts_with(token))
		{
			out.push_str(yaml);
			rest = &rest[token.len()..];
			changed = true;
			continue;
		}
		out.push(ch);
		rest = &rest[ch.len_utf8()..];
	}
	(std::borrow::Cow::Owned(out), changed)
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn converts_with_round_trip_and_keeps_floats_exact()
	{
		let (yaml, nonfinite) = convert(r#"{"train_cal": {"f1": 0.8273928099405767, "threshold": 0.45374998450279236}, "x": [1e-07, null, "yes"]}"#).unwrap();
		assert!(!nonfinite);
		assert!(!yaml.starts_with('{'), "{yaml}");
		let v: Value = crate::yaml::from_text(&yaml).unwrap();
		assert_eq!(v["train_cal"]["threshold"].as_f64().unwrap().to_bits(), 0.45374998450279236_f64.to_bits());
		assert_eq!(v["x"][2].as_str(), Some("yes"));
	}

	#[test]
	fn bare_nonfinite_tokens_become_yaml_floats_but_strings_are_untouched()
	{
		let (yaml, nonfinite) = convert(r#"{"a": NaN, "b": -Infinity, "c": "NaN and Infinity", "d": [Infinity]}"#).unwrap();
		assert!(nonfinite);
		let v: Value = crate::yaml::from_text(&yaml).unwrap();
		assert!(v["a"].as_f64().unwrap().is_nan());
		assert_eq!(v["b"].as_f64(), Some(f64::NEG_INFINITY));
		assert_eq!(v["c"].as_str(), Some("NaN and Infinity"));
		assert_eq!(v["d"][0].as_f64(), Some(f64::INFINITY));
	}

	#[test]
	fn escaped_quotes_do_not_end_the_string()
	{
		let (yaml, _) = convert(r#"{"t": "say \"NaN\" now", "n": NaN}"#).unwrap();
		let v: Value = crate::yaml::from_text(&yaml).unwrap();
		assert_eq!(v["t"].as_str(), Some("say \"NaN\" now"));
		assert!(v["n"].as_f64().unwrap().is_nan());
	}
}
