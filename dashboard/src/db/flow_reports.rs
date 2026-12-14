//! CTRL-124: stored report documents (flow_reports) — the standard controller tables, the runs.log feed, per-run stage
//! tables and the catalog, computed by the ONE Python implementation; the dashboard stores and serves them.
//! The `json` column keeps its historical name (like every `_json` column, WNN-13); its content is YAML text
//! (crate::yaml::to_text), and a legacy JSON row still parses (JSON is a YAML subset).

use super::queries::*;
use super::*;

/// The reports of one flow (flow_id Some) or the global ones (flow_id None), optionally of one kind.
/// Flow-level reports first, then per-experiment ones by experiment id.
pub async fn list_flow_reports(pool: &DbPool, flow_id: Option<i64>, kind: Option<&str>) -> Result<Vec<FlowReport>>
{
	let rows = sqlx::query(
		r#"SELECT id, flow_id, experiment_id, kind, json, created_at FROM flow_reports
           WHERE flow_id IS ?1 AND (?2 IS NULL OR kind = ?2)
           ORDER BY experiment_id IS NOT NULL, experiment_id, kind, id"#,
	)
	.bind(flow_id)
	.bind(kind)
	.fetch_all(pool)
	.await?;
	rows.iter().map(row_to_report).collect()
}

fn row_to_report(row: &sqlx::sqlite::SqliteRow) -> Result<FlowReport>
{
	let json: String = row.get("json");
	Ok(FlowReport {
		id: row.get("id"),
		flow_id: row.get("flow_id"),
		experiment_id: row.get("experiment_id"),
		kind: row.get("kind"),
		json: crate::yaml::from_text(&json)?,
		created_at: parse_datetime(row.get("created_at"))?,
	})
}

/// Store one report: the (flow, experiment, kind) slot holds the latest document. An identical document is a no-op
/// (returns changed = false), so a re-import changes nothing. Returns (report id, changed).
pub async fn upsert_flow_report(
	conn: &mut sqlx::SqliteConnection,
	flow_id: Option<i64>,
	experiment_id: Option<i64>,
	report: &ReportSpec,
) -> Result<(i64, bool)>
{
	let json = crate::yaml::to_text(&report.json)?;
	let existing: Option<(i64, String)> = sqlx::query_as(
		"SELECT id, json FROM flow_reports WHERE flow_id IS ? AND experiment_id IS ? AND kind = ? ORDER BY id DESC LIMIT 1",
	)
	.bind(flow_id)
	.bind(experiment_id)
	.bind(&report.kind)
	.fetch_optional(&mut *conn)
	.await?;
	let now = Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string();
	match existing
	{
		Some((id, old)) if old == json => Ok((id, false)),
		Some((id, _)) =>
		{
			sqlx::query("UPDATE flow_reports SET json = ?, created_at = ? WHERE id = ?")
				.bind(&json)
				.bind(&now)
				.bind(id)
				.execute(&mut *conn)
				.await?;
			Ok((id, true))
		}
		None =>
		{
			let id = sqlx::query("INSERT INTO flow_reports (flow_id, experiment_id, kind, json, created_at) VALUES (?, ?, ?, ?, ?)")
				.bind(flow_id)
				.bind(experiment_id)
				.bind(&report.kind)
				.bind(&json)
				.bind(&now)
				.execute(&mut *conn)
				.await?
				.last_insert_rowid();
			Ok((id, true))
		}
	}
}

/// The stored report by id (the POST response)
pub async fn get_flow_report(pool: &DbPool, id: i64) -> Result<Option<FlowReport>>
{
	let row = sqlx::query("SELECT id, flow_id, experiment_id, kind, json, created_at FROM flow_reports WHERE id = ?")
		.bind(id)
		.fetch_optional(pool)
		.await?;
	row.as_ref().map(row_to_report).transpose()
}
