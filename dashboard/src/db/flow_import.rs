//! CTRL-124: POST /api/flows/import — one controller experiment (a runs.log log tag) as a flow with its run rows,
//! gen-line iterations and stored reports, in ONE transaction, idempotent on config.params.import_key.
//!
//! Re-import of unchanged data changes nothing (every UPDATE carries a `WHERE NOT (same values)` guard, so
//! changed_rows counts only real changes and row ids stay stable). Imported flows are terminal and flagged
//! params.imported = true; the API refuses to queue them (the live worker must never run a controller flow, plan §6).

use super::queries::*;
use crate::yaml::Value;
use serde::Serialize;
use super::*;

const TS_FMT: &str = "%Y-%m-%dT%H:%M:%SZ";

/// Import (or refresh) one flow. Errors on a non-terminal status, a missing import_key or a non-imported key clash.
pub async fn import_flow(pool: &DbPool, req: &ImportFlowRequest) -> Result<ImportOutcome>
{
	validate_import(req)?;
	let mut tx = pool.begin().await?;
	let mut out = upsert_imported_flow(&mut tx, req).await?;
	for (idx, exp) in req.experiments.iter().enumerate()
	{
		out.changed_rows += import_experiment(&mut tx, out.flow_id, idx as i32, exp).await?;
		out.iterations += exp.iterations.len();
		out.reports += exp.reports.len();
	}
	out.changed_rows += prune_experiments(&mut tx, out.flow_id, req.experiments.len() as i32).await?;
	for report in &req.reports
	{
		out.changed_rows += upsert_flow_report(&mut tx, Some(out.flow_id), None, report).await?.1 as usize;
	}
	out.experiments = req.experiments.len();
	out.reports += req.reports.len();
	tx.commit().await?;
	Ok(out)
}

fn validate_import(req: &ImportFlowRequest) -> Result<()>
{
	if !matches!(req.status, FlowStatus::Completed | FlowStatus::Failed | FlowStatus::Cancelled)
	{
		anyhow::bail!("import: flow status must be terminal (completed | failed | cancelled), got {:?}", req.status);
	}
	if import_key(req).is_empty()
	{
		anyhow::bail!("import: config.params.import_key (the log tag) is required");
	}
	if let Some(e) = req.experiments.iter().find(|e| matches!(e.status, ExperimentStatus::Queued | ExperimentStatus::Paused))
	{
		anyhow::bail!("import: experiment '{}' has a runnable status {:?}", e.name, e.status);
	}
	Ok(())
}

fn import_key(req: &ImportFlowRequest) -> String
{
	req.config.params.get("import_key").and_then(|v| v.as_str()).unwrap_or("").trim().to_string()
}

/// A timestamp from the importer, normalized to the schema's second-resolution UTC form (None stays None)
fn norm_ts(ts: &Option<String>) -> Result<Option<String>>
{
	ts.as_ref().map(|s| Ok(parse_datetime(s.clone())?.format(TS_FMT).to_string())).transpose()
}

/// Deterministic YAML text (WNN-13: document columns hold YAML): every mapping's keys sorted, so a HashMap's
/// per-process order never shows up as a change and a re-import of the same data writes the same text
fn stable_yaml<T: Serialize>(v: &T) -> Result<String>
{
	Ok(crate::yaml::to_text(&sorted_keys(serde_norway::to_value(v)?))?)
}

fn sorted_keys(value: Value) -> Value
{
	match value
	{
		Value::Mapping(map) =>
		{
			let mut entries: Vec<(Value, Value)> = map.into_iter().map(|(k, v)| (k, sorted_keys(v))).collect();
			entries.sort_by_cached_key(|(k, _)| k.as_str().map(str::to_owned).unwrap_or_else(|| crate::yaml::to_text(k).unwrap_or_default()));
			Value::Mapping(entries.into_iter().collect())
		}
		Value::Sequence(items) => Value::Sequence(items.into_iter().map(sorted_keys).collect()),
		other => other,
	}
}

fn status_str<T: Serialize>(s: &T) -> Result<String>
{
	Ok(crate::yaml::to_value(s).as_str().unwrap_or("").to_string())
}

/// The imported flow carrying this import key. flows.config_json holds YAML (WNN-13), which SQLite's json_extract
/// cannot read, so the candidates (a LIKE prefilter: the key name appears in both YAML and legacy JSON text) are
/// parsed here; same semantics as the old `params.import_key = key AND params.imported = true`.
async fn find_imported_flow(conn: &mut sqlx::SqliteConnection, key: &str) -> Result<Option<i64>>
{
	let rows: Vec<(i64, String)> = sqlx::query_as("SELECT id, config_json FROM flows WHERE config_json LIKE '%import_key%' ORDER BY id")
		.fetch_all(&mut *conn)
		.await?;
	Ok(rows.into_iter().find_map(|(id, text)| {
		let doc: Value = crate::yaml::from_text(&text).ok()?;
		let params = &doc["params"];
		let imported = params.get("imported").and_then(Value::as_bool) == Some(true);
		(imported && params.get("import_key").and_then(Value::as_str).map(str::trim) == Some(key)).then_some(id)
	}))
}

async fn upsert_imported_flow(conn: &mut sqlx::SqliteConnection, req: &ImportFlowRequest) -> Result<ImportOutcome>
{
	let mut cfg = req.config.clone();
	cfg.params.insert("imported".to_string(), Value::Bool(true));
	cfg.params.insert("architecture_type".to_string(), Value::String("controller".to_string()));
	let config_json = stable_yaml(&cfg)?;
	let status = status_str(&req.status)?;
	let created_at = norm_ts(&req.created_at)?.unwrap_or_else(|| Utc::now().format(TS_FMT).to_string());
	let (started, completed) = (norm_ts(&req.started_at)?, norm_ts(&req.completed_at)?);
	let existing = find_imported_flow(conn, &import_key(req)).await?;
	let Some(id) = existing
	else
	{
		let id = sqlx::query(
			"INSERT INTO flows (name, description, config_json, status, created_at, started_at, completed_at, status_message) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
		)
		.bind(&req.name)
		.bind(&req.description)
		.bind(&config_json)
		.bind(&status)
		.bind(&created_at)
		.bind(&started)
		.bind(&completed)
		.bind(&req.status_message)
		.execute(&mut *conn)
		.await?
		.last_insert_rowid();
		return Ok(ImportOutcome { flow_id: id, created: true, changed_rows: 1, ..Default::default() });
	};
	let changed = sqlx::query(
		r#"UPDATE flows SET name = ?1, description = ?2, config_json = ?3, status = ?4, created_at = ?5, started_at = ?6,
               completed_at = ?7, status_message = ?8
           WHERE id = ?9 AND NOT (name IS ?1 AND description IS ?2 AND config_json IS ?3 AND status IS ?4 AND created_at IS ?5
               AND started_at IS ?6 AND completed_at IS ?7 AND status_message IS ?8)"#,
	)
	.bind(&req.name)
	.bind(&req.description)
	.bind(&config_json)
	.bind(&status)
	.bind(&created_at)
	.bind(&started)
	.bind(&completed)
	.bind(&req.status_message)
	.bind(id)
	.execute(&mut *conn)
	.await?
	.rows_affected() as usize;
	Ok(ImportOutcome { flow_id: id, created: false, changed_rows: changed, ..Default::default() })
}

/// One run row + its iterations + its reports; returns the rows changed
async fn import_experiment(
	conn: &mut sqlx::SqliteConnection,
	flow_id: i64,
	order: i32,
	exp: &ImportExperiment,
) -> Result<usize>
{
	let (exp_id, mut changed) = upsert_imported_experiment(conn, flow_id, order, exp).await?;
	changed += upsert_iterations(conn, exp_id, &exp.iterations).await?;
	for report in &exp.reports
	{
		changed += upsert_flow_report(conn, Some(flow_id), Some(exp_id), report).await?.1 as usize;
	}
	Ok(changed)
}

/// The column values of one imported experiment row, in bind order ?1..?12
struct ExperimentRow
{
	name: String,
	status: String,
	phase_type: String,
	iterations: i32,
	best_accuracy: Option<f64>,
	started_at: Option<String>,
	ended_at: Option<String>,
	status_message: Option<String>,
	params_json: String,
	extra_json: Option<String>,
	created_at: String,
}

impl ExperimentRow
{
	fn from_import(exp: &ImportExperiment) -> Result<Self>
	{
		let started_at = norm_ts(&exp.started_at)?;
		Ok(Self {
			name: exp.name.clone(),
			status: status_str(&exp.status)?,
			phase_type: exp.experiment_type.phase_type_for("connections"),
			iterations: exp.iterations.len() as i32,
			best_accuracy: exp.best_accuracy,
			created_at: started_at.clone().unwrap_or_else(|| "1970-01-01T00:00:00Z".to_string()),
			started_at,
			ended_at: norm_ts(&exp.ended_at)?,
			status_message: exp.status_message.clone(),
			params_json: stable_yaml(&exp.params)?,
			extra_json: exp.extra_metrics.as_ref().map(stable_yaml).transpose()?,
		})
	}
}

const EXP_COLS: &str = "name = ?1, status = ?2, phase_type = ?3, max_iterations = ?4, current_iteration = ?4, \
	best_accuracy = ?5, started_at = ?6, ended_at = ?7, status_message = ?8, params_json = ?9, extra_metrics_json = ?10, \
	created_at = ?11, architecture_type = 'controller'";
const EXP_SAME: &str = "name IS ?1 AND status IS ?2 AND phase_type IS ?3 AND max_iterations IS ?4 AND current_iteration IS ?4 \
	AND best_accuracy IS ?5 AND started_at IS ?6 AND ended_at IS ?7 AND status_message IS ?8 AND params_json IS ?9 \
	AND extra_metrics_json IS ?10 AND created_at IS ?11 AND architecture_type IS 'controller'";

async fn upsert_imported_experiment(
	conn: &mut sqlx::SqliteConnection,
	flow_id: i64,
	order: i32,
	exp: &ImportExperiment,
) -> Result<(i64, usize)>
{
	let row = ExperimentRow::from_import(exp)?;
	let existing: Option<i64> = sqlx::query_scalar("SELECT id FROM experiments WHERE flow_id = ? AND sequence_order = ?")
		.bind(flow_id)
		.bind(order)
		.fetch_optional(&mut *conn)
		.await?;
	let id = match existing
	{
		Some(id) => id,
		None => sqlx::query("INSERT INTO experiments (name, flow_id, sequence_order) VALUES ('', ?, ?)")
			.bind(flow_id)
			.bind(order)
			.execute(&mut *conn)
			.await?
			.last_insert_rowid(),
	};
	let sql = format!("UPDATE experiments SET {EXP_COLS} WHERE id = ?12 AND NOT ({EXP_SAME})");
	let changed = sqlx::query(&sql)
		.bind(&row.name)
		.bind(&row.status)
		.bind(&row.phase_type)
		.bind(row.iterations)
		.bind(row.best_accuracy)
		.bind(&row.started_at)
		.bind(&row.ended_at)
		.bind(&row.status_message)
		.bind(&row.params_json)
		.bind(&row.extra_json)
		.bind(&row.created_at)
		.bind(id)
		.execute(&mut *conn)
		.await?
		.rows_affected() as usize;
	Ok((id, changed))
}

/// Upsert the gen rows (keyed by iteration_num) and drop any beyond the new count; returns rows changed
async fn upsert_iterations(conn: &mut sqlx::SqliteConnection, exp_id: i64, iterations: &[ImportIteration]) -> Result<usize>
{
	let mut changed = 0;
	for it in iterations
	{
		let created_at = norm_ts(&it.created_at)?.unwrap_or_else(|| "1970-01-01T00:00:00Z".to_string());
		changed += sqlx::query(
			r#"INSERT INTO iterations (experiment_id, iteration_num, best_ce, best_accuracy, avg_accuracy, mean_attitude_error_deg,
                   patience_counter, patience_max, elapsed_secs, stage, created_at)
               VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
               ON CONFLICT(experiment_id, iteration_num) DO UPDATE SET best_ce = ?3, best_accuracy = ?4, avg_accuracy = ?5,
                   mean_attitude_error_deg = ?6, patience_counter = ?7, patience_max = ?8, elapsed_secs = ?9, stage = ?10, created_at = ?11
               WHERE NOT (best_ce IS ?3 AND best_accuracy IS ?4 AND avg_accuracy IS ?5 AND mean_attitude_error_deg IS ?6
                   AND patience_counter IS ?7 AND patience_max IS ?8 AND elapsed_secs IS ?9 AND stage IS ?10 AND created_at IS ?11)"#,
		)
		.bind(exp_id)
		.bind(it.iteration_num)
		.bind(it.best_ce)
		.bind(it.best_accuracy)
		.bind(it.avg_accuracy)
		.bind(it.mean_attitude_error_deg)
		.bind(it.patience_counter)
		.bind(it.patience_max)
		.bind(it.elapsed_secs)
		.bind(&it.stage)
		.bind(&created_at)
		.execute(&mut *conn)
		.await?
		.rows_affected() as usize;
	}
	let keep: Vec<i32> = iterations.iter().map(|i| i.iteration_num).collect();
	let max = keep.iter().copied().max().unwrap_or(0);
	changed += sqlx::query("DELETE FROM iterations WHERE experiment_id = ? AND iteration_num > ?")
		.bind(exp_id)
		.bind(max)
		.execute(&mut *conn)
		.await?
		.rows_affected() as usize;
	Ok(changed)
}

/// Drop run rows past the new run count (with their iterations and reports); returns rows deleted
async fn prune_experiments(conn: &mut sqlx::SqliteConnection, flow_id: i64, count: i32) -> Result<usize>
{
	let stale: Vec<i64> = sqlx::query_scalar("SELECT id FROM experiments WHERE flow_id = ? AND sequence_order >= ?")
		.bind(flow_id)
		.bind(count)
		.fetch_all(&mut *conn)
		.await?;
	for id in &stale
	{
		for table in ["iterations", "flow_reports"]
		{
			sqlx::query(&format!("DELETE FROM {table} WHERE experiment_id = ?"))
				.bind(id)
				.execute(&mut *conn)
				.await?;
		}
		sqlx::query("DELETE FROM experiments WHERE id = ?")
			.bind(id)
			.execute(&mut *conn)
			.await?;
	}
	Ok(stale.len())
}

#[cfg(test)]
mod import_tests
{
	//! CTRL-124: the import is idempotent (a re-import changes nothing, ids stable), refreshes in place, prunes,
	//! refuses runnable statuses, and imported flows are filtered by architecture.
	use super::*;

	async fn test_pool(tag: &str) -> DbPool
	{
		let path = std::env::temp_dir().join(format!("wnn_import_{}_{}.db", tag, std::process::id()));
		let _ = std::fs::remove_file(&path);
		crate::db::init_db(&format!("sqlite://{}?mode=rwc", path.display())).await.expect("init_db")
	}

	/// One run in the import body, as the YAML the Python importer sends
	fn experiment(i: usize, stable: f64) -> String
	{
		let s = i + 1;
		format!(
			r#"- name: trpl2h5 s{s}
  experiment_type: controller_run
  status: completed
  started_at: "2026-12-05T05:24:38Z"
  ended_at: "2026-12-05T08:10:00Z"
  status_message: END rc=0
  params: {{tag: C-S2-x_full_s{s}, seed: {s}, arm: trpl2h5}}
  extra_metrics: {{stable: {stable:?}, err: 3.44, stable_fail: 3, n_eps: 3500}}
  best_accuracy: {stable:?}
  iterations:
  - {{iteration_num: 1, best_ce: 0.0, best_accuracy: 71.2, mean_attitude_error_deg: 3.78, stage: NEURONS,
     patience_counter: 0.0, patience_max: 3, elapsed_secs: 235.1, created_at: "2026-12-05T05:30:00Z"}}
  - {{iteration_num: 2, best_ce: -0.67, best_accuracy: 71.4, mean_attitude_error_deg: 3.69, stage: MEMORY,
     patience_counter: 1.0, patience_max: 2, elapsed_secs: 240.0, created_at: "2026-12-05T05:34:00Z"}}
  reports:
  - kind: stage_table
    json: {{rows: [], headline: "NEURONS#1"}}
"#
		)
	}

	/// The POST /api/flows/import body (YAML, WNN-13)
	fn request(stable: f64, runs: usize) -> ImportFlowRequest
	{
		let experiments: String = (0..runs).map(|i| experiment(i, stable)).collect();
		let experiments = if experiments.is_empty() { "experiments: []\n".to_string() } else { format!("experiments:\n{experiments}") };
		let text = format!(
			r#"name: CTRL-116 (C116Q)
description: imported
config:
  template: null
  params: {{import_key: C116Q, log_tag: C116Q, story: CTRL-116}}
status: completed
created_at: "2026-12-05T05:24:38Z"
started_at: "2026-12-05T05:24:38Z"
completed_at: "2026-12-05T15:04:56Z"
status_message: DONE
{experiments}reports:
- kind: runs_log
  json:
    lines:
    - {{ts: "2026-12-05T05:24:38Z", text: C116Q armed}}
"#
		);
		crate::yaml::from_text(&text).unwrap()
	}

	async fn snapshot(pool: &DbPool) -> Vec<String>
	{
		let mut out = Vec::new();
		for sql in [
			"SELECT id || '|' || config_json || '|' || status || '|' || COALESCE(completed_at, '') FROM flows ORDER BY id",
			"SELECT id || '|' || name || '|' || status || '|' || params_json || '|' || extra_metrics_json FROM experiments ORDER BY id",
			"SELECT id || '|' || iteration_num || '|' || best_ce || '|' || stage || '|' || created_at FROM iterations ORDER BY id",
			"SELECT id || '|' || kind || '|' || json || '|' || created_at FROM flow_reports ORDER BY id",
		]
		{
			let rows: Vec<String> = sqlx::query_scalar(sql).fetch_all(pool).await.unwrap();
			out.extend(rows);
		}
		out
	}

	#[tokio::test]
	async fn reimport_changes_nothing_and_refresh_updates_in_place()
	{
		let pool = test_pool("idem").await;
		let first = import_flow(&pool, &request(99.9, 3)).await.unwrap();
		assert!(first.created && first.experiments == 3 && first.iterations == 6 && first.reports == 4);
		let before = snapshot(&pool).await;
		// WNN-13: every stored document is YAML text, never JSON
		for sql in ["SELECT config_json FROM flows", "SELECT params_json FROM experiments", "SELECT extra_metrics_json FROM experiments", "SELECT json FROM flow_reports"]
		{
			let docs: Vec<String> = sqlx::query_scalar(sql).fetch_all(&pool).await.unwrap();
			assert!(docs.iter().all(|d| !d.trim_start().starts_with('{') && !d.trim_start().starts_with('[')), "{sql}: {docs:?}");
		}
		let again = import_flow(&pool, &request(99.9, 3)).await.unwrap();
		assert_eq!((again.flow_id, again.created, again.changed_rows), (first.flow_id, false, 0));
		assert_eq!(snapshot(&pool).await, before);
		// a refresh with one changed metric and one run fewer updates in place and prunes
		let refresh = import_flow(&pool, &request(99.8, 2)).await.unwrap();
		assert_eq!(refresh.flow_id, first.flow_id);
		let n: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM experiments").fetch_one(&pool).await.unwrap();
		assert_eq!(n, 2);
		let flow = get_flow(&pool, first.flow_id).await.unwrap().unwrap();
		assert_eq!(flow.config.params.get("imported"), Some(&Value::Bool(true)));
		assert_eq!(flow.config.params.get("architecture_type"), Some(&Value::String("controller".into())));
		let exps = list_flow_experiments(&pool, first.flow_id).await.unwrap();
		assert_eq!(exps[0].extra_metrics.as_ref().unwrap()["stable"].as_f64(), Some(99.8));
		let its = get_recent_iterations(&pool, exps[0].id, 100).await.unwrap();
		assert_eq!(its.iter().map(|i| i.stage.clone().unwrap()).collect::<Vec<_>>(), vec!["NEURONS", "MEMORY"]);
		let reports = list_flow_reports(&pool, Some(first.flow_id), None).await.unwrap();
		assert_eq!(reports[0].kind, "runs_log");
		assert_eq!(reports.len(), 3);
	}

	/// A queue still flying is stored terminal without a completed time; its end sets it, in the same row
	#[tokio::test]
	async fn completed_time_is_cleared_while_flying_and_set_at_the_end()
	{
		let pool = test_pool("completed").await;
		let ended = request(99.9, 1);
		let mut flying = request(99.9, 1);
		flying.completed_at = None;
		let id = import_flow(&pool, &ended).await.unwrap().flow_id;
		for (req, changed) in [(&flying, 1), (&flying, 0), (&ended, 1)]
		{
			let out = import_flow(&pool, req).await.unwrap();
			assert_eq!((out.flow_id, out.changed_rows), (id, changed));
			let flow = get_flow(&pool, id).await.unwrap().unwrap();
			assert_eq!(flow.completed_at.is_some(), req.completed_at.is_some());
			assert_eq!(flow.status, FlowStatus::Completed);
		}
	}

	#[tokio::test]
	async fn runnable_status_is_refused_and_architecture_filters()
	{
		let pool = test_pool("guard").await;
		let mut req = request(99.9, 1);
		req.status = FlowStatus::Queued;
		assert!(import_flow(&pool, &req).await.unwrap_err().to_string().starts_with("import:"));
		req.status = FlowStatus::Completed;
		req.config.params.remove("import_key");
		assert!(import_flow(&pool, &req).await.is_err());
		import_flow(&pool, &request(99.9, 1)).await.unwrap();
		sqlx::query("INSERT INTO flows (name, config_json) VALUES ('ids', 'params:\n  architecture_type: ids\n')")
			.execute(&pool)
			.await
			.unwrap();
		let ctrl = list_flows(&pool, None, Some("controller"), 50, 0).await.unwrap();
		let ids = list_flows(&pool, None, Some("ids"), 50, 0).await.unwrap();
		let all = list_flows(&pool, None, None, 50, 0).await.unwrap();
		assert_eq!((ctrl.len(), ids.len(), all.len()), (1, 1, 2));
		assert_eq!(ctrl[0].name, "CTRL-116 (C116Q)");
	}
}
