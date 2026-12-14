//! Schema migrations for legacy databases (split from db/mod.rs).

use super::*;

/// Terminology migration (11/11/2026, docs/terminology_train_val_test.md): the
/// per-genome held-out summaries are TEST-partition numbers, so the tables are
/// named for what they hold. Renames validation_summaries -> test_summaries
/// (column validation_point -> test_point) and combined_validations ->
/// combined_test_summaries. Idempotent: a no-op once renamed or on a fresh DB.
pub(crate) async fn rename_legacy_test_tables(pool: &DbPool) -> Result<()>
{
	for (old, new) in [
		("validation_summaries", "test_summaries"),
		("combined_validations", "combined_test_summaries"),
	]
	{
		if !table_exists(pool, old).await? || table_exists(pool, new).await?
		{
			continue;
		}
		sqlx::query(&format!("ALTER TABLE {old} RENAME TO {new}"))
			.execute(pool)
			.await?;
	}
	if table_exists(pool, "test_summaries").await?
	{
		// Errors only when the column is already renamed
		let _ = sqlx::query("ALTER TABLE test_summaries RENAME COLUMN validation_point TO test_point")
			.execute(pool)
			.await;
	}
	// The schema recreates these under the new names
	for index in [
		"idx_validation_summaries_experiment",
		"idx_validation_summaries_genome",
		"idx_validation_summaries_flow",
		"idx_combined_validations_flow",
	]
	{
		sqlx::query(&format!("DROP INDEX IF EXISTS {index}"))
			.execute(pool)
			.await?;
	}
	Ok(())
}

async fn table_exists(pool: &DbPool, name: &str) -> Result<bool>
{
	let row: Option<(String,)> =
		sqlx::query_as("SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?")
			.bind(name)
			.fetch_optional(pool)
			.await?;
	Ok(row.is_some())
}

/// Run migrations for schema changes (legacy databases only)
pub(crate) async fn run_migrations(pool: &DbPool) -> Result<()>
{
	// Index for the WS snapshot hot path: recent iterations per experiment
	// ordered by created_at (P4 — the existing indexes cover iteration_num only)
	let _ = sqlx::query(
        "CREATE INDEX IF NOT EXISTS idx_iterations_exp_created ON iterations(experiment_id, created_at DESC)"
    )
        .execute(pool)
        .await;

	// Migration: Add pid to flows for stop/restart functionality
	let _ = sqlx::query("ALTER TABLE flows ADD COLUMN pid INTEGER")
		.execute(pool)
		.await;

	// Migration: Add last_heartbeat to flows (stale-flow detection). The live
	// DB gained this column out-of-band; without this migration a FRESH
	// database 500s on every flow SELECT (they all include the column).
	let _ = sqlx::query("ALTER TABLE flows ADD COLUMN last_heartbeat TEXT")
		.execute(pool)
		.await;

	// Migration: Add additional columns to iterations
	let _ = sqlx::query("ALTER TABLE iterations ADD COLUMN baseline_ce REAL")
		.execute(pool)
		.await;
	let _ = sqlx::query("ALTER TABLE iterations ADD COLUMN delta_baseline REAL")
		.execute(pool)
		.await;
	let _ = sqlx::query("ALTER TABLE iterations ADD COLUMN delta_previous REAL")
		.execute(pool)
		.await;
	let _ = sqlx::query("ALTER TABLE iterations ADD COLUMN patience_counter INTEGER")
		.execute(pool)
		.await;
	let _ = sqlx::query("ALTER TABLE iterations ADD COLUMN patience_max INTEGER")
		.execute(pool)
		.await;
	let _ = sqlx::query("ALTER TABLE iterations ADD COLUMN candidates_total INTEGER")
		.execute(pool)
		.await;

	// Migration: Add gating columns to experiments for UI-driven gating analysis
	let _ = sqlx::query("ALTER TABLE experiments ADD COLUMN gating_status TEXT")
		.execute(pool)
		.await;
	let _ = sqlx::query("ALTER TABLE experiments ADD COLUMN gating_results TEXT")
		.execute(pool)
		.await;

	// Migration: Add genome_stats_json to checkpoints for per-tier statistics
	let _ = sqlx::query("ALTER TABLE checkpoints ADD COLUMN genome_stats_json TEXT")
		.execute(pool)
		.await;

	// Migration: Add architecture_type to experiments (tiered | bitwise)
	let _ = sqlx::query("ALTER TABLE experiments ADD COLUMN architecture_type TEXT DEFAULT 'tiered'")
		.execute(pool)
		.await;

	// Migration: Add status_message to experiments for real-time progress tracking
	let _ = sqlx::query("ALTER TABLE experiments ADD COLUMN status_message TEXT")
		.execute(pool)
		.await;

	// Migration: Add status_message to flows for real-time flow progress tracking
	let _ = sqlx::query("ALTER TABLE flows ADD COLUMN status_message TEXT")
		.execute(pool)
		.await;

	// Migration: Add bitwise-specific fields to genomes
	let _ = sqlx::query("ALTER TABLE genomes ADD COLUMN architecture_type TEXT DEFAULT 'tiered'")
		.execute(pool)
		.await;
	let _ = sqlx::query("ALTER TABLE genomes ADD COLUMN connections_json TEXT")
		.execute(pool)
		.await;
	// Migration: real sparse footprint primitive (docs/sparse_footprint_fix.md).
	// NULL until measured at eval-time / backfilled; total_memory_bytes is the
	// deprecated dense 2^bits fiction (caps at i64::MAX for high-bit genomes).
	let _ = sqlx::query("ALTER TABLE genomes ADD COLUMN materialized_cells INTEGER")
		.execute(pool)
		.await;
	let _ = sqlx::query("ALTER TABLE genomes ADD COLUMN hf_config_json TEXT")
		.execute(pool)
		.await;
	let _ = sqlx::query("ALTER TABLE genomes ADD COLUMN hf_export_path TEXT")
		.execute(pool)
		.await;

	// Migration: Create combined_test_summaries table for multi-stage end-to-end metrics
	let _ = sqlx::query(
		r#"CREATE TABLE IF NOT EXISTS combined_test_summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            flow_id INTEGER NOT NULL REFERENCES flows(id),
            genome_type TEXT NOT NULL,
            combined_ce REAL NOT NULL,
            combined_accuracy REAL NOT NULL,
            per_stage_ce_json TEXT,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            UNIQUE(flow_id, genome_type)
        )"#,
	)
	.execute(pool)
	.await;

	// Migration: Add per_stage_acc_json to combined_test_summaries
	let _ = sqlx::query("ALTER TABLE combined_test_summaries ADD COLUMN per_stage_acc_json TEXT")
		.execute(pool)
		.await;

	// Migration: Add params_json to experiments for per-experiment params (lambda_sweep etc.)
	let _ = sqlx::query("ALTER TABLE experiments ADD COLUMN params_json TEXT")
		.execute(pool)
		.await;

	// Migration: Add unigram_lambda to combined_test_summaries
	let _ = sqlx::query("ALTER TABLE combined_test_summaries ADD COLUMN unigram_lambda REAL")
		.execute(pool)
		.await;

	// Migration: Add extra_metrics_json to experiments (IDS metrics: F1, FPR, confusion matrix)
	let _ = sqlx::query("ALTER TABLE experiments ADD COLUMN extra_metrics_json TEXT")
		.execute(pool)
		.await;

	// Migration: Add IDS metrics to iterations (per-iteration F1 and FPR tracking)
	let _ = sqlx::query("ALTER TABLE iterations ADD COLUMN best_f1 REAL")
		.execute(pool)
		.await;
	let _ = sqlx::query("ALTER TABLE iterations ADD COLUMN best_fpr REAL")
		.execute(pool)
		.await;
	// Migration: per-iteration controller attitude error (degrees); NULL for IDS/LM
	let _ = sqlx::query("ALTER TABLE iterations ADD COLUMN mean_attitude_error_deg REAL")
		.execute(pool)
		.await;

	// Migration: pause-request flag on flows (set by API, polled by worker between gens)
	// Worker sees `pause_requested=1` at the end of a GA generation, saves checkpoint,
	// sets flow.status='paused', and moves on to the next queued flow.
	let _ = sqlx::query("ALTER TABLE flows ADD COLUMN pause_requested INTEGER NOT NULL DEFAULT 0")
		.execute(pool)
		.await;

	// Migration: Add IDS metrics to test_summaries (F1-macro and FPR)
	let _ = sqlx::query("ALTER TABLE test_summaries ADD COLUMN f1_macro REAL")
		.execute(pool)
		.await;
	let _ = sqlx::query("ALTER TABLE test_summaries ADD COLUMN fpr REAL")
		.execute(pool)
		.await;

	// Migration: Add three-threshold metadata to test_summaries (JSON)
	let _ = sqlx::query("ALTER TABLE test_summaries ADD COLUMN threshold_metadata TEXT")
		.execute(pool)
		.await;

	// Migration (10/10/2026, PAPER-CRITICAL): test-cache scope stamps.
	// cache_key = the worker's full test scope key (test_cache_key.py),
	// worker_abi = the accelerator ABI (trainer version) that produced the row.
	// Legacy rows keep NULL in both and are therefore NEVER served from cache.
	let _ = sqlx::query("ALTER TABLE test_summaries ADD COLUMN cache_key TEXT")
		.execute(pool)
		.await;
	let _ = sqlx::query("ALTER TABLE test_summaries ADD COLUMN worker_abi INTEGER")
		.execute(pool)
		.await;

	// Migration (12/10/2026, IDS-37 stage 3): the tested genome's footprint,
	// LOGICAL and PHYSICAL — always both. Physical < logical when the
	// multiplicity layer trained duplicate neurons once. NULL on older rows.
	for column in ["logical_neurons", "physical_neurons", "logical_cells", "physical_cells"]
	{
		let _ = sqlx::query(&format!("ALTER TABLE test_summaries ADD COLUMN {column} INTEGER"))
			.execute(pool)
			.await;
	}

	// Migration: Add IDS metrics to genome_evaluations (per-genome F1-macro and FPR)
	let _ = sqlx::query("ALTER TABLE genome_evaluations ADD COLUMN f1_macro REAL")
		.execute(pool)
		.await;
	let _ = sqlx::query("ALTER TABLE genome_evaluations ADD COLUMN fpr REAL")
		.execute(pool)
		.await;

	// Migration: Add genome_hash (connection-inclusive) to genomes for leaderboard identity
	let _ = sqlx::query("ALTER TABLE genomes ADD COLUMN genome_hash TEXT")
		.execute(pool)
		.await;

	// Migration: Create best_genomes table for leaderboard
	let _ = sqlx::query(
		r#"CREATE TABLE IF NOT EXISTS best_genomes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_type TEXT NOT NULL,
            stage TEXT NOT NULL,
            metric TEXT NOT NULL,
            genome_id INTEGER NOT NULL REFERENCES genomes(id),
            genome_hash TEXT NOT NULL,
            rank INTEGER,
            ce REAL NOT NULL,
            accuracy REAL NOT NULL,
            f1_macro REAL,
            fpr REAL,
            flow_id INTEGER,
            experiment_id INTEGER,
            hf_repo_id TEXT,
            hf_exported_at TEXT,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            UNIQUE(task_type, stage, metric, genome_hash)
        )"#,
	)
	.execute(pool)
	.await;

	let _ = sqlx::query(
        "CREATE INDEX IF NOT EXISTS idx_best_genomes_ranking ON best_genomes(task_type, stage, metric, rank)"
    )
    .execute(pool)
    .await;

	controller_migrations(pool).await
}

/// CTRL-124 (controller experiments in the dashboard, P1): the controller GA stage of each iteration, and
/// flow_reports — stored YAML documents (WNN-13; the column keeps the name `json`) (standard tables, runs.log feed, per-run stage tables, the catalog) computed by
/// the ONE Python implementation (wnn.control_bench.tables); flow_id / experiment_id NULL = a global report (catalog).
/// Additive only: an older binary ignores both.
async fn controller_migrations(pool: &DbPool) -> Result<()>
{
	let _ = sqlx::query("ALTER TABLE iterations ADD COLUMN stage TEXT")
		.execute(pool)
		.await;
	sqlx::query(
		r#"CREATE TABLE IF NOT EXISTS flow_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            flow_id INTEGER REFERENCES flows(id),
            experiment_id INTEGER REFERENCES experiments(id),
            kind TEXT NOT NULL,
            json TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
        )"#,
	)
	.execute(pool)
	.await?;
	sqlx::query("CREATE INDEX IF NOT EXISTS idx_flow_reports_flow ON flow_reports(flow_id, experiment_id, kind)")
		.execute(pool)
		.await?;
	Ok(())
}

#[cfg(test)]
mod rename_tests
{
	//! The terminology rename must carry every legacy row across and be a
	//! no-op on a database that is already renamed.
	use super::*;

	/// The current schema under its pre-rename names, plus one row per table.
	fn legacy_sql() -> String
	{
		let schema = crate::db::schema::SCHEMA
			.replace("combined_test_summaries", "combined_validations")
			.replace("test_summaries", "validation_summaries")
			.replace("test_point", "validation_point");
		format!(
			"{schema}
			INSERT INTO flows (name) VALUES ('f');
			INSERT INTO experiments (flow_id, name) VALUES (1, 'e');
			INSERT INTO validation_summaries (flow_id, experiment_id, validation_point, genome_type, genome_hash, ce, accuracy)
				VALUES (1, 1, 'final', 'best_f1', 'g1', 0.25, 0.75);
			INSERT INTO combined_validations (flow_id, genome_type, combined_ce, combined_accuracy) VALUES (1, 'best_ce', 0.5, 0.5);"
		)
	}

	async fn count(pool: &DbPool, table: &str) -> i64
	{
		let row: (i64,) = sqlx::query_as(&format!("SELECT COUNT(*) FROM {table}")).fetch_one(pool).await.unwrap();
		row.0
	}

	#[tokio::test]
	async fn legacy_tables_are_renamed_with_their_rows()
	{
		let path = std::env::temp_dir().join(format!("wnn_rename_{}.db", std::process::id()));
		let _ = std::fs::remove_file(&path);
		let url = format!("sqlite://{}?mode=rwc", path.display());
		{
			let legacy = sqlx::sqlite::SqlitePoolOptions::new().connect(&url).await.unwrap();
			sqlx::query(&legacy_sql()).execute(&legacy).await.unwrap();
			legacy.close().await;
		}
		// Twice: the second init must find nothing left to rename
		for _ in 0..2
		{
			let pool = crate::db::init_db(&url).await.expect("init_db");
			assert!(!table_exists(&pool, "validation_summaries").await.unwrap());
			assert!(!table_exists(&pool, "combined_validations").await.unwrap());
			assert_eq!(count(&pool, "test_summaries").await, 1);
			assert_eq!(count(&pool, "combined_test_summaries").await, 1);
			let row: (String, f64) =
				sqlx::query_as("SELECT test_point, ce FROM test_summaries WHERE genome_hash = 'g1'")
					.fetch_one(&pool)
					.await
					.unwrap();
			assert_eq!(row, ("final".to_string(), 0.25));
			pool.close().await;
		}
		let _ = std::fs::remove_file(&path);
	}
}
