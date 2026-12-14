//! HTTP API routes for the dashboard
//!
//! Unified API (no V1/V2 distinction) - database as source of truth

use axum::{
	Router,
	extract::{DefaultBodyLimit, Path, Query, State, WebSocketUpgrade},
	http::StatusCode,
	response::IntoResponse,
	routing::{get, patch, post},
};
use serde::Deserialize;
use std::sync::Arc;
use tokio::sync::broadcast;

use tokio::sync::RwLock;

use crate::db::DbPool;
use crate::yaml::Yaml;
use crate::models::*;

mod best_genomes;
mod checkpoint_dir_name;
mod checkpoints;
mod controller_mirror;
mod experiments;
mod flow_lifecycle;
mod flows;
mod gating;
mod live_progress;
mod snapshot;
mod watch;
mod ws;

use best_genomes::*;
use checkpoints::*;
use controller_mirror::*;
use experiments::*;
use flow_lifecycle::*;
use flows::*;
use gating::*;
use live_progress::*;
use snapshot::*;
use watch::*;
use ws::*;

pub use ws::start_snapshot_poller;

/// In-memory live progress entry (no DB persistence).
pub(crate) struct LiveProgressEntry
{
	data: crate::yaml::Value,
	updated_at: std::time::Instant,
}

pub struct AppState
{
	pub db: DbPool,
	pub ws_tx: broadcast::Sender<WsMessage>,
	pub current_log_path: RwLock<Option<String>>,
	pub live_progress: std::sync::Mutex<std::collections::HashMap<i64, LiveProgressEntry>>,
}

/// Request-body cap for every JSON route (axum's implicit default is 2 MiB).
///
/// The binding payload is the worker's `POST /api/best-genomes`: one entry per
/// threshold decode mode (10 today), and EACH entry repeats the genome's full
/// `connections_json` (comma-joined input-bit indices). Measured 29/11/2026:
/// - flow 7639 (unswr, 975 neurons x 80 bits = 78,000 connections) -> 312 KB per
///   entry x 10 modes = ~3.0 MiB -> 413 under the 2 MiB default;
/// - largest genome in the DB (5000 neurons; biggest stored connections_json
///   492 KB) -> ~4.8 MiB;
/// - realistic 46M worst case (a winner config transferred to the 46M dataset,
///   up to 5000 neurons x 100 bits = 500k connections x ~6 chars) -> ~3 MB per
///   entry x 10 modes = ~30 MiB.
/// 64 MiB is ~2x that worst case. The dashboard is a local, single-worker
/// service, so the larger cap costs nothing in practice.
const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;

pub fn routes(state: Arc<AppState>) -> Router
{
	Router::new()
		// Experiments
		.route(
			"/api/experiments",
			get(list_experiments).post(create_experiment),
		)
		.route("/api/experiments/current", get(get_current_experiment))
		.route(
			"/api/experiments/:id",
			get(get_experiment)
				.patch(update_experiment)
				.delete(delete_experiment),
		)
		.route(
			"/api/experiments/:id/iterations",
			get(get_experiment_iterations),
		)
		.route(
			"/api/experiments/:id/summaries",
			get(get_test_summaries).post(create_test_summary),
		)
		// Gating runs
		.route(
			"/api/experiments/:id/gating",
			get(list_gating_runs).post(create_gating_run),
		)
		.route(
			"/api/experiments/:id/gating/:gating_id",
			get(get_gating_run).patch(update_gating_run),
		)
		.route("/api/gating/pending", get(list_pending_gating_runs))
		// Iterations
		.route("/api/iterations/:id/genomes", get(get_iteration_genomes))
		// Snapshot
		.route("/api/snapshot", get(get_snapshot))
		// Flows
		.route("/api/flows", get(list_flows).post(create_flow))
		// CTRL-124: controller experiments mirror (history import, stored report documents)
		.route("/api/flows/import", post(import_flow))
		.route(
			"/api/flows/:id/reports",
			get(list_flow_reports).post(post_flow_report),
		)
		.route(
			"/api/reports",
			get(list_global_reports).post(post_global_report),
		)
		.route(
			"/api/flows/:id",
			get(get_flow).patch(update_flow).delete(delete_flow),
		)
		.route(
			"/api/flows/:id/experiments",
			get(list_flow_experiments).post(add_experiment_to_flow),
		)
		.route(
			"/api/flows/:id/experiments/link",
			post(link_experiment_to_flow),
		)
		.route(
			"/api/flows/:id/experiments/reorder",
			axum::routing::put(reorder_flow_experiments),
		)
		.route("/api/flows/:id/stop", post(stop_flow))
		.route("/api/flows/:id/restart", post(restart_flow))
		.route("/api/flows/:id/pause", post(pause_flow))
		.route("/api/flows/:id/resume", post(resume_flow))
		.route("/api/flows/:id/pid", patch(update_flow_pid))
		.route("/api/flows/:id/heartbeat", post(update_flow_heartbeat))
		.route("/api/flows/:id/test-summaries", get(get_flow_test_summaries))
		.route(
			"/api/flows/:id/combined-test-summaries",
			get(get_combined_test_summaries).post(create_combined_test_summary),
		)
		.route("/api/flows/:id/run-gating", post(run_flow_gating))
		// Tests
		.route("/api/test-summaries/check", get(check_cached_test_summary))
		// Checkpoints
		.route(
			"/api/checkpoints",
			get(list_checkpoints).post(create_checkpoint),
		)
		.route(
			"/api/checkpoints/:id",
			get(get_checkpoint).delete(delete_checkpoint),
		)
		.route("/api/checkpoints/:id/download", get(download_checkpoint))
		.route("/api/checkpoints/:id/export-hf", post(export_checkpoint_hf))
		// Best Genomes (Leaderboard)
		.route(
			"/api/best-genomes",
			get(list_best_genomes).post(submit_best_genomes),
		)
		.route(
			"/api/best-genomes/recalculate",
			post(recalculate_best_genomes),
		)
		.route(
			"/api/best-genomes/:id",
			get(get_best_genome).delete(delete_best_genome),
		)
		.route("/api/best-genomes/:id/download", get(download_best_genome))
		.route(
			"/api/best-genomes/:id/export-hf",
			post(export_best_genome_hf),
		)
		// Live progress (in-memory, no DB)
		.route(
			"/api/experiments/:id/live-progress",
			get(get_live_progress)
				.post(post_live_progress)
				.delete(clear_live_progress),
		)
		// Worker log watching
		.route("/api/watch", post(set_watch_log).get(get_watch_log))
		// WebSocket (database polling)
		.route("/ws", get(websocket_handler))
		.layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
		.with_state(state)
}
