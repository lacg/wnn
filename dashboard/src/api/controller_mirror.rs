//! CTRL-124: stored report documents (GET/POST /api/flows/:id/reports, GET/POST /api/reports for the global ones,
//! e.g. the controller catalog) and the controller history import (POST /api/flows/import).
//! YAML in and out like every other route (WNN-13): `Yaml<T>` bodies; the stored documents are YAML text.

use super::*;

#[derive(Debug, Deserialize)]
pub struct ReportsQuery
{
	pub kind: Option<String>,
}

/// POST body: one report document; experiment_id = a per-run report of this flow
#[derive(Debug, Deserialize)]
pub struct PostReportRequest
{
	pub experiment_id: Option<i64>,
	pub kind: String,
	pub json: crate::yaml::Value,
}

fn server_error(e: anyhow::Error) -> axum::response::Response
{
	(StatusCode::INTERNAL_SERVER_ERROR, Yaml(crate::yaml!({"error": e.to_string()}))).into_response()
}

fn bad_request(msg: String) -> axum::response::Response
{
	(StatusCode::BAD_REQUEST, Yaml(crate::yaml!({"error": msg}))).into_response()
}

pub(crate) async fn list_flow_reports(
	State(state): State<Arc<AppState>>,
	Path(flow_id): Path<i64>,
	Query(query): Query<ReportsQuery>,
) -> impl IntoResponse
{
	match crate::db::queries::list_flow_reports(&state.db, Some(flow_id), query.kind.as_deref()).await
	{
		Ok(reports) => (StatusCode::OK, Yaml(reports)).into_response(),
		Err(e) => server_error(e),
	}
}

pub(crate) async fn list_global_reports(
	State(state): State<Arc<AppState>>,
	Query(query): Query<ReportsQuery>,
) -> impl IntoResponse
{
	match crate::db::queries::list_flow_reports(&state.db, None, query.kind.as_deref()).await
	{
		Ok(reports) => (StatusCode::OK, Yaml(reports)).into_response(),
		Err(e) => server_error(e),
	}
}

pub(crate) async fn post_flow_report(
	State(state): State<Arc<AppState>>,
	Path(flow_id): Path<i64>,
	Yaml(req): Yaml<PostReportRequest>,
) -> impl IntoResponse
{
	match crate::db::queries::get_flow(&state.db, flow_id).await
	{
		Ok(Some(_)) => store_report(&state, Some(flow_id), req).await,
		Ok(None) => (StatusCode::NOT_FOUND, Yaml(crate::yaml!({"error": "Flow not found"}))).into_response(),
		Err(e) => server_error(e),
	}
}

pub(crate) async fn post_global_report(
	State(state): State<Arc<AppState>>,
	Yaml(req): Yaml<PostReportRequest>,
) -> impl IntoResponse
{
	if req.experiment_id.is_some()
	{
		return bad_request("a global report has no experiment_id (post per-run reports to /api/flows/:id/reports)".into());
	}
	store_report(&state, None, req).await
}

async fn store_report(state: &AppState, flow_id: Option<i64>, req: PostReportRequest) -> axum::response::Response
{
	if req.kind.trim().is_empty()
	{
		return bad_request("report kind must not be empty".into());
	}
	let spec = ReportSpec { kind: req.kind, json: req.json };
	let stored = async {
		let mut conn = state.db.acquire().await?;
		let (id, _) = crate::db::queries::upsert_flow_report(&mut conn, flow_id, req.experiment_id, &spec).await?;
		drop(conn);
		crate::db::queries::get_flow_report(&state.db, id).await
	}
	.await;
	match stored
	{
		Ok(Some(report)) => (StatusCode::OK, Yaml(report)).into_response(),
		Ok(None) => server_error(anyhow::anyhow!("report vanished after upsert")),
		Err(e) => server_error(e),
	}
}

pub(crate) async fn import_flow(
	State(state): State<Arc<AppState>>,
	Yaml(req): Yaml<ImportFlowRequest>,
) -> impl IntoResponse
{
	match crate::db::queries::import_flow(&state.db, &req).await
	{
		Ok(outcome) => (StatusCode::OK, Yaml(outcome)).into_response(),
		Err(e) if e.to_string().starts_with("import:") => bad_request(e.to_string()),
		Err(e) => server_error(e),
	}
}

/// True for a flow mirrored by the controller history import (plan §6: never runnable — the live worker would run a
/// queued controller flow down the dead Option-A path)
pub(crate) fn is_imported(flow: &Flow) -> bool
{
	flow.config.params.get("imported").and_then(|v| v.as_bool()).unwrap_or(false)
}

pub(crate) fn refuse_imported() -> axum::response::Response
{
	(
		StatusCode::CONFLICT,
		Yaml(crate::yaml!({"error": "imported controller flow (read-only mirror): it can never be queued, restarted or resumed"})),
	)
		.into_response()
}
