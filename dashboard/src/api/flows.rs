//! Flow CRUD and experiment-linking handlers (split from api/mod.rs).

use super::*;

// =============================================================================
// Flow handlers
// =============================================================================

#[derive(Debug, Deserialize)]
pub struct ListFlowsQuery
{
	pub status: Option<String>,
	pub limit: Option<i32>,
	pub offset: Option<i32>,
}

pub(crate) async fn list_flows(
	State(state): State<Arc<AppState>>,
	Query(query): Query<ListFlowsQuery>,
) -> impl IntoResponse
{
	let limit = query.limit.unwrap_or(50).clamp(1, 100_000);
	let offset = query.offset.unwrap_or(0).max(0);

	match crate::db::queries::list_flows(&state.db, query.status.as_deref(), limit, offset).await
	{
		Ok(flows) => (StatusCode::OK, Json(flows)).into_response(),
		Err(e) => (
			StatusCode::INTERNAL_SERVER_ERROR,
			Json(serde_json::json!({"error": e.to_string()})),
		)
			.into_response(),
	}
}

/// Request to create a new flow
/// Experiments are passed separately (normalized design: Flow 1:N Experiments via FK)
#[derive(Debug, Deserialize)]
pub struct CreateFlowRequest
{
	pub name: String,
	pub description: Option<String>,
	/// Flow-level configuration (template name, shared params)
	#[serde(default)]
	pub config: FlowConfig,
	/// Experiments to create with the flow (stored in experiments table, not config)
	#[serde(default)]
	pub experiments: Vec<ExperimentSpec>,
	pub seed_checkpoint_id: Option<i64>,
	/// Escape hatch for deliberately creating an empty flow (experiments
	/// added later via /experiments). Without it, an empty experiments list
	/// is rejected — the worker marks 0-experiment flows completed instantly
	/// with zero work (CLAUDE.md Rule 2), so it is almost always a client bug
	/// (e.g. the pre-12/06 dashboard_client nested `experiments` inside
	/// `config` where serde silently dropped it).
	#[serde(default)]
	pub allow_empty_experiments: bool,
}

pub(crate) async fn create_flow(
	State(state): State<Arc<AppState>>,
	Json(req): Json<CreateFlowRequest>,
) -> impl IntoResponse
{
	if req.name.trim().is_empty()
	{
		return (
			StatusCode::BAD_REQUEST,
			Json(serde_json::json!({"error": "Flow name must not be empty"})),
		)
			.into_response();
	}
	if req.experiments.is_empty() && !req.allow_empty_experiments
	{
		return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": "Flow has no experiments — the worker would mark it completed instantly with zero work (Rule 2). \
                          Pass experiments at top level (NOT nested inside config), or set allow_empty_experiments=true."
            })),
        ).into_response();
	}
	match crate::db::queries::create_flow(
		&state.db,
		&req.name,
		req.description.as_deref(),
		&req.config,
		&req.experiments,
		req.seed_checkpoint_id,
	)
	.await
	{
		Ok(id) =>
		{
			// Fetch the created flow to return it
			match crate::db::queries::get_flow(&state.db, id).await
			{
				Ok(Some(flow)) => (StatusCode::CREATED, Json(flow)).into_response(),
				_ => (StatusCode::CREATED, Json(serde_json::json!({"id": id}))).into_response(),
			}
		}
		Err(e) => (
			StatusCode::INTERNAL_SERVER_ERROR,
			Json(serde_json::json!({"error": e.to_string()})),
		)
			.into_response(),
	}
}

pub(crate) async fn get_flow(
	State(state): State<Arc<AppState>>,
	Path(id): Path<i64>,
) -> impl IntoResponse
{
	match crate::db::queries::get_flow(&state.db, id).await
	{
		Ok(Some(flow)) => (StatusCode::OK, Json(flow)).into_response(),
		Ok(None) => (
			StatusCode::NOT_FOUND,
			Json(serde_json::json!({"error": "Flow not found"})),
		)
			.into_response(),
		Err(e) => (
			StatusCode::INTERNAL_SERVER_ERROR,
			Json(serde_json::json!({"error": e.to_string()})),
		)
			.into_response(),
	}
}

#[derive(Debug, Deserialize)]
pub struct UpdateFlowRequest
{
	pub name: Option<String>,
	pub description: Option<String>,
	pub status: Option<FlowStatus>,
	pub config: Option<serde_json::Value>,
	pub seed_checkpoint_id: Option<Option<i64>>, // None = don't update, Some(None) = clear, Some(Some(id)) = set
	pub status_message: Option<String>,
}

pub(crate) async fn update_flow(
	State(state): State<Arc<AppState>>,
	Path(id): Path<i64>,
	Json(req): Json<UpdateFlowRequest>,
) -> impl IntoResponse
{
	let status_str = req.status.as_ref().map(|s| match s
	{
		FlowStatus::Pending => "pending",
		FlowStatus::Queued => "queued",
		FlowStatus::Running => "running",
		FlowStatus::Paused => "paused",
		FlowStatus::Completed => "completed",
		FlowStatus::Failed => "failed",
		FlowStatus::Cancelled => "cancelled",
	});

	match crate::db::queries::update_flow(
		&state.db,
		id,
		req.name.as_deref(),
		req.description.as_deref(),
		status_str,
		req.config.as_ref(),
		req.seed_checkpoint_id,
		req.status_message.as_deref(),
	)
	.await
	{
		Ok(true) =>
		{
			// Fetch and return updated flow
			match crate::db::queries::get_flow(&state.db, id).await
			{
				Ok(Some(flow)) =>
				{
					// Broadcast status changes
					if req.status.is_some()
					{
						match &flow.status
						{
							FlowStatus::Running =>
							{
								let _ = state.ws_tx.send(WsMessage::FlowStarted(flow.clone()));
							}
							FlowStatus::Completed =>
							{
								let _ = state.ws_tx.send(WsMessage::FlowCompleted(flow.clone()));
							}
							FlowStatus::Failed =>
							{
								let _ = state.ws_tx.send(WsMessage::FlowFailed {
									flow: flow.clone(),
									error: "Flow failed".to_string(),
								});
							}
							_ =>
							{}
						}
					}
					(StatusCode::OK, Json(flow)).into_response()
				}
				_ => (StatusCode::OK, Json(serde_json::json!({"updated": true}))).into_response(),
			}
		}
		Ok(false) => (
			StatusCode::NOT_FOUND,
			Json(
				serde_json::json!({"error": "Flow not found (or a concurrent status change won the race)"}),
			),
		)
			.into_response(),
		Err(e) =>
		{
			let msg = e.to_string();
			// State-machine rejections are client errors, not server faults
			let code = if msg.contains("invalid status transition")
			{
				StatusCode::CONFLICT
			}
			else
			{
				StatusCode::INTERNAL_SERVER_ERROR
			};
			(code, Json(serde_json::json!({"error": msg}))).into_response()
		}
	}
}

pub(crate) async fn delete_flow(
	State(state): State<Arc<AppState>>,
	Path(id): Path<i64>,
) -> impl IntoResponse
{
	match crate::db::queries::delete_flow(&state.db, id).await
	{
		Ok(true) => StatusCode::NO_CONTENT.into_response(),
		Ok(false) => (
			StatusCode::NOT_FOUND,
			Json(serde_json::json!({"error": "Flow not found"})),
		)
			.into_response(),
		Err(e) => (
			StatusCode::INTERNAL_SERVER_ERROR,
			Json(serde_json::json!({"error": e.to_string()})),
		)
			.into_response(),
	}
}

pub(crate) async fn list_flow_experiments(
	State(state): State<Arc<AppState>>,
	Path(flow_id): Path<i64>,
) -> impl IntoResponse
{
	match crate::db::queries::list_flow_experiments(&state.db, flow_id).await
	{
		Ok(experiments) => (StatusCode::OK, Json(experiments)).into_response(),
		Err(e) => (
			StatusCode::INTERNAL_SERVER_ERROR,
			Json(serde_json::json!({"error": e.to_string()})),
		)
			.into_response(),
	}
}

#[derive(Debug, Deserialize)]
pub struct LinkExperimentRequest
{
	pub experiment_id: i64,
	#[serde(default)]
	pub sequence_order: i32,
}

pub(crate) async fn link_experiment_to_flow(
	State(state): State<Arc<AppState>>,
	Path(flow_id): Path<i64>,
	Json(req): Json<LinkExperimentRequest>,
) -> impl IntoResponse
{
	match crate::db::queries::link_experiment_to_flow(
		&state.db,
		flow_id,
		req.experiment_id,
		req.sequence_order,
	)
	.await
	{
		Ok(true) => (StatusCode::OK, Json(serde_json::json!({"linked": true}))).into_response(),
		Ok(false) => (
			StatusCode::NOT_FOUND,
			Json(serde_json::json!({"error": "Experiment not found"})),
		)
			.into_response(),
		Err(e) => (
			StatusCode::INTERNAL_SERVER_ERROR,
			Json(serde_json::json!({"error": e.to_string()})),
		)
			.into_response(),
	}
}

/// Add a new experiment to a flow
/// This creates the experiment in the experiments table with pending status
#[derive(Debug, Deserialize)]
pub struct AddExperimentRequest
{
	pub experiment: ExperimentSpec,
	/// If not specified, will be appended as the last experiment
	pub sequence_order: Option<i32>,
}

pub(crate) async fn add_experiment_to_flow(
	State(state): State<Arc<AppState>>,
	Path(flow_id): Path<i64>,
	Json(req): Json<AddExperimentRequest>,
) -> impl IntoResponse
{
	// Verify flow exists
	let flow = match crate::db::queries::get_flow(&state.db, flow_id).await
	{
		Ok(Some(f)) => f,
		Ok(None) =>
		{
			return (
				StatusCode::NOT_FOUND,
				Json(serde_json::json!({"error": "Flow not found"})),
			)
				.into_response();
		}
		Err(e) =>
		{
			return (
				StatusCode::INTERNAL_SERVER_ERROR,
				Json(serde_json::json!({"error": e.to_string()})),
			)
				.into_response();
		}
	};

	// Check flow is not already running
	if flow.status == FlowStatus::Running
	{
		return (
			StatusCode::BAD_REQUEST,
			Json(serde_json::json!({"error": "Cannot add experiments to a running flow"})),
		)
			.into_response();
	}

	// Get current experiments to determine sequence_order if not specified
	let existing = match crate::db::queries::list_flow_experiments(&state.db, flow_id).await
	{
		Ok(e) => e,
		Err(e) =>
		{
			return (
				StatusCode::INTERNAL_SERVER_ERROR,
				Json(serde_json::json!({"error": e.to_string()})),
			)
				.into_response();
		}
	};

	let sequence_order = req.sequence_order.unwrap_or(existing.len() as i32);

	// Use explicit phase_type if provided, otherwise derive from experiment spec
	let exp_spec = &req.experiment;
	let phase_type = if let Some(ref pt) = exp_spec.phase_type
	{
		pt.clone()
	}
	else
	{
		let opt_target = if exp_spec.optimize_bits
		{
			"bits"
		}
		else if exp_spec.optimize_neurons
		{
			"neurons"
		}
		else
		{
			"connections"
		};
		match exp_spec.experiment_type
		{
			ExperimentType::GridSearch => "grid_search".to_string(),
			ExperimentType::LambdaSweep => "lambda_sweep".to_string(),
			ExperimentType::Graft => "graft".to_string(),
			ExperimentType::Ensemble => "ensemble".to_string(),
			_ =>
			{
				let exp_type = match exp_spec.experiment_type
				{
					ExperimentType::Ga => "ga",
					ExperimentType::Ts => "ts",
					ExperimentType::Neurogenesis => "neurogenesis",
					ExperimentType::Synaptogenesis => "synaptogenesis",
					ExperimentType::Axonogenesis => "axonogenesis",
					ExperimentType::GridSearch
					| ExperimentType::LambdaSweep
					| ExperimentType::Graft
					| ExperimentType::Ensemble => unreachable!(),
				};
				format!("{}_{}", exp_type, opt_target)
			}
		}
	};

	// Get max_iterations: first from experiment params, then from flow config
	let max_iterations = exp_spec
		.params
		.get("generations")
		.or_else(|| exp_spec.params.get("iterations"))
		.and_then(|v| v.as_i64())
		.map(|v| v as i32)
		.or_else(|| {
			match exp_spec.experiment_type
			{
				ExperimentType::GridSearch
				| ExperimentType::LambdaSweep
				| ExperimentType::Graft
				| ExperimentType::Ensemble =>
				{
					Some(1) // Grid search / lambda sweep / graft / ensemble is a single step
				}
				ExperimentType::Ga => flow
					.config
					.params
					.get("ga_generations")
					.and_then(|v| v.as_i64())
					.map(|v| v as i32),
				ExperimentType::Ts => flow
					.config
					.params
					.get("ts_iterations")
					.and_then(|v| v.as_i64())
					.map(|v| v as i32),
				ExperimentType::Neurogenesis
				| ExperimentType::Synaptogenesis
				| ExperimentType::Axonogenesis => exp_spec
					.params
					.get("iterations")
					.and_then(|v| v.as_i64())
					.map(|v| v as i32),
			}
		});

	// Create the experiment (use flow's config for tier_config etc.)
	let exp_params = if exp_spec.params.is_empty()
	{
		None
	}
	else
	{
		Some(&exp_spec.params)
	};
	match crate::db::queries::create_pending_experiment(
		&state.db,
		&exp_spec.name,
		flow_id,
		sequence_order,
		Some(&phase_type),
		max_iterations,
		&flow.config,
		exp_params,
	)
	.await
	{
		Ok(id) =>
		{
			// Fetch the created experiment
			match crate::db::queries::get_experiment(&state.db, id).await
			{
				Ok(Some(exp)) => (StatusCode::CREATED, Json(exp)).into_response(),
				_ => (StatusCode::CREATED, Json(serde_json::json!({"id": id}))).into_response(),
			}
		}
		Err(e) => (
			StatusCode::INTERNAL_SERVER_ERROR,
			Json(serde_json::json!({"error": e.to_string()})),
		)
			.into_response(),
	}
}

/// Reorder experiments within a flow
#[derive(Debug, Deserialize)]
pub struct ReorderExperimentsRequest
{
	pub experiment_ids: Vec<i64>,
}

pub(crate) async fn reorder_flow_experiments(
	State(state): State<Arc<AppState>>,
	Path(flow_id): Path<i64>,
	Json(req): Json<ReorderExperimentsRequest>,
) -> impl IntoResponse
{
	// Verify flow exists and is not running
	let flow = match crate::db::queries::get_flow(&state.db, flow_id).await
	{
		Ok(Some(f)) => f,
		Ok(None) =>
		{
			return (
				StatusCode::NOT_FOUND,
				Json(serde_json::json!({"error": "Flow not found"})),
			)
				.into_response();
		}
		Err(e) =>
		{
			return (
				StatusCode::INTERNAL_SERVER_ERROR,
				Json(serde_json::json!({"error": e.to_string()})),
			)
				.into_response();
		}
	};

	if flow.status == FlowStatus::Running
	{
		return (
			StatusCode::BAD_REQUEST,
			Json(serde_json::json!({"error": "Cannot reorder experiments while flow is running"})),
		)
			.into_response();
	}

	match crate::db::queries::reorder_experiments(&state.db, flow_id, &req.experiment_ids).await
	{
		Ok(true) =>
		{
			// Return updated experiment list
			match crate::db::queries::list_flow_experiments(&state.db, flow_id).await
			{
				Ok(experiments) => (StatusCode::OK, Json(experiments)).into_response(),
				Err(e) => (
					StatusCode::INTERNAL_SERVER_ERROR,
					Json(serde_json::json!({"error": e.to_string()})),
				)
					.into_response(),
			}
		}
		Ok(false) => (
			StatusCode::NOT_FOUND,
			Json(serde_json::json!({"error": "Flow not found"})),
		)
			.into_response(),
		Err(e) => (
			StatusCode::BAD_REQUEST,
			Json(serde_json::json!({"error": e.to_string()})),
		)
			.into_response(),
	}
}

#[cfg(test)]
mod graft_phase_tests
{
	use super::*;

	async fn test_state(tag: &str) -> Arc<AppState>
	{
		let path = std::env::temp_dir().join(format!("wnn_graft_{}_{}.db", tag, std::process::id()));
		let _ = std::fs::remove_file(&path);
		let db = crate::db::init_db(&format!("sqlite://{}?mode=rwc", path.display()))
			.await
			.expect("init_db");
		let (ws_tx, _) = broadcast::channel(16);
		Arc::new(AppState {
			db,
			ws_tx,
			current_log_path: RwLock::new(None),
			live_progress: std::sync::Mutex::new(std::collections::HashMap::new()),
		})
	}

	/// docs/ids_focused_graft_phase_design.md §6 body, with `experiments` at
	/// the TOP level (nested inside `config` it is rejected — Rule 2 guard).
	fn section6_body() -> serde_json::Value
	{
		serde_json::json!({
			"name": "unswr E + graft search S{80..160/8}x{0,16,32,64,100} T{80}x{0,32,64} one_se s1",
			"config": {
				"params": {
					"architecture_type": "ids", "ids_dataset": "unsw-nb15", "ids_split": "random_3way", "seed": 20421,
					"ids_graft_strata_map": "strata_v1", "ids_graft_strata": ["S", "T"],
					"ids_graft_widths": [[80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160], [80]],
					"ids_graft_qs": [[0, 16, 32, 64, 100], [0, 32, 64]],
					"ids_graft_search": "grid", "ids_graft_select": "one_se",
					"ids_graft_anchor_bits": 2, "ids_graft_fpr_margin": 0.00033, "ids_graft_pool": "focused"
				}
			},
			"experiments": [
				{"name": "Grid Search (neurons x bits)", "phase_type": "grid_search", "experiment_type": "grid_search"},
				{"name": "GA Neurons", "phase_type": "ga_neurons", "experiment_type": "ga"},
				{"name": "Focused Graft (K-fold search)", "phase_type": "graft", "experiment_type": "graft"}
			]
		})
	}

	async fn post_flow(state: &Arc<AppState>, body: serde_json::Value) -> i64
	{
		let req: CreateFlowRequest = serde_json::from_value(body).expect("CreateFlowRequest");
		let resp = create_flow(State(state.clone()), Json(req)).await.into_response();
		assert_eq!(resp.status(), StatusCode::CREATED);
		let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
		let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
		v["id"].as_i64().expect("flow id")
	}

	fn phases(exps: &[Experiment]) -> Vec<(String, Option<String>, Option<i32>)>
	{
		exps.iter().map(|e| (e.name.clone(), e.phase_type.clone(), e.max_iterations)).collect()
	}

	#[tokio::test]
	async fn section6_post_creates_three_rows_with_graft_last()
	{
		let state = test_state("post").await;
		let id = post_flow(&state, section6_body()).await;
		let exps = crate::db::queries::list_flow_experiments(&state.db, id).await.unwrap();
		assert_eq!(exps.len(), 3);
		assert_eq!(exps[0].phase_type.as_deref(), Some("grid_search"));
		assert_eq!(exps[1].phase_type.as_deref(), Some("ga_neurons"));
		assert_eq!(exps[2].phase_type.as_deref(), Some("graft"));
		assert_eq!(exps[2].max_iterations, Some(1));
	}

	/// Without an explicit phase_type, experiment_type "graft" derives phase_type "graft".
	#[tokio::test]
	async fn graft_experiment_type_derives_phase_type()
	{
		let state = test_state("derive").await;
		let mut body = section6_body();
		body["experiments"][2].as_object_mut().unwrap().remove("phase_type");
		let id = post_flow(&state, body).await;
		let exps = crate::db::queries::list_flow_experiments(&state.db, id).await.unwrap();
		assert_eq!(exps[2].phase_type.as_deref(), Some("graft"));
		assert_eq!(exps[2].max_iterations, Some(1));
	}

	/// IDS-90: a one-phase ensemble flow; experiment_type "ensemble" derives phase_type
	/// "ensemble", one step.
	#[tokio::test]
	async fn ensemble_experiment_type_derives_phase_type()
	{
		let state = test_state("ensemble").await;
		let body = serde_json::json!({
			"name": "IDS90 ensemble GW r20421-25 k5",
			"config": {"params": {"architecture_type": "ids", "seed": 20421,
				"ensemble_member_flows": [7669, 7670, 7671, 7672, 7673], "ensemble_combine": "mean_score"}},
			"experiments": [{"name": "Ensemble (fixed rule)", "experiment_type": "ensemble"}]
		});
		let id = post_flow(&state, body).await;
		let exps = crate::db::queries::list_flow_experiments(&state.db, id).await.unwrap();
		assert_eq!(exps.len(), 1);
		assert_eq!(exps[0].phase_type.as_deref(), Some("ensemble"));
		assert_eq!(exps[0].max_iterations, Some(1));
	}

	/// Mirrors duplicateFlow() in routes/flows/[id]/+page.svelte: phase_type
	/// forwarded verbatim, experiment_type derived from it ('graft' -> 'graft'),
	/// GA phases carry `generations`. The copy must keep the graft phase.
	#[tokio::test]
	async fn duplication_keeps_graft_phase()
	{
		let state = test_state("dup").await;
		let id = post_flow(&state, section6_body()).await;
		let flow = crate::db::queries::get_flow(&state.db, id).await.unwrap().unwrap();
		let exps = crate::db::queries::list_flow_experiments(&state.db, id).await.unwrap();
		let specs: Vec<serde_json::Value> = exps
			.iter()
			.map(|e|
			{
				let pt = e.phase_type.clone().unwrap_or_default();
				let et = match pt.as_str()
				{
					"grid_search" | "lambda_sweep" | "graft" | "ensemble" => pt.clone(),
					p if p.starts_with("ts") => "ts".to_string(),
					_ => "ga".to_string(),
				};
				let mut params = serde_json::json!({"population_size": 50, "neighbors_per_iter": 50});
				if et == "ga"
				{
					params["generations"] = serde_json::json!(250);
				}
				serde_json::json!({
					"name": e.name, "experiment_type": et, "phase_type": pt,
					"optimize_neurons": pt.contains("neurons"), "params": params,
				})
			})
			.collect();
		let dup = serde_json::json!({
			"name": format!("{} (copy)", flow.name),
			"config": flow.config,
			"experiments": specs,
		});
		let dup_id = post_flow(&state, dup).await;
		let dup_exps = crate::db::queries::list_flow_experiments(&state.db, dup_id).await.unwrap();
		assert_eq!(phases(&dup_exps), phases(&exps));
		assert_eq!(dup_exps[2].phase_type.as_deref(), Some("graft"));
		assert_eq!(dup_exps[2].max_iterations, Some(1));
	}
}
