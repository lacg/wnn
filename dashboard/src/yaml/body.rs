//! `Yaml<T>`: the axum request-body extractor and response for every dashboard route (WNN-13).
//!
//! Responses are always `application/yaml; charset=utf-8` — the dashboard never emits JSON.
//!
//! Requests: `application/yaml` (also `application/x-yaml`, `text/yaml`, `text/x-yaml`) or no
//! Content-Type are parsed as YAML. TRANSITION WINDOW: an `application/json` body is still accepted
//! (JSON is a subset of YAML, so the same parser reads it) until `JSON_INPUT_DEADLINE`, with a WARN
//! log line naming the route, so a client that was not migrated shows up in the dashboard log
//! instead of failing a running flow. From the deadline on it is refused with 415.

use axum::{
	async_trait,
	body::Bytes,
	extract::{FromRequest, Request},
	http::{HeaderValue, StatusCode, header},
	response::{IntoResponse, Response},
};
use serde::{Serialize, de::DeserializeOwned};

/// Last day (UTC, inclusive) a JSON request body is accepted.
pub const JSON_INPUT_DEADLINE: &str = "2026-12-31";

pub const YAML_CONTENT_TYPE: &str = "application/yaml; charset=utf-8";

#[derive(Debug, Clone, Copy, Default)]
pub struct Yaml<T>(pub T);

enum BodyKind
{
	Yaml,
	LegacyJson,
	Unsupported,
}

fn body_kind(req: &Request) -> BodyKind
{
	let Some(value) = req.headers().get(header::CONTENT_TYPE)
	else
	{
		return BodyKind::Yaml;
	};
	let mime = value.to_str().unwrap_or("").split(';').next().unwrap_or("").trim().to_ascii_lowercase();
	match mime.as_str()
	{
		"" | "application/yaml" | "application/x-yaml" | "text/yaml" | "text/x-yaml" => BodyKind::Yaml,
		"application/json" => BodyKind::LegacyJson,
		_ => BodyKind::Unsupported,
	}
}

fn json_window_open() -> bool
{
	chrono::Utc::now().format("%Y-%m-%d").to_string().as_str() <= JSON_INPUT_DEADLINE
}

fn reject(status: StatusCode, message: String) -> Response
{
	(status, Yaml(crate::yaml!({"error": message}))).into_response()
}

#[async_trait]
impl<T, S> FromRequest<S> for Yaml<T>
where
	T: DeserializeOwned,
	S: Send + Sync,
{
	type Rejection = Response;

	async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection>
	{
		let route = format!("{} {}", req.method(), req.uri().path());
		match body_kind(&req)
		{
			BodyKind::Yaml => {}
			BodyKind::LegacyJson if json_window_open() =>
			{
				tracing::warn!("[WNN-13 transition] JSON request body on {route}: accepted until {JSON_INPUT_DEADLINE}; migrate the client to application/yaml");
			}
			BodyKind::LegacyJson =>
			{
				return Err(reject(
					StatusCode::UNSUPPORTED_MEDIA_TYPE,
					format!("JSON request bodies were retired on {JSON_INPUT_DEADLINE}; send application/yaml"),
				));
			}
			BodyKind::Unsupported =>
			{
				return Err(reject(StatusCode::UNSUPPORTED_MEDIA_TYPE, "send Content-Type: application/yaml".into()));
			}
		}
		let bytes = Bytes::from_request(req, state).await.map_err(IntoResponse::into_response)?;
		let text = std::str::from_utf8(&bytes)
			.map_err(|e| reject(StatusCode::BAD_REQUEST, format!("body is not UTF-8: {e}")))?;
		serde_norway::from_str(text)
			.map(Yaml)
			.map_err(|e| reject(StatusCode::UNPROCESSABLE_ENTITY, format!("invalid YAML body for {route}: {e}")))
	}
}

impl<T: Serialize> IntoResponse for Yaml<T>
{
	fn into_response(self) -> Response
	{
		match super::to_text(&self.0)
		{
			Ok(text) =>
			{
				let mut res = text.into_response();
				res.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static(YAML_CONTENT_TYPE));
				res
			}
			Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("YAML serialization failed: {e}")).into_response(),
		}
	}
}

#[cfg(test)]
mod tests
{
	use super::*;
	use axum::body::Body;

	#[derive(serde::Deserialize, serde::Serialize, PartialEq, Debug)]
	struct Probe
	{
		name: String,
		n: i64,
	}

	fn probe() -> Probe
	{
		Probe { name: "x".into(), n: 3 }
	}

	fn request(content_type: Option<&str>, body: &str) -> Request
	{
		let mut b = axum::http::Request::builder().method("POST").uri("/api/probe");
		if let Some(ct) = content_type
		{
			b = b.header(header::CONTENT_TYPE, ct);
		}
		b.body(Body::from(body.to_string())).unwrap()
	}

	async fn extract(content_type: Option<&str>, body: &str) -> Result<Probe, StatusCode>
	{
		Yaml::<Probe>::from_request(request(content_type, body), &()).await.map(|Yaml(p)| p).map_err(|r| r.status())
	}

	#[tokio::test]
	async fn yaml_and_missing_content_type_parse()
	{
		assert_eq!(extract(Some("application/yaml"), "name: x\nn: 3\n").await, Ok(probe()));
		assert_eq!(extract(None, "name: x\nn: 3\n").await, Ok(probe()));
	}

	#[tokio::test]
	async fn legacy_json_is_accepted_only_inside_the_window()
	{
		let got = extract(Some("application/json"), r#"{"name": "x", "n": 3}"#).await;
		let want = if json_window_open() { Ok(probe()) } else { Err(StatusCode::UNSUPPORTED_MEDIA_TYPE) };
		assert_eq!(got, want);
	}

	#[tokio::test]
	async fn other_types_and_bad_bodies_are_rejected()
	{
		assert_eq!(extract(Some("text/plain"), "name: x\nn: 3\n").await, Err(StatusCode::UNSUPPORTED_MEDIA_TYPE));
		assert_eq!(extract(Some("application/yaml"), "name: [unclosed\n").await, Err(StatusCode::UNPROCESSABLE_ENTITY));
	}

	#[tokio::test]
	async fn responses_are_yaml()
	{
		let res = Yaml(probe()).into_response();
		assert_eq!(res.headers()[header::CONTENT_TYPE], YAML_CONTENT_TYPE);
		let bytes = axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap();
		assert_eq!(std::str::from_utf8(&bytes).unwrap(), "name: x\n\"n\": 3\n"); // `n` is a YAML 1.1 bool word: quoted
	}
}
