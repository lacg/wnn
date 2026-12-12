"""DashboardYaml: the wire codec for OUR dashboard API (WNN-13).

Every /api/* request body is ONE YAML document sent as `Content-Type: application/yaml`, every
response is YAML. The text goes through wnn.io.research_yaml (libyaml; floats round-trip
bit-exactly; timestamps stay strings; legacy JSON still parses, being a YAML subset). The
dashboard tolerates JSON request bodies only through 31/12/2026 and logs each one: never send it.
"""
from __future__ import annotations

import ssl
import urllib.request
from typing import Any, Optional

from wnn.io import research_yaml as ry


class DashboardYaml:
	"""Encode / decode / call our dashboard API in YAML."""

	CONTENT_TYPE = "application/yaml"
	HEADERS = {"Content-Type": CONTENT_TYPE, "Accept": CONTENT_TYPE}

	@staticmethod
	def encode(obj: Any) -> bytes:
		"""A request body: one YAML document, UTF-8."""
		return ry.dumps(obj).encode("utf-8")

	@staticmethod
	def decode(body) -> Any:
		"""A response body (bytes or str) -> Python object; an empty body -> None."""
		text = body.decode("utf-8") if isinstance(body, (bytes, bytearray)) else (body or "")
		return ry.loads(text) if text.strip() else None

	@staticmethod
	def decode_list(text) -> list:
		"""A text field that should hold a YAML (or legacy JSON) list, e.g. genomes.tiers_json:
		the list, or [] when the field is empty, not a list, or free text (old ClusterGenome(...))."""
		try:
			value = DashboardYaml.decode(text)
		except ry.YAMLError:
			return []
		return value if isinstance(value, list) else []

	@staticmethod
	def ssl_context(verify: bool) -> ssl.SSLContext:
		"""The localhost dashboard serves a self-signed cert: verify=False skips the check."""
		ctx = ssl.create_default_context()
		if not verify:
			ctx.check_hostname = False
			ctx.verify_mode = ssl.CERT_NONE
		return ctx

	@staticmethod
	def request(method: str, url: str, body: Any = None) -> urllib.request.Request:
		"""A urllib Request carrying `body` as YAML (no body when None)."""
		data = None if body is None else DashboardYaml.encode(body)
		return urllib.request.Request(url, data=data, headers=dict(DashboardYaml.HEADERS), method=method)

	@staticmethod
	def call(method: str, url: str, body: Any = None, timeout: float = 30.0,
			verify: bool = False) -> Optional[Any]:
		"""One urllib round trip: YAML body out, the decoded YAML reply back (None when empty).
		HTTP errors raise urllib.error.HTTPError as before."""
		req = DashboardYaml.request(method, url, body)
		with urllib.request.urlopen(req, context=DashboardYaml.ssl_context(verify), timeout=timeout) as resp:
			return DashboardYaml.decode(resp.read())
