"""DashboardSink: the controller bench's ONE door to the dashboard API (CTRL-124), over the existing DashboardClient.

P1 (read-only mirror): the history import, stored report documents, and the driver's log lines as the flow's
status_message. The dashboard being down never stops a flight: log() swallows and counts its failures; the import and
report calls raise (the importer is a tool, its caller wants the error).
"""
from wnn.ram.experiments.dashboard_client import DashboardClient, DashboardClientConfig

DEFAULT_URL = "https://127.0.0.1:3000"


class DashboardSink:
	def __init__(self, client: DashboardClient, flow_id: int = None):
		self.client = client
		self.flow_id = flow_id
		self.log_failures = 0

	@classmethod
	def connect(cls, url: str = DEFAULT_URL, flow_id: int = None) -> "DashboardSink":
		return cls(DashboardClient(DashboardClientConfig(base_url=url)), flow_id)

	def import_flow(self, payload: dict) -> dict:
		return self.client.import_controller_flow(payload)

	def report(self, flow_id: int, kind: str, doc: dict, experiment_id: int = None) -> dict:
		return self.client.post_flow_report(flow_id, kind, doc, experiment_id)

	def global_report(self, kind: str, doc: dict) -> dict:
		return self.client.post_report(kind, doc)

	def log(self, line: str) -> None:
		"""One driver log line -> the flow's status_message (best effort, never raises)."""
		if self.flow_id is None:
			return
		try:
			self.client.update_flow(self.flow_id, status_message=line)
		except Exception:
			self.log_failures += 1
