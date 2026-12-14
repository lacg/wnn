"""Client side of OUR dashboard REST API (WNN-13, NO JSON — YAML ONLY).

	from wnn.dashboard_api.dashboard_yaml import DashboardYaml as DY
	flow = DY.call("POST", f"{url}/api/flows", body)        # urllib, YAML in / YAML out
	requests.post(url, data=DY.encode(body), headers=DY.HEADERS, verify=False)
	obj = DY.decode(resp.content)

Light on purpose (no torch / wnn.ram import) so queue scripts and ticks start fast.
"""
