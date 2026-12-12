"""WNN-13: the dashboard wire codec (DashboardYaml) and SQL over YAML columns (YamlSql)."""
import sqlite3

import numpy as np

from wnn.dashboard_api.dashboard_yaml import DashboardYaml
from wnn.dashboard_api.yaml_sql import YamlSql
from wnn.io import research_yaml as ry

BODY = {
	"name": "IDS-x-r1",
	"config": {"params": {"seed": 1, "lr": 1e-07, "on": "on", "day": "2026-12-11", "f": np.float64(0.1), "flag": False}},
	"experiments": [{"name": "Grid Search (neurons x bits)", "phase_type": "grid_search", "experiment_type": "grid_search"}],
}


def test_body_is_yaml_and_round_trips():
	raw = DashboardYaml.encode(BODY)
	assert not raw.lstrip().startswith(b"{"), "block YAML, not a JSON object"
	back = DashboardYaml.decode(raw)
	assert back["config"]["params"] == {"seed": 1, "lr": 1e-07, "on": "on", "day": "2026-12-11", "f": 0.1, "flag": False}
	assert back["experiments"] == BODY["experiments"]
	assert DashboardYaml.HEADERS["Content-Type"] == "application/yaml"


def test_decode_empty_and_legacy_json():
	assert DashboardYaml.decode(b"") is None
	assert DashboardYaml.decode(b'{"id": 5}') == {"id": 5}
	assert DashboardYaml.decode("id: 7\n") == {"id": 7}


def test_decode_list_for_tiers_json():
	tiers = [{"tier": 0, "clusters": 1, "neurons": 5, "bits": 8}]
	assert DashboardYaml.decode_list(ry.dumps(tiers)) == tiers
	assert DashboardYaml.decode_list('[{"tier": 0, "clusters": 1, "neurons": 5, "bits": 8}]') == tiers
	assert DashboardYaml.decode_list("ClusterGenome(clusters=1, neurons=100, bits=[28-28], memory=26,843,545,600)") == []
	assert DashboardYaml.decode_list("") == []


def _db() -> sqlite3.Connection:
	con = YamlSql.register(sqlite3.connect(":memory:"))
	con.execute("create table flows (id integer, config_json text)")
	con.execute("insert into flows values (1, ?)", (ry.dumps({"params": {"seed": 3, "architecture_type": "ids", "on": True}}),))
	con.execute("insert into flows values (2, ?)", ('{"params": {"seed": 4, "architecture_type": "controller"}}',))
	return con


def test_yaml_extract_matches_json_extract_semantics():
	con = _db()
	rows = con.execute("select id, yaml_extract(config_json, '$.params.seed'), yaml_extract(config_json, '$.params.on'), "
		"yaml_extract(config_json, '$.params.nope') from flows order by id").fetchall()
	assert rows == [(1, 3, 1, None), (2, 4, None, None)]
	assert con.execute("select yaml_extract(config_json, '$.params') from flows where id=1").fetchone()[0] \
		== "{seed: 3, architecture_type: ids, 'on': true}"


def test_yaml_set_and_the_tick_like_pattern():
	con = _db()
	con.execute("update flows set config_json = yaml_set(config_json, '$.params.ids_split', 'random_3way', '$.params.seed', 9)")
	assert [ry.loads(r[0])["params"]["ids_split"] for r in con.execute("select config_json from flows")] == ["random_3way"] * 2
	assert con.execute("select yaml_extract(config_json, '$.params.seed') from flows where id=2").fetchone()[0] == 9
	not_ctrl = con.execute("select id from flows where config_json not like '%architecture_type: controller%'").fetchall()
	assert not_ctrl == [(1,)], "yaml_set rewrote row 2 as YAML, so the YAML LIKE pattern sees it"
