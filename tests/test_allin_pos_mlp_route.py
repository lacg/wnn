"""allin_pos: an MLP id (registry mlp_ids.is_mlp, e.g. the CTRL-110 SF-PPO head mlptrsfr_sN) takes the WNN
prefix-differencing path on its PAIRED WNN run (ev.score_mlp: the same score_controllers_cpu call + per-episode err
sink), never the rival path — score_rival indexed long_score.RIVAL[k] and raised KeyError for every MLP id.
Fast: no wheel, no caches (the published run / payload loaders are stubbed)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # THIS checkout's wnn package (never the live tree)

import pytest  # noqa: E402

from wnn.control_bench.registry import mlp_ids as M  # noqa: E402
from wnn.control_bench.scoring import allin_pos as P  # noqa: E402
from wnn.control_bench.scoring import long_score as L  # noqa: E402

MLP_K = "mlptrsfr_s1"


def test_mlp_ids_route_to_the_wnn_path():
	assert M.is_mlp(MLP_K) and M.is_mlp("mlpa_s1") and M.is_mlp("mlptrc5_s3")
	for k in (MLP_K, "mlpa_s1", "mlptrc5_s3"):
		assert P.uses_wnn_path(k), k
		assert k not in L.RIVAL   # the rival path would KeyError on it (the bug this pins)
	for k in L.RIVAL:
		assert not P.uses_wnn_path(k), k


def test_published_for_mlp_is_its_paired_run_and_payload(monkeypatch):
	seen = {}
	monkeypatch.setattr(P, "load_published", lambda k: seen.setdefault("run", k) and f"PC({k})")
	import wnn.control.mlp_payload as MP
	monkeypatch.setattr(MP.MlpPayload, "load", staticmethod(lambda path: seen.setdefault("payload", path) and f"MLP({path})"))
	pc, mlp = P.published_for(MLP_K)
	assert seen["run"] == M.base_id(MLP_K) == "l2bnmp_mocap_tr_s1"
	assert seen["payload"] == M.payload_path(MLP_K)
	assert (pc, mlp) == (f"PC({M.base_id(MLP_K)})", f"MLP({M.payload_path(MLP_K)})")


def test_published_for_wnn_has_no_payload(monkeypatch):
	monkeypatch.setattr(P, "load_published", lambda k: f"PC({k})")
	assert P.published_for("l2bnmp_mocap_tr_s1") == ("PC(l2bnmp_mocap_tr_s1)", None)


class _Ev:
	def __init__(self):
		self.calls = []

	def score_genomes(self, genomes):
		self.calls.append(("genomes", genomes))

	def score_mlp(self, payloads):
		self.calls.append(("mlp", payloads))


class _Pc:
	genome = "G"


def test_fly_scores_the_head_for_an_mlp_and_the_winner_otherwise():
	ev = _Ev()
	P.fly(ev, _Pc(), "HEAD")
	P.fly(ev, _Pc(), None)
	assert ev.calls == [("mlp", ["HEAD"]), ("genomes", ["G"])]


def test_main_dispatches_an_mlp_to_score_wnn(monkeypatch, tmp_path):
	got = []
	monkeypatch.setattr(sys, "argv", ["allin_pos", MLP_K, "--part", "0/2"])
	monkeypatch.setattr(P, "base", lambda k, h: str(tmp_path / f"{k}__all__{h:g}s"))
	P.ry.dump(dict(fails=3, pos=0.5, episodes=3500), tmp_path / f"{MLP_K}__all__10s.yaml")
	monkeypatch.setattr(P, "score_wnn", lambda k, h, units: got.append(("wnn", k)) or [])
	monkeypatch.setattr(P, "score_rival", lambda k, h, units: pytest.fail("an MLP id reached score_rival"))
	P.main()
	assert got == [("wnn", MLP_K)]
	assert (tmp_path / f"{MLP_K}__all__10s.posok.part0of2.yaml").exists()
