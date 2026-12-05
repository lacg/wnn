"""CTRL-123: track.py's G5 yardstick override for WNN rows (was: refused).

  rival  : own = led; --track-att-ref now -> '+att-now' cache (unchanged CTRL-117 behaviour); row B always led.
  WNN    : own = its run's; no flag or the same value -> no tag (every existing cache name unchanged);
           the other value -> '+att-<ref>' cache (a led parent read under now, a now arm read under led).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "wnn"))

from wnn.control_bench.scoring import track as TK


def _wnn_run(monkeypatch, own):
	ec0 = SimpleNamespace(track=SimpleNamespace(att_ref=own))
	monkeypatch.setattr(TK, "load_run", lambda k: ("tag", "txt", None, ec0))


def test_rival_resolution():
	assert TK._att_for("pid", False, None) == ("led", "led")
	assert TK._att_for("pid", False, "now") == ("now", "led")
	assert TK._att_for("mpcofB", False, "now") == ("led", "led")


def test_wnn_resolution(monkeypatch):
	_wnn_run(monkeypatch, "led")
	assert TK._att_for("x_s1", True, None) == ("led", "led")
	assert TK._att_for("x_s1", True, "now") == ("now", "led")
	_wnn_run(monkeypatch, "now")
	assert TK._att_for("x_s1", True, None) == ("now", "now")
	assert TK._att_for("x_s1", True, "led") == ("led", "now")


def test_cache_names(monkeypatch):
	monkeypatch.setattr(TK, "data_dir", lambda: "/d")
	monkeypatch.setattr(TK.C, "pos_sensor_tag", lambda: "+pos-mocap-h")
	assert TK.base("k", "all", 3.5) == "/d/k__track_all+pos-mocap-h_fig8_T3.5"
	assert TK.base("k", "all", 3.5, att="now", own="now") == "/d/k__track_all+pos-mocap-h_fig8_T3.5"
	assert TK.base("k", "all", 3.5, att="now", own="led") == "/d/k__track_all+pos-mocap-h+att-now_fig8_T3.5"
	assert TK.base("k", "all", 3.5, att="led", own="now") == "/d/k__track_all+pos-mocap-h+att-led_fig8_T3.5"
