"""Prereg section 49: the queued R3-B arms are their base's spec plus their own flags; nothing starts while a setting is open. CTRL-218 stands in for the base here."""
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from wnn.control_bench.experiment import write_arm_specs as W
from wnn.control_bench.experiment.spec import load

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "experiments/controller"
OLD = {"position": "ctrl208_position", "cuts": "ctrl216_cuts", "height": "ctrl212_height", "both": "ctrl212_both", "tilted": "ctrl211_tilted", "near": "ctrl209_near"}
STORIES = ["208", "209", "211", "212", "216", "223", "224", "225", "226", "227", "231", "232", "233"]
FILL = dict(spec="ctrl218_nominal_hover", suffix="o", site="/wheel/base", reader="some.reader", read_tag="noerr", starts_build="/starts", starts_controllers="r3b:218:{seed}", train_site="/wheel/near")


@pytest.fixture
def folder(tmp_path):
	"""The settings filled in, and the stand-in base's two specs."""
	text = (SPECS / W.FILE).read_text()
	for key, value in FILL.items():
		text, n = re.subn(rf'(?m)^{key} = "{"" if key == "train_site" else "[^\"]*"}"', f'{key} = "{value}"', text)   # CTRL-227's own wheel stays
		assert n == 1, key
	(tmp_path / W.FILE).write_text(text)
	for lane in "ab":
		shutil.copy(SPECS / f"ctrl218_nominal_hover_{lane}.toml", tmp_path)
	return tmp_path


def flags(command):
	out = {}
	for w in command[1:]:
		out.setdefault(w, []) if w.startswith("--") else out[list(out)[-1]].append(w)
	return out, out.pop("--out-dir")[0]


def test_each_arm_is_the_base_plus_the_flags_its_old_spec_had(folder):
	assert len(W.write(folder, STORIES)) == 28
	base, arms = W.load(folder)
	assert {a.name for a in arms} == {*OLD, "cuts_position", "cuts_position_rate", "cuts_position_calm", "cuts_position_calm_weight", "cuts_position_path_lean", "cuts_position_lean_calm", "cuts_position_lean_1_5", "cuts_position_lean_2"}
	for a in (x for x in arms if x.name in OLD):   # CTRL-223 to 233 have no older spec
		for lane, seeds in (("a", ["1", "3"]), ("b", ["2"])):
			d, parent, old = (tomllib.loads(p.read_text()) for p in (folder / f"{a.stem(base, lane)}.toml", folder / f"{base.spec}_{lane}.toml", SPECS / f"{OLD[a.name]}_{lane}.toml"))
			(f, out), (p, base_out), (g, old_out) = (flags(x["arm"][0]["command"]) for x in (d, parent, old))
			assert f == {**g, "--hover-command": ["nominal"]} and all(f[k] == v for k, v in p.items())   # the old arm on the base; every flag of the base is there
			assert out not in (base_out, old_out) and out == f"/Users/lacg/wnn/logs/controller/ctrl{a.story}/data/ctrl{a.story}{a.id}o"
			e = d["experiment"]
			assert [q.split(":")[1] for q in e["queue"]] == seeds and (e["slots"], e["nice"], e["story"]) == (2, 15, f"CTRL-{a.story}")
			assert d["lineage"] == parent["lineage"] and set(parent["invariants"]["require"]) < set(d["invariants"]["require"])
			assert not set(d["invariants"]["forbid"]) & set(f) and set(parent["invariants"]["forbid"]) == set(d["invariants"]["forbid"]) | set(a.flag_names())


def test_no_name_of_the_specs_in_the_repo_comes_back(folder):
	new = [tomllib.loads(p.read_text()) for p in W.write(folder, STORIES)]
	old = [tomllib.loads(p.read_text()) for p in SPECS.glob("ctrl2*.toml")]
	names = lambda ds, get: [get(d) for d in ds]
	for get in (lambda d: d["experiment"]["log_tag"], lambda d: (d["arm"][0]["registry_arm"], tuple(d["experiment"]["queue"]))):
		assert len(set(names(new, get))) == 28 and not set(names(new, get)) & set(names(old, get))


def test_the_driver_reads_the_written_specs(folder):
	for p in W.write(folder, STORIES):
		assert load(str(p)).slots == 2


def test_an_open_setting_stops_only_the_stories_that_need_it(folder):
	p = folder / W.FILE
	p.write_text(p.read_text().replace('train_site = "/wheel/near"', 'train_site = ""').replace('starts_build = "/starts"', 'starts_build = ""'))
	assert len(W.write(folder, ["208", "212", "216"])) == 8
	for story, name in (("209", "near train_site"), ("211", "tilted starts_build")):
		with pytest.raises(SystemExit, match=name):
			W.plan(folder, story)
	p.write_text(p.read_text().replace('reader = "some.reader"', 'reader = ""'))
	with pytest.raises(SystemExit, match="reader"):
		W.plan(folder, "208")


def test_the_plan_is_what_the_launcher_reads(folder):
	assert W.plan(folder, "212") == ["site /wheel/base", "train /wheel/base", "reader some.reader", "read_tag noerr", "arm height ctrl212r3bzo", "arm both ctrl212r3bqzo"]
	assert W.plan(folder, "209")[1] == "train /wheel/near" and W.plan(folder, "211")[-1] == "starts_controllers r3b:218:{seed}"
	assert W.plan(folder, "227")[:2] == ["site /wheel/base", "train /Volumes/20260401-WDBlack-SN850X-2TB/wnn7/site227_lean"]   # trained on the wheel with the term, read on the base's


@pytest.mark.parametrize("story, stem, flag, was, now, parent", (("225", "225r3bfqco", "--rate-half", "0.3", "0.1", "223r3bfqo"), ("226", "226r3bfqwo", "--rate-weight", "1", "3", "223r3bfqo"), ("231", "231r3bfqmo", "--rate-weight", "1", "2", "227r3bfqlo"), ("232", "232r3bfqlho", "--lean-weight", "1", "1.5", "227r3bfqlo"), ("233", "233r3bfqlto", "--lean-weight", "1", "2", "227r3bfqlo")))
def test_an_arm_can_give_a_flag_of_the_base_another_value(folder, story, stem, flag, was, now, parent):
	"""CTRL-225 is CTRL-223 with --rate-half 0.1, CTRL-226 with --rate-weight 3, CTRL-231 is CTRL-227 with --rate-weight 2, CTRL-232 and 233 with --lean-weight 1.5 and 2, in the command and in what the driver checks; nothing else moves."""
	W.write(folder, [parent[:3], story])
	for lane in "ab":
		old, new = (tomllib.loads((folder / f"ctrl{n}_{lane}.toml").read_text()) for n in (parent, stem))
		(f, _), (g, _) = (flags(d["arm"][0]["command"]) for d in (old, new))
		assert f[flag] == [was] and g == {**f, flag: [now]}
		assert new["invariants"]["require"] == [f"{flag} {now}" if r == f"{flag} {was}" else r for r in old["invariants"]["require"]] != old["invariants"]["require"]
		assert new["invariants"]["forbid"] == old["invariants"]["forbid"]


@pytest.mark.parametrize("bad", ('["--rate-half", "0.3"]', '["--near-weight", "1"]', '["--rate-half"]'))
def test_a_value_that_replaces_nothing_is_refused(folder, bad):
	p = folder / W.FILE
	p.write_text(p.read_text().replace('replaces = ["--rate-half", "0.1"]', f"replaces = {bad}"))
	with pytest.raises(ValueError, match="replace"):
		W.write(folder, ["225"])


def test_a_written_spec_is_never_rewritten(folder):
	p = W.write(folder, ["208"])[0]
	W.write(folder, ["208"])   # the same text again is fine
	p.write_text(p.read_text() + "# flown\n")
	with pytest.raises(SystemExit, match="never rewritten"):
		W.write(folder, ["208"])


def test_refusals(folder):
	for stories in ([], ["210"]):
		with pytest.raises(SystemExit):
			W.write(folder, stories)
	p = folder / W.FILE
	own = p.read_text()
	p.write_text(own.replace('suffix = "o"', 'suffix = "O1"'))
	with pytest.raises(ValueError, match="suffix"):
		W.write(folder, ["208"])
	p.write_text(own.replace('flags = ["--finer-cuts", "position"]', 'flags = ["--n-ics", "64"]'))
	with pytest.raises(ValueError, match="already has"):
		W.write(folder, ["208"])


@pytest.mark.parametrize("args", ([], ["210", "a"], ["208"], ["208", "c"]))
def test_the_launcher_refuses_what_it_does_not_know(args):
	assert subprocess.run([ROOT / "scripts/r3b_arms.sh", *args], capture_output=True).returncode == 2
