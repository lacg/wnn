"""CTRL-127: the position sensor a by-hand probe scores with = the sensor of the production read it re-checks.

Every scorer reads the position sensor ONLY from ALLIN_POS_SENSOR (scoring/stress_cells.with_pos_sensor; unset = the
TRUTH). The experiment driver sets it for its post-END scorers (experiment/scoring_plan.py: the spec's pos_sensor), so
the production track caches and fail-probe dumps of a mocap experiment are mocap reads. A probe started by hand without
the variable used to score the TRUTH and then gate against those mocap reads: the trace_probe gate "failed" on episodes
whose verdict the sensor changes (TRPL2H5 s1, T=3.5, u99990101, eps 1/4/6/14) and gain_phase looked for a truth cache
that never existed ("gate n/a (no track cache)").

resolve(): an explicit --pos-sensor wins (`truth` = no sensor); else a set ALLIN_POS_SENSOR is kept (the driver);
else the sensor is read off the controller's own production track cache at (cell, T) — exactly one sensor variant,
whose hash must equal the resolved preset's (an edited preset = a stale cache, refused). No cache: the truth, said so.
"""
import os
import re
import sys

from wnn.control_bench.scoring import stress_cells as C

ENV = "ALLIN_POS_SENSOR"
TRUTH = "truth"


def cache_tags(data_dir, k, cell, t):
	"""The sensor tags ('' = truth, '+pos-<spec>-<hash>') of k's plain production track caches at (cell, T):
	the +ai- / +att- rival variants and the __clamp overrides are other reads, not sensors. WNN-12: a .yaml cache or a
	legacy .json one still on disk."""
	rx = re.compile(re.escape(f"{k}__track_{cell}") + r"(\+pos-[^+_]+-[0-9a-f]{8})?" + re.escape(f"_fig8_T{t:g}.") + "(?:yaml|json)$")
	names = os.listdir(data_dir) if os.path.isdir(data_dir) else []
	return sorted({m.group(1) or "" for m in map(rx.match, names) if m})


def spec_of_tag(tag):
	"""'+pos-mocap-087307d6' -> 'mocap'; '' -> '' (truth). A 'custom' tag cannot be rebuilt from its name."""
	if not tag:
		return ""
	name = tag[len("+pos-"):].rsplit("-", 1)[0]
	if name == "custom":
		sys.exit(f"[sensor] the production cache was scored on a custom sensor ({tag}): pass --pos-sensor <11 values>")
	return name


def resolve(data_dir, k, cell, t, explicit):
	"""Set ALLIN_POS_SENSOR for this probe process; returns the line saying which sensor and why."""
	if explicit is not None:
		os.environ[ENV] = "" if explicit == TRUTH else explicit
		return _said("--pos-sensor")
	if os.environ.get(ENV, "").strip():
		return _said(ENV)
	tags = cache_tags(data_dir, k, cell, t)
	if len(tags) > 1:
		sys.exit(f"[sensor] {k} {cell} T={t:g} has production track caches on {len(tags)} sensors {tags}: pass --pos-sensor")
	if not tags:
		return _said(f"no production track cache of {k} {cell} T={t:g}: unset {ENV}")
	os.environ[ENV] = spec_of_tag(tags[0])
	if C.pos_sensor_tag() != tags[0]:
		sys.exit(f"[sensor] the preset now resolves to '{C.pos_sensor_tag()}', the production cache is '{tags[0]}' (edited preset?)")
	return _said(f"the production track cache {k}__track_{cell}{tags[0]}_fig8_T{t:g}")


def _said(why):
	spec = os.environ.get(ENV, "").strip()
	return f"[sensor] scoring position sensor: {spec or TRUTH}{C.pos_sensor_tag() and ' (' + C.pos_sensor_tag() + ')'} <- {why}"


def add_arg(ap):
	ap.add_argument("--pos-sensor", default=None,
	                help=f"scoring position sensor (a pos_sensor_config preset, the 11 values, or '{TRUTH}'); default: "
	                     f"{ENV} if set, else the sensor of the controller's own production track cache at (cell, T)")
