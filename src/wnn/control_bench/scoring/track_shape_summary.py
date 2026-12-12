"""CTRL-146: the SHAPE reads' aggregation (scoring/track.py --shape) — the per-episode sinks the Rust scorers write
(the SINK tracking floats (8 since controller ABI 94), controller/ref_table.rs TrackEpisode, then for the waypoint mission the mission record,
controller/mission_record.rs) reduced to the cache fields. Aggregation only: every number is a Rust per-episode value.

Reporting rule (Luiz 11/12/2026): every new field is a SUCCESS % (higher = better), never a fail %.

  success at a threshold d (succ_at_m["0.15"|"0.3"|"0.5"|"1"]): an episode that did not crash (D7) and whose max 3-D
      error over the scored window (sink max_e3) is <= d. ep_max3 keeps every episode's max (null = crashed / no
      window) so another threshold is computable from the cache.
  mission (waypoints): per radius r, mission success % = episodes with no D7 crash AND every waypoint settled at r
      (MissionRecord t_settle >= 0); per waypoint: reach % at r, mean time-to-settle (s, over the settled), mean
      path error (cross-track mean / max over the transfer, m, over the flown). ep_mission keeps every raw record.
"""
from wnn.control.tracking import SINK, summarize_sink
from wnn.control_bench.scoring.allin import floor_pct

THRESHOLDS_M = (0.15, 0.3, 0.5, 1.0)


def width_of(layout) -> int:
	"""Floats per episode: the SINK tracking floats + the mission record (layout = track_mission_layout(shape))."""
	return SINK + int(layout[0])


def split(pooled, width):
	"""Pooled per-episode sinks -> list of episodes (each `width` floats)."""
	if len(pooled) % width:
		raise ValueError(f"shape sink: {len(pooled)} floats is not a whole number of {width}-float episodes")
	return [pooled[i:i + width] for i in range(0, len(pooled), width)]


def _ok(e) -> bool:
	return e[4] == 0.0 and e[6] > 0


def threshold_fields(eps) -> dict:
	n = len(eps)
	ep_max3 = [float(e[3]) if _ok(e) else None for e in eps]
	succ = {f"{d:g}": floor_pct(n - sum(1 for m in ep_max3 if m is not None and m <= d), n) for d in THRESHOLDS_M}
	return dict(succ_at_m=succ, ep_max3=ep_max3)


def _mean(xs):
	return sum(xs) / len(xs) if xs else float("nan")


def mission_fields(eps, n_wp, radii) -> dict:
	"""The waypoint-mission keys (see the module doc); eps carry the mission record after the SINK floats."""
	nr, n = len(radii), len(eps)
	blk = nr + 2
	rec = [e[SINK:] for e in eps]
	crashed = [e[4] != 0.0 for e in eps]
	settle = lambda r, i, k: r[i * blk + k]
	per_r = {}
	for k, rad in enumerate(radii):
		done = sum(1 for r, c in zip(rec, crashed) if not c and all(settle(r, i, k) >= 0.0 for i in range(n_wp)))
		reach = [floor_pct(n - sum(1 for r, c in zip(rec, crashed) if not c and settle(r, i, k) >= 0.0), n) for i in range(n_wp)]
		t_settle = [_mean([settle(r, i, k) for r, c in zip(rec, crashed) if not c and settle(r, i, k) >= 0.0]) for i in range(n_wp)]
		per_r[f"{rad:g}"] = dict(mission_success_pct=floor_pct(n - done, n), reach_pct=reach, t_settle_s=t_settle)
	path_mean = [_mean([r[i * blk + nr] for r in rec if r[i * blk + nr] >= 0.0]) for i in range(n_wp)]
	path_max = [_mean([r[i * blk + nr + 1] for r in rec if r[i * blk + nr + 1] >= 0.0]) for i in range(n_wp)]
	primary = f"{radii[0]:g}"
	return dict(mission=dict(radii=list(radii), n_waypoints=n_wp, primary_radius=radii[0], per_radius=per_r,
	                         path_mean_m=path_mean, path_max_m=path_max),
	            mission_success_pct=per_r[primary]["mission_success_pct"], ep_mission=[list(r) for r in rec])


def summarize_shape(pooled, layout) -> dict:
	"""The cache fields of one shape read: the fig8 summary keys over the SINK tracking floats (summarize_sink), the
	threshold successes and per-episode maxima, and the mission keys when the shape is a mission."""
	width = width_of(layout)
	eps = split(pooled, width)
	base = summarize_sink([x for e in eps for x in e[:SINK]])
	out = {**base, **threshold_fields(eps)}
	if layout[0]:
		out.update(mission_fields(eps, int(layout[1]), [float(r) for r in layout[2]]))
	return out

