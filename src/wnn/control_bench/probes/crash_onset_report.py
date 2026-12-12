"""Aggregate crash_onset.py outputs (REPORT-ONLY): per key, the failed-episode climb / sink / launch split, the onset
thrust vs tilt decomposition, the share of onset windows past each row's outermost cut, the fixture T/W and anchor
surplus of failed vs surviving episodes, and the key's fail rate by anchor surplus and by T/W over ALL its fail-probe
episodes. Ported unchanged from the 09/12 /tmp/wnn11_onset/agg.py (base output: logs/controller/ctrl144/onset/base/).

  python -m wnn.control_bench.probes.crash_onset_report --arm l2bnmp_mocap_trpl2h5otb10az [--seeds 1 2 3]
          [--cell all] [--T 3.5] [--out-dir <logs>/ctrl144/onset]
  python -m wnn.control_bench.probes.crash_onset_report --keys l2bnmp_mocap_trpl2h5otb10_s1 ...
"""
import argparse
import os
import re

import numpy as np

from wnn.control_bench.probes import fail_probe as FP
from wnn.control_bench.probes import scoring_sensor as SS
from wnn.control_bench.probes.crash_onset import default_out_dir, out_path
from wnn.control_bench.probes.fixture_plant import FixturePlant
from wnn.control_bench.scoring import track as TK
from wnn.io import research_yaml as ry

SURPLUS_BINS = [-1, -0.3, -0.15, 0.0, 0.15, 0.3, 0.45, 9]
TW_BINS = [0, 1.6, 1.9, 2.2, 2.5, 2.8, 9]
WINDOW_ROWS = ("acc_z", "alt_err", "roll_err", "pitch_err", "vz", "vz_o", "roll_err_o")


def q(x, f="{:+.2f}"):
	x = np.asarray(x, float)
	if not len(x):
		return "n/a"
	return f"med {f.format(np.median(x))} mean {f.format(np.mean(x))} [p10 {f.format(np.percentile(x, 10))}, p90 {f.format(np.percentile(x, 90))}]"


def seed_label(key: str) -> str:
	m = re.search(r"_s(\d+)$", key)
	return f"s{m.group(1)}" if m else key


# ---- failed-episode summary -------------------------------------------------------------------------------------

def _summary(label, d, F):
	nc = sum(e["kind"] == "climb" for e in F)
	zd = sum(e["z_dom"] for e in F)
	la = [e for e in F if e["t_crash"] < 2.0]
	return [f"### {label}  ({d['tag']})",
	        f"- failed {len(F)} (traced; gate = crashed flags == fail-probe dump) | climb {nc} ({100 * nc / len(F):.0f} %) | sink {len(F) - nc}",
	        f"- z-dominated at crash (|e_z| >= |e_xy|) {zd}/{len(F)}; reached |e_z| > 0.3 m before crash {sum(e['onset'] is not None for e in F)}/{len(F)}",
	        f"- launch (crash t < 2 s) {len(la)} (climb {sum(e['kind'] == 'climb' for e in la)}) | drift (t >= 2 s) {len(F) - len(la)} "
	        f"(climb {sum(e['kind'] == 'climb' for e in F if e['t_crash'] >= 2)})"]


def _onset_time(O):
	ton = [e["onset"]["t_on"] for e in O]
	return f"- onset time t(|e_z|>0.3 m): {q(ton, '{:.2f}')} s; onset < 1 s (ramp): {sum(t < 1.0 for t in ton)}/{len(O)}"


# ---- onset groups -------------------------------------------------------------------------------------------------

def _groups(O):
	return (("all onsets", O), ("climb", [e for e in O if e["onset"]["dir"] == "climb"]),
	        ("sink", [e for e in O if e["onset"]["dir"] == "sink"]),
	        ("drift onsets (t_on >= 2 s)", [e for e in O if e["onset"]["t_on"] >= 2.0]))


def _group_dv(grp, o):
	thr = np.array([x["dv_thr"] for x in o]); tlt = np.array([x["dv_tilt"] for x in o])
	res = np.array([x["dv_res"] for x in o]); tc = np.array([x["dv_tilt_cmd"] for x in o])
	dom = np.mean(np.abs(thr) > np.abs(tlt))
	return (f"  - {grp} n={len(o)}: dv_z toward divergence over the 0.5 s window (m/s): thrust {q(thr)} | tilt(vs ref) {q(tlt)} | "
	        f"tilt(vs own law) {q(tc)} | drag resid {q(res)}; |thrust| > |tilt| in {100 * dom:.0f} %; "
	        f"thrust share of total |.| med {np.median(np.abs(thr) / (np.abs(thr) + np.abs(tlt) + np.abs(res))):.2f}")


def _group_force(o):
	return (f"    f/m {q([x['fm_mean'] for x in o])} vs f_ref/m {q([x['fref_mean'] for x in o])} m/s^2; tilt {q([x['tilt_deg'] for x in o], '{:.1f}')}° vs ref "
	        f"{q([x['tilt_ref_deg'] for x in o], '{:.1f}')}°; pwm-anchor {q([x['pwm_minus_anchor'] for x in o], '{:+.3f}')}")


def _past_field(row):
	return {"acc_z": "accz_past", "acc_z_o": "accz_o_past"}.get(row, f"{row}_past")


def _group_past(o):
	rows = WINDOW_ROWS + (("acc_z_o",) if all("accz_o_past" in x for x in o) else ())   # acc_z_o: CTRL-144 arm A keys only
	share = lambda row: f"{np.mean([x[_past_field(row)] > .5 for x in o]) * 100:.0f} %"
	return "    past top cut in the window (share of eps with >50 % of window past): " + " | ".join(
		f"{row} {share(row)}" for row in rows)


def _group_at(o):
	return (f"    at onset instant: acc_z {q([x['accz_at'] for x in o])} | alt_err {q([x['alt_err_at'] for x in o])} | "
	        f"roll_err {q([x['roll_err_at'] for x in o], '{:+.3f}')} | vz {q([x['vz_at'] for x in o])}")


def _onset_groups(O):
	L = []
	for grp, G_ in _groups(O):
		if not G_:
			L.append(f"  - {grp}: none")
			continue
		o = [e["onset"] for e in G_]
		L += [_group_dv(grp, o), _group_force(o), _group_past(o), _group_at(o)]
	return L


# ---- fixture plant ------------------------------------------------------------------------------------------------

def _plant_lines(E, F, S, plant):
	for e in E:
		e.update(plant.episode(e["unit"], e["ep"]))
	sv = [abs(e["anchor_surplus"] - e["surplus"]) for e in E if e["t_crash"] > 3]
	L = [f"- check: fixture anchor surplus vs traced (κ·anchor²/g − 1), |diff| med {np.median(sv):.3f} (eps flown > 3 s)"]
	for grp, G_ in (("failed climb", [e for e in F if e["kind"] == "climb"]), ("failed sink", [e for e in F if e["kind"] == "sink"]),
	                ("survivors same units", S)):
		L.append(f"  - {grp} n={len(G_)}: T/W {q([e['tw'] for e in G_], '{:.2f}')} | anchor surplus {q([e['surplus'] for e in G_])} | "
		         f"unit wear {q([e['wear'] for e in G_], '{:.3f}')} | mass {q([e['mass'] * 1000 for e in G_], '{:.1f}')} g")
	return L


def key_report(key, out_dir, plant):
	d = ry.load(out_path(out_dir, key))
	E = d["episodes"]
	F = [e for e in E if e["crashed"]]
	S = [e for e in E if not e["crashed"]]
	O = [e for e in F if e["onset"] is not None]
	return _summary(seed_label(key), d, F) + [_onset_time(O)] + _onset_groups(O) + _plant_lines(E, F, S, plant)


# ---- population over the whole fail-probe dump ----------------------------------------------------------------------

def _bin_row(x, cr, bins, fmt):
	row = []
	for lo, hi in zip(bins[:-1], bins[1:]):
		m = (x >= lo) & (x < hi)
		row.append(f"[{fmt.format(lo)},{fmt.format(hi)}) {cr[m].sum()}/{m.sum()} ({100 * cr[m].mean() if m.sum() else 0:.0f} %)")
	return " · ".join(row)


def population(key, cell, t, plant):
	"""Fail rate vs fixture anchor surplus and T/W over ALL the key's fail-probe episodes."""
	SS.resolve(TK.data_dir(), key, cell, t, None)
	eps = ry.load(FP.existing(key, cell, t))["episodes"]
	X = [(plant.episode(e["unit"], e["ep"]), e["crashed"]) for e in eps]
	sur = np.array([x["surplus"] for x, _ in X]); cr = np.array([c for _, c in X])
	tw = np.array([x["tw"] for x, _ in X])
	s = seed_label(key)
	return (f"- {s} fail rate by anchor surplus: " + _bin_row(sur, cr, SURPLUS_BINS, "{:+.2f}"),
	        f"- {s} fail rate by T/W: " + _bin_row(tw, cr, TW_BINS, "{:.1f}"))


def report(keys, cell, t, out_dir):
	plant = FixturePlant(TK.rowb_fixture_dir(cell, t))
	out = []
	for k in keys:
		if not ry.exists(out_path(out_dir, k)):
			continue
		out += key_report(k, out_dir, plant) + list(population(k, cell, t, plant)) + [""]
	return "\n".join(out)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--keys", nargs="+", help="controller keys incl. seed")
	ap.add_argument("--arm", help="registry arm (with --seeds)")
	ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
	ap.add_argument("--cell", default="all")
	ap.add_argument("--T", type=float, default=3.5)
	ap.add_argument("--out-dir", default=default_out_dir())
	a = ap.parse_args()
	keys = a.keys or [f"{a.arm}_s{s}" for s in a.seeds]
	print(report(keys, a.cell, a.T, a.out_dir))


if __name__ == "__main__":
	main()
