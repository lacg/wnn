"""CTRL-172: the prereg readouts (§5.1-§5.4, §6.2-§6.3) as TableBlocks in the standard tables' 'plain' style.

  P1        seeds on rows (the per-seed block's layout), one column per task: DiD pp [bootstrap 95 %], then the mean /
            SD / LB_t / verdict foot rows and the sign count
  P1 subset the same over the T/W >= floor episodes, with §5.2's fixed reading
  P2        one row per (rival, column): the home and the X1 gap [95 %], n seeds, the verdict
  P3        per task: arms on rows, the crash classes' H1 | X1 counts, new / attributed / unexplained
  T/W       per task: the X1 episodes below the floor
  alt       per controller: the signed steady altitude error (m), H1 | X1 per task
"""
from wnn.control_bench.crossflow import crash_classes as CC
from wnn.control_bench.crossflow import roster as R
from wnn.control_bench.tables.table_block import TableBlock

DASH = "–"


def ci(v, lo, hi, f="%+.2f") -> str:
	return DASH if v is None else f"{f % v} [{f % lo}, {f % hi}]"


def p1_block(p: dict, tasks: list, title: str, notes: tuple) -> TableBlock:
	seeds = p["tasks"][tasks[0]]["seeds"]
	rows = []
	for i, sd in enumerate(seeds):
		cells = [R.label(R.arm_seed(sd["controller"])[0]) + " s%d" % R.arm_seed(sd["controller"])[1]]
		for t in tasks:
			x = p["tasks"][t]["seeds"][i]
			cells.append(ci(x["did"], x.get("lo"), x.get("hi")) if x["did"] is not None else x.get("why", DASH))
		rows.append(cells)
	foot = (("mean", "mean", "%+.3f"), ("SD", "sd", "%.3f"), ("t(0.95, n−1)", "t95", "%.3f"), ("LB_t", "lb", "%+.3f"))
	for name, key, f in foot:
		rows.append([name] + [DASH if p["tasks"][t][key] is None else f % p["tasks"][t][key] for t in tasks])
	rows.append([f"PASS iff LB_t > −δ = {-p['delta']:g}"] + [p["tasks"][t]["verdict"] for t in tasks])
	rows.append(["sign count (DiD ≥ −δ)"] + ["%d of %d" % (p["tasks"][t]["sign_ok"], p["tasks"][t]["sign_n"]) for t in tasks])
	head = ("seed",) + tuple(f"DiD pp {t}" for t in tasks)
	return TableBlock("plain", head, tuple(tuple(r) for r in rows), title=title, seps=(len(seeds),), notes=notes, lead=1)


def p2_block(p: dict, title: str) -> TableBlock:
	f = lambda g, m: DASH if g is None else ci(g[0], g[1], g[2], "%+.2f" if m == "succ" else "%+.3f")  # noqa: E731
	rows = [(R.label(r["rival"]), f"{r['metric']} {r['task']}", f(r["home"], r["metric"]), f(r["foreign"], r["metric"]),
		str(r["n"]), r["verdict"] + (" (descriptive, n < 10)" if r["descriptive"] else "")) for r in p["rows"]]
	return TableBlock("plain", ("rival", "column", "H1 gap WNN − rival", "X1 gap WNN − rival", "n", "verdict"), tuple(rows), title=title)


def p3_block(task: str, v: dict, title: str) -> TableBlock:
	classes = [c for c in CC.CLASSES if c != "none"]
	cnt = lambda d, c: DASH if d is None else "%g" % round(d[c], 1)  # noqa: E731
	rows = []
	for arm, a in v["arms"].items():
		rows.append(tuple([R.label(arm)] + [f"{cnt(a['H1'], c)} | {cnt(a['X1'], c)}" for c in classes]
			+ [",".join(a["new"]) or DASH, ",".join(a["attributed"]) or DASH, ",".join(a["unexplained"]) or DASH]))
	h = tuple(["arm"] + [f"{c} H1 | X1" for c in classes] + ["new", "attributed (B88/PID)", "unexplained"])
	return TableBlock("plain", h, tuple(rows), title=f"{title} — {task}: {v['verdict']}", lead=1)


def tw_block(tw: dict, title: str) -> TableBlock:
	rows = tuple((t, "%d / %d" % (x["below"], x["episodes"]), "%.2f" % (100.0 * x["below"] / x["episodes"]), "%.3f" % x["min_tw"],
		"%d / %d" % (x["units_with_any"], x["units"]), x["identical"]) for t, x in tw.items())
	return TableBlock("plain", ("task", "below floor", "%", "min T/W", "units affected", "identical across controllers"), rows, title=title)


def alt_block(alt: dict, tasks: list, title: str) -> TableBlock:
	f = lambda v: DASH if v is None else "%+.3f" % v  # noqa: E731
	rows = tuple(tuple([R.label(a)] + [f"{f(alt[a][t]['H1'])} | {f(alt[a][t]['X1'])}" for t in tasks]) for a in alt)
	return TableBlock("plain", tuple(["arm"] + [f"alt m {t} H1 | X1" for t in tasks]), rows, title=title, lead=1)
