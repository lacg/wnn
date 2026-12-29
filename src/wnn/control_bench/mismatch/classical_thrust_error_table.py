"""CTRL-215's table (docs/ctrl215_classical_thrust_error.md section 6): the standard columns of the three classical rows without (the published read) and with R3-B's random hover
thrust error, next to the R3-B arms, which always carry it. Reads files only.
  python -m wnn.control_bench.mismatch.classical_thrust_error_table"""
from pathlib import Path

from wnn.control_bench.mismatch import classical_thrust_error as C
from wnn.control_bench.mismatch import no_thrust_error_table as T
from wnn.control_bench.mismatch import plan
from wnn.io import research_yaml as ry

FIG8 = (("succ %", 2), ("RMSExyz m", 3), ("RMSExy m", 3), ("tilt vs path °", 2), ("heading °", 2))
R3 = ("ctrl196", "ctrl190")
COLUMNS = tuple(("hold", c, d) for c, d in T.HOLD) + tuple((t, c, d) for t in T.PERIODS for c, d in FIG8)


def published(hold: Path, fig8: dict) -> dict:
	"""A stored controller's columns: CTRL-210's, plus the figure-8's horizontal error."""
	cells = T.cells(hold, fig8)
	if cells is None:
		raise SystemExit(f"classical_thrust_error_table: a published read of {hold.name} is missing")
	return cells | {(t, "RMSExy m"): float(ry.load(p)["rmse_xy"]) for t, p in fig8.items()}


def erred(k: str) -> dict:
	out = {}
	for task in C.TASKS:
		d = ry.load(C.read_path(k, "error", task))
		succ = 100 * (1 - d["lost"] / d["episodes"])
		if task == "hold":
			values = {"succ %": succ, "stable %": 100 * (1 - d["fails"] / d["episodes"]), "err °": d["err"], "tilt °": d["tilt"], "heading °": d["heading"], "pos m": d["pos"]}
		else:
			values = {"succ %": succ, "RMSExyz m": d["rmse3"], "RMSExy m": d["rmse_xy"], "tilt vs path °": d["tilt"], "heading °": d["heading"]}
		out |= {(task, c): v for c, v in values.items()}
	return out


def r3_arm(arm) -> dict:
	rows = []
	for s in arm.seeds:
		stem = plan.published_stem(arm, s)
		rows.append(published(Path(stem + "__all+pos-mocap__10s.yaml"), {t: Path(f"{stem}__track_all+pos-mocap_fig8_T{t}.yaml") for t in T.PERIODS}))
	return T.mean(rows)


def drones(k: str) -> list:
	"""Per task, over the 35 drones: how many keep fewer, as many or more flights with the error, how many fly further from the target, and the kept flights by the error's size and sign."""
	import numpy as np
	from wnn.control.tracking import SINK
	out = []
	for task in C.TASKS:
		old, new = (ry.load(C.read_path(k, c, task))["per_unit"] for c in C.CONDITIONS)
		lost, where = [n["lost"] - o["lost"] for o, n in zip(old, new, strict=True)], "pos" if task == "hold" else "rmse3"
		line = f"{task:5s} fewer kept on {sum(x > 0 for x in lost):2d}, more on {sum(x < 0 for x in lost):2d}, same on {sum(x == 0 for x in lost):2d} | further off on {sum(n[where] > o[where] for o, n in zip(old, new)):2d} of 35"
		if task != "hold":
			z = np.load(str(C.read_path(k, "error", task))[:-5] + ".npz")
			gone, c = z["sink"].reshape(35, 100, SINK)[:, :, 4] != 0, z["frac"]
			line += " | succ % for c in " + ", ".join(f"[{a:+.2f}, {b:+.2f}) {100 * (1 - gone[(c >= a) & (c < b)].mean()):.2f}" for a, b in ((-0.1, -0.05), (-0.05, 0.0), (0.0, 0.05), (0.05, 0.1)))
		out.append(line)
	return out


def table(columns: dict) -> list:
	"""columns: heading -> {(task, column): value}."""
	width = max(len(h) for h in columns) + 2
	return ["task  column         " + "".join(f"{h:>{width}s}" for h in columns)] + [f"{t:5s} {c:15s}" + "".join(f"{v[t, c]:{width}.{d}f}" for v in columns.values()) for t, c, d in COLUMNS]


def main():
	columns = {}
	for row in C.ROWS:
		columns[f"{row.label.split(' + ')[0]}, exact"] = published(C.published_path(row, "hold"), {t: C.published_path(row, t) for t in T.PERIODS})
		columns[f"{row.label.split(' + ')[0]}, error"] = erred(row.id)
	for story, name in zip(R3, ("R3-B 128 starts", "R3-B 10 s flights")):
		arm = plan.arm_of(story)
		columns[f"{name} n={len(arm.seeds)}"] = r3_arm(arm)
	print("CTRL-215: standard TEST, 35 drones x 100 flights per task. exact = the published row; error = its assumed hover command x (1 + c), the c of R3-B's flight. R3-B always carries c. PID = PID + tilt correction.")
	print("\n".join(table(columns)))
	for row in C.ROWS:
		print(f"\n{row.label}, with the error against without, drone by drone\n" + "\n".join(drones(row.id)))


if __name__ == "__main__":
	main()
