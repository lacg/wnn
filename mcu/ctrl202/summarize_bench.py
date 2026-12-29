"""CTRL-202: per-case numbers from run_bench.sh's outputs. One region per tick; a window = 10 ticks = 10 ms = one decision.

Measured: instructions, soft-double calls, flash bytes (linker symbols), RAM, mismatches. Estimated: time, at 1.5 cycles
per instruction (CTRL-51's figure for an M4F; an M7 is not modelled, the 480 MHz column just scales the clock)."""
import argparse
import re
from pathlib import Path

import numpy as np

CPI = 1.5
EPISODE_TICKS = {"hold": 10_000, "fig8_3.5": 15_000, "nominal": 2_000, "upset": 2_000, "flip": 2_000}
# symbols that are the replay, not the controller (constants of the other rows, checks, the inner loop)
HARNESS = re.compile(r"^(tick|run|init|init_rate|replay|main|start|report|millionths|differ|check_pwm|fill|fired_word|io_|sh_|put_|stack_|state_bytes|"
                     r"Reset_Handler|vectors|euler_f32|wnn_ratefw_(fly|step|init|set_anchor|hover_pwm|integ|err)|rival_rate_gains|rate_gains|mahony|wnn_attitude|"
                     r"mpcof_quat_to_euler|quat_to_euler|outer_init|outer_from|mpcof_init|mpcof_row_init|pid_row_init|fair_row_init|init_pid|init_geometric|cdhat_init|wnn_init)")
LIBRARY = re.compile(r"^(__aeabi|__|_)|^(sqrt|asin|acos|cos|sin|tan|atan|atan2|sqrtf|cosf|atan2f|mem|str)")


def regions(path: Path):
	r = np.loadtxt(path, dtype=np.int64)
	return r[1:] - [r[0, 0], 0, 0, 0]


def flash(path: Path):
	"""(tables, controller code) in bytes of flash, the replay and the C library apart."""
	tables = code = lib = 0
	for line in path.read_text().splitlines():
		p = line.split()
		if len(p) != 8 or p[3] not in ("FUNC", "OBJECT") or not p[6].isdigit() or int(p[1], 16) >= 0x20000000:
			continue
		size, name = int(p[2], 0), p[7]
		if HARNESS.match(name):
			continue
		if LIBRARY.match(name):
			lib += size
		elif p[3] == "OBJECT":
			tables += size
		else:
			code += size
	return tables, code, lib


def read(out: Path, case: str) -> dict:
	log = dict(re.findall(r"^(\w+)\t(\d+)", (out / f"{case}.log").read_text(), re.M))
	r = regions(out / f"{case}.regions")
	win = r[: len(r) // 10 * 10].reshape(-1, 10, 4)
	total = win.sum(axis=1)
	tables, code, lib = flash(out / f"{case}.syms")
	worst = total[:, 0].max()
	# The first window of an episode starts from an empty state (R3-B then looks everything up once): kept apart.
	per_flight = EPISODE_TICKS[next(k for k in EPISODE_TICKS if case.endswith(k))] // 10
	flying = np.arange(len(total)) % per_flight != 0
	return dict(case=case, mean=total[:, 0].mean(), p99=np.percentile(total[:, 0], 99), worst=worst, fly=total[flying, 0].max(), dec=win[:, 0, 0].mean(), dec_max=r[:, 0].max(),
	            hold=win[:, 1:, 0].mean(), soft=total[:, 1].mean(), soft_max=total[:, 1].max(), tables=tables, code=code, lib=lib,
	            ram=int(log["STATE_BYTES"]), stack=int(log["STACK_PEAK_BYTES"]), bad=int(log["BAD_PWM_TICKS"]), ticks=int(log["TICKS"]),
	            sp=int(log["MAX_SETPOINT_DIFF_MICRO"]), pwm=int(log["MAX_PWM_DIFF_MICRO"]), qp=int(log.get("QP_DECISIONS", 0)))


def line(d: dict) -> str:
	us = [CPI * d["mean"] / f for f in (168, 480)] + [CPI * d["dec_max"] / f for f in (168, 480)]
	return (f"{d['case']:<30}|{d['mean']:>9.0f} {d['p99']:>9.0f} {d['fly']:>9.0f} {d['worst']:>9.0f} |{d['dec']:>8.0f} {d['dec_max']:>8.0f} {d['hold']:>6.0f} |{d['soft']:>6.0f} {d['soft_max']:>6.0f} |"
	        f"{us[0]:>6.0f} {us[1]:>5.0f} {us[2]:>6.0f} {us[3]:>5.0f} |{d['tables'] / 1024:>7.1f} {d['code'] / 1024:>5.1f} {d['lib'] / 1024:>5.1f} |{d['ram']:>6} {d['stack']:>5} |"
	        f"{d['bad']:>7}/{d['ticks']} {d['sp']:>3} {d['pwm']:>3} {d['qp']:>4}")


def main():
	ap = argparse.ArgumentParser(description=__doc__)
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--match", default="")
	o = ap.parse_args()
	print(f"{'case':<30}|{'win mean':>9} {'p99':>9} {'worst fly':>9} {'worst':>9} |{'decide':>8} {'max tick':>8} {'hold':>6} |{'softD':>6} {'max':>6} |{'us168':>6} {'480':>5} {'tick168':>6}{'480':>5} |{'tabKB':>7} {'code':>5} {'libKB':>5} |{'RAM':>6} {'stack':>5} | bad pwm/ticks usp upwm qp")
	for f in sorted(o.out.glob("*.regions")):
		if o.match in f.stem:
			print(line(read(o.out, f.stem)))


if __name__ == "__main__":
	main()
