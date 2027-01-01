"""The ordinary day's table (day_table.py; CTRL-219, Luiz 29/12/2026): its rows in printed order, its column set and its footer. Every read is the one TEST read of
ordinary_day/read.py. A new arm: add its line here; it has no row until a seed of it is read in full. One that Luiz wants out of the tables: move its line to DAY_DROPPED, so that
its dashboard pages keep their numbers."""
from wnn.control_bench.tables.constants import ONE_HOLD_COLS, ONE_REFERENCE
from wnn.control_bench.tables.day_row import CLASSICAL, R3, RIVAL, DayRow

DAY_TILT_STABLE = "tilt stable %"
DAY_HOLD_COLS = tuple(x for c in ONE_HOLD_COLS for x in ((c, DAY_TILT_STABLE) if c == "stable %" else (c,)))
# The classical rows are the paper versions frozen by their tuning score in docs/ctrl220_sideways_integral_prereg.md section 8.
DAY_ROWS = (
	DayRow(f"{ONE_REFERENCE} (CTRL-220)", CLASSICAL, "ctrl220", "mpcof_with"),
	DayRow("R3-B both sets + path lean (CTRL-227)", R3, "ctrl227", "ctrl227r3bfqld_s{s}_15k"),
	DayRow("R3-B path lean weight 1.5 (CTRL-232)", R3, "ctrl232", "ctrl232r3bfqlhd_s{s}_15k"),
	DayRow("R3-B path lean weight 2 (CTRL-233)", R3, "ctrl233", "ctrl233r3bfqltd_s{s}_15k"),
	DayRow("PID tuned (CTRL-220)", CLASSICAL, "ctrl220", "pid_with"),
	DayRow("PID + tilt correction (CTRL-220)", CLASSICAL, "ctrl220", "pidabp_with"),
	DayRow("Geometric tuned (CTRL-220)", CLASSICAL, "ctrl220", "geometric_without"),
	DayRow("LQI untuned (CTRL-219)", CLASSICAL, "ctrl219", "lqi"),
	DayRow("MLP 2×555 (CTRL-219)", RIVAL, "ctrl219", "mlpdayc5_s{s}"),
	DayRow("SF-PPO 3×256 (CTRL-219)", RIVAL, "ctrl219", "mlpdayr_s{s}"),
	DayRow("DWC 2×1024 (CTRL-229)", RIVAL, "ctrl229", "mlpdayb1_s{s}"),
	DayRow("DWC 2×16384 + robust (CTRL-230)", RIVAL, "ctrl230", "mlpdayb1x_s{s}"))
# Not in any table; the dashboard still shows their own flows' reads.
DAY_DROPPED = (
	DayRow("R3-B on the ordinary day (CTRL-219)", R3, "ctrl219", "ctrl219r3bd_s{s}_15k"),
	DayRow("R3-B tilt and heading cuts (CTRL-216)", R3, "ctrl216", "ctrl216r3bfd_s{s}_15k"),
	DayRow("R3-B position cuts (CTRL-208)", R3, "ctrl208", "ctrl208r3bqd_s{s}_15k"),
	DayRow("R3-B 15 s flights (CTRL-221)", R3, "ctrl221", "ctrl221r3bdl_s{s}_15k"),
	DayRow("R3-B 15 s flights, sideways sum (CTRL-221)", R3, "ctrl221", "ctrl221r3bds_s{s}_15k"),
	DayRow("R3-B both sets of cuts (CTRL-223)", R3, "ctrl223", "ctrl223r3bfqd_s{s}_15k"),
	DayRow("R3-B both sets + turn-rate cuts (CTRL-224)", R3, "ctrl224", "ctrl224r3bfqgd_s{s}_15k"),
	DayRow("R3-B both sets + strict calm (CTRL-225)", R3, "ctrl225", "ctrl225r3bfqcd_s{s}_15k"),
	DayRow("R3-B both sets + calm weight 3 (CTRL-226)", R3, "ctrl226", "ctrl226r3bfqwd_s{s}_15k"),
	DayRow("R3-B path lean + calm weight 2 (CTRL-231)", R3, "ctrl231", "ctrl231r3bfqmd_s{s}_15k"))
DAY_TITLE = ("THE controller table, on the ordinary day: one row per arm, hold and figure-8 together, mocap sensing. TEST: 35 drones x 100 flights per seed; "
	"a cell is the mean over the arm's n seeds")
DAY_NOTES = (
	"The ordinary day is drawn new for each flight: mass ±10 %, inertia ±20 %, thrust ±5 % shared by the four motors plus ±3 % per motor, motor speed ±3 % shared plus ±2 % per motor, "
	"reaction torque and motor lag ±20 % shared plus ±5 % per motor, centre of gravity ±2 mm forward and sideways, drag ±13.6 % forward and ±14.3 % sideways, command delay 8 to 12 ms, "
	"a battery that starts at 3.45 to 4.20 V. Motor wear takes 0 to 15 % of the thrust, per motor; on TEST it is drawn once per drone.",
	"Every row, the classical ones too, reads a wrong attitude that stays the same through a flight: roll 0.3° on average, spread 0.8°, at most 1.8°; pitch spread 0.6°, at most 1.5°; "
	"heading spread 6°, at most 10°. The velocity it reads is wrong too: spread 0.02 m/s forward and sideways; upward 0.05 m/s off on average.",
	"No row can see its heading error, and that error counts in the 5° of stable %. So stable % is low for every row. tilt stable % is the same rule on the tilt alone, without the heading.",
	"Training and TEST use the same ranges, on different drones. The numbers hold for drones inside these ranges and say nothing about drones outside them.",
	"succ % = never more than 1 m off. stable % = ended the hold within 5° of level; fails = the flights that did not. err / tilt / heading: a perfect hover is 0. pos m = hold, every flight. "
	"RMSExyz = figure-8 distance from the path, MEDxyz = its plain mean, RMSExy = seen from above; all three over the flights that succeeded. tilt vs path / heading: a perfect drone is 0.",
	"KB full = the whole memory in flash: a WNN row with its addresses and wiring, an MLP or SF-PPO its parameters, a DWC its circuit. training = mean wall-clock time of one seed. n = the seeds read in full. ? = not measured yet, or not known. – = none.",
	"R3-B learns from the reward alone, no teacher, on 5 s training flights. CTRL-227, the R3-B base, has more cuts on the roll, pitch, heading and sideways position-error inputs, and a reward for the lean the path needs.",
	"MPCOF and PID tuned: gains chosen on the ordinary day, on 20 other drones, with a sideways sum. Geometric tuned: the same tuning, which chose no sideways sum. PID + tilt correction: the old gains; only the gain of its sideways sum was chosen.")
DAY_DROPPED_NOTE = ("CTRL-219 is R3-B without the added cuts; CTRL-216 (tilt and heading) and CTRL-208 (sideways position) each add one set, CTRL-223 adds both, CTRL-224 adds turn-rate cuts to CTRL-223, CTRL-225 makes CTRL-223's reward stricter on turning when the path needs no turn, CTRL-226 makes that reward weigh 3 instead of 1, CTRL-231 makes it weigh 2 on CTRL-227. The two CTRL-221 rows are "
	"CTRL-219 on 15 s training flights, one without and one with a running sum of the sideways position error as an input.")   # on the dashboard's pages only
