"""CTRL-88 fixtures (docs/ctrl88_mpcof_tuning_prereg.md §1.2, §1.6 R3). Builder = ctrl93/rowb_long.write_fixture
(THE TEST row-B builder); only the unit list differs. Always the standard: 10 s, ALLIN_POS_SENSOR=mocap.

  fix88.py val  <out_dir>                 the 20 CTRL-88 VAL units, cell `all` (§1.2)
  fix88.py test <out_dir> [--cell all]    the 35 TEST units (test88.py only; cell = a CTRL-83 panel cell for D3)
  fix88.py g0   <tmp_dir>                 gate G0: the 35-unit `all` fixture written here is byte-identical to the cached
                                          TEST row-B fixture ctrl93/data/fixtures/all+pos-mocap-087307d6_10s
VAL units are checked at every call: checked_val_unit_seeds (raw + K=5 pool disjointness from the 35 TEST units and the
base's train/test seeds), plus pool disjointness from the train/test/VAL units of every flown base seed 31337001..010,
and none in the report-only range 99990101..99990400.
"""
import argparse, filecmp, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__))
CTRL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CTRL, "ctrl93"))
sys.path.insert(0, os.path.join(CTRL, "ctrl83"))
sys.path.insert(0, "/Users/lacg/wnn/scripts")

VAL_BASE = 31337088
N_VAL = 20
VAL_UNITS = list(range(1761778187, 1761778207))
TEST_UNITS = list(range(99990101, 99990136))
SECONDS = 10.0
CACHED_TEST_FIXTURE = os.path.join(CTRL, "ctrl93", "data", "fixtures", "all+pos-mocap-087307d6_10s")


def require_mocap():
	os.environ.setdefault("ALLIN_POS_SENSOR", "mocap")
	if os.environ["ALLIN_POS_SENSOR"] != "mocap":
		sys.exit(f"fix88: ALLIN_POS_SENSOR={os.environ['ALLIN_POS_SENSOR']} — CTRL-88 is all-in + pos sensor mocap only")


def checked_val_units():
	from wnn.seeds import resolve_seed_set
	from wnn.control.val_units import checked_val_unit_seeds, val_unit_seeds, _pools
	s = resolve_seed_set(base=VAL_BASE, run_index=0)
	args = types.SimpleNamespace(val_units=N_VAL, test_seeds=TEST_UNITS, test_seed=None, num_eval_folds=5)
	units = checked_val_unit_seeds(args, s)
	if units != VAL_UNITS:
		sys.exit(f"fix88: derived VAL units {units[0]}..{units[-1]} != the pre-registered {VAL_UNITS[0]}..{VAL_UNITS[-1]}")
	if any(99990101 <= u <= 99990400 for u in units):
		sys.exit("fix88: a VAL unit falls in the report-only range")
	flown = []
	for b in range(31337001, 31337011):
		o = resolve_seed_set(base=b, run_index=0)
		flown += [o.train, o.test] + val_unit_seeds(o.val, N_VAL)
	both = _pools(units, 5) & _pools(flown, 5)
	if both:
		sys.exit(f"fix88: VAL pool seeds overlap the flown s1-s10 train/test/VAL pools: {sorted(both)[:5]}")
	return units


def write(cell, out_dir, units):
	require_mocap()
	import rowb_long as RL
	RL.write_fixture(cell, SECONDS, out_dir, units=units)
	units = TEST_UNITS if units is None else units
	n = len([f for f in os.listdir(out_dir) if f.startswith("unit_")])
	if n != len(units):
		sys.exit(f"fix88: {out_dir} holds {n} unit files, expected {len(units)}")
	print(f"[fix88] {cell} {SECONDS:g}s mocap: {len(units)} units {units[0]}..{units[-1]} -> {out_dir}", flush=True)


def g0(tmp):
	write("all", tmp, None)
	names = sorted(f for f in os.listdir(CACHED_TEST_FIXTURE) if f.startswith("unit_"))
	mine = sorted(f for f in os.listdir(tmp) if f.startswith("unit_"))
	if names != mine:
		sys.exit(f"G0 FAIL: unit file sets differ ({len(names)} cached vs {len(mine)})")
	_, mismatch, errors = filecmp.cmpfiles(CACHED_TEST_FIXTURE, tmp, names, shallow=False)
	if mismatch or errors:
		sys.exit(f"G0 FAIL: {len(mismatch)} files differ, {len(errors)} unreadable: {(mismatch + errors)[:3]}")
	print(f"[fix88] G0 ok: {len(names)} unit files byte-identical to {CACHED_TEST_FIXTURE}", flush=True)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("cmd", choices=("val", "test", "g0"))
	ap.add_argument("out_dir")
	ap.add_argument("--cell", default="all")
	o = ap.parse_args()
	if os.path.exists(o.out_dir) and os.listdir(o.out_dir):
		sys.exit(f"fix88: {o.out_dir} is not empty — refusing to mix fixtures")
	if o.cmd == "val":
		write("all", o.out_dir, checked_val_units())
	elif o.cmd == "test":
		write(o.cell, o.out_dir, None)
	else:
		g0(o.out_dir)


if __name__ == "__main__":
	main()
