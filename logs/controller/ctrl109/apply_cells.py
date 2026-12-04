"""CTRL-109: add the TRL2R / TRPL2 scorer ids to ctrl83/cells.py EXTRA_WNN (the committed lines in cells_entries.txt),
inserted right after the l2bnmp_mocap_trl2 entry. Atomic (tmp file + os.replace), so a concurrent `import cells` sees
either the old or the new file. The driver calls it only after the CTRL-108 jobs (which import cells.py) have exited.

	apply_cells.py check   -> 'APPLIED' | 'PENDING' (anchor found once, entries absent, the patched text compiles); else exit 1
	apply_cells.py apply   -> writes the patched cells.py (no-op when already applied)
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = os.path.join(HERE, "..", "ctrl83", "cells.py")
ANCHOR = '\t"l2bnmp_mocap_trl2": f"C-S2-d_wposx2_a{_C107_ABI}_rf_c200_dc_biasin_ms01_P_both_L1_yld_gt_l2bnmp_mocap_trl2_full_s{{s}}",\n'


def patched(text: str, entries: str) -> str:
	if entries in text:
		return text
	if text.count(ANCHOR) != 1:
		sys.exit(f"apply_cells: the trl2 anchor occurs {text.count(ANCHOR)} times in cells.py (need exactly 1)")
	return text.replace(ANCHOR, ANCHOR + entries)


def main(mode: str) -> None:
	with open(CELLS) as f:
		text = f.read()
	with open(os.path.join(HERE, "cells_entries.txt")) as f:
		entries = f.read()
	new = patched(text, entries)
	compile(new, CELLS, "exec")
	if mode == "check":
		print("APPLIED" if new == text else "PENDING")
		return
	if mode != "apply":
		sys.exit("usage: apply_cells.py check|apply")
	if new == text:
		print("APPLIED (already)")
		return
	tmp = CELLS + ".c109tmp"
	with open(tmp, "w") as f:
		f.write(new)
	os.replace(tmp, CELLS)
	print("APPLIED")


if __name__ == "__main__":
	main(sys.argv[1] if len(sys.argv) > 1 else "")
