"""CTRL-168 B1 (Luiz D3, 20/12): the DAgger fit's learning-rate grid and its POOLED VAL pick.

GRID (index = config id; 0 = the paper's actor learning rate with the MLP rival's 4 epochs per round):
  0: lr 3e-4, 4 epochs   1: lr 3e-4, 16 epochs   2: lr 1e-3, 4 epochs   3: lr 1e-3, 16 epochs
PROTOCOL: s1-s3 train all four configs and score each on the run's 20 VAL units (VAL only, never TEST). The pick is
POOLED over s1-s3 (one config then carries to s4-s30, trained alone), deterministic, lexicographic on the pooled VAL:
  1. fewest fails summed over s1-s3 (episodes not stable, 3 x 20 units x 100 episodes per config);
  2. lowest attitude err (deg), the mean of the three per-seed VAL means;
  3. lowest steady err (deg), same pooling;
  4. lowest config index (the paper's learning rate first).
This is the MLP rival's VAL rule (rivals/mlp_trainer.select), pooled. TEST is read for the PICKED config only: s1-s3
deploy that config's head (the other three heads stay on disk, never scored on TEST), so no best-of-4 on TEST.

LARGE (CTRL-181, Luiz 23/12/2026: "just the standard and the largest"; arm b1x, its own row beside the default b1): ONE
declared config, no search: the DWC paper's largest circuit (16,384 LUTs per layer, 255 bits, second interconnect random and
fixed, their Sec. 5.1) with the MLP rival's robust input scaling. Declared after the pilot's TEST rows were seen. lr / epochs =
config 2, level with the pilot's VAL pick at a quarter of its steps."""

from __future__ import annotations

GRID = (dict(lr=3e-4, epochs=4), dict(lr=3e-4, epochs=16), dict(lr=1e-3, epochs=4), dict(lr=1e-3, epochs=16))
PAPER = 0
LARGE = (dict(lr=1e-3, epochs=4, sizes=(16384, 16384), bits=255, norm="robust", fixed_layers=(1,)),)
GRIDS = {"b1": GRID, "b1x": LARGE}
FIT_KEYS = ("lr", "epochs")          # the rest of a config are DwcConfig fields
GRID_SEEDS = (1, 2, 3)
RULE = "pooled VAL over s1-s3: fewest summed fails, then lowest mean err, then lowest mean steady, then lowest index"


def pooled(val_rows_by_seed: dict) -> list:
	"""[(index, fails, err, steady)] per config from {seed: [row(hp, val=dict(fails, err, steady))]} over GRID_SEEDS."""
	missing = [s for s in GRID_SEEDS if s not in val_rows_by_seed]
	if missing:
		raise ValueError(f"dwc hp pick: VAL rows missing for seeds {missing} (the grid must fly s1-s3 first)")
	out = []
	for i in range(len(GRID)):
		rows = [next((r["val"] for r in val_rows_by_seed[s] if int(r["hp"]) == i), None) for s in GRID_SEEDS]
		if any(r is None for r in rows):
			raise ValueError(f"dwc hp pick: config {i} lacks a VAL row on some of s1-s3")
		k = len(rows)
		out.append((i, sum(int(r["fails"]) for r in rows), sum(r["err"] for r in rows) / k, sum(r["steady"] for r in rows) / k))
	return out


def pick(val_rows_by_seed: dict) -> int:
	return min(pooled(val_rows_by_seed), key=lambda t: (t[1], t[2], t[3], t[0]))[0]
