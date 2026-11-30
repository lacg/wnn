# IDS-84 — unswr Fuzzers: why cut E trails RF raw (30/11/2026)

This doc is VAL / TRAIN only. TEST was never scored. No flows were created and no running flow was touched.
The raw outputs are in `logs/ids/ids_fuzzers/`, which is git-ignored; the scripts are in the same folder.

It continues `docs/ids_unswr_gap_e_vs_rf.md` (IDS-77). That doc found the gap is Fuzzers recall on
non-duplicate rows (the "S" stratum).

## 1. The encoding is not the bottleneck (`stratum.log`)

| model (VAL)                 | F1            | FPR         | Fuzzers recall | Fuzzers recall (S) |
|-----------------------------|---------------|-------------|----------------|--------------------|
| RF raw top-20 (3 seeds)     | 96.17–96.26   | 0.26–0.31   | 70.0–73.9      | 68.3–72.4          |
| RF on cut-E buckets (3)     | 96.06–96.11   | 0.31–0.36   | 72.6–77.0      | 71.0–75.1          |
| WNN E, GA winners 7591–7593 | (production)  |             | 61.0–62.8      | 61.3–64.2          |

An RF trained on the same cut-E bucketed inputs the WNN sees nearly matches RF raw on F1 (−0.1 pp).
It actually recalls **more** Fuzzers rows. So the information the WNN needs is present in the encoded
bits. The roughly 10-point Fuzzers recall gap is in how the WNN uses the bits, not in the cuts.

## 2. Neuron view (`neuron_view.log`, E genomes 7592/7593, TERNARY readout)

For the 101 S-stratum Fuzzers rows that RF catches and E misses:
- **Attack cluster:** 0.89 of its neurons read TRUE.
- **Benign cluster:** 0.90 of its neurons read TRUE.

That is the same pattern as benign S rows, where both clusters sit at about 0.91 TRUE.

For contrast, benign rows outside S have benign 0.996 / attack 0.007. On the hard rows, both clusters
fire, so the vote is decided by a few neurons. Which feature group a neuron reads (ttl vs no-ttl)
makes no difference.

These Fuzzers rows land on addresses that benign traffic has also written, which is the conflict
case. RF separates them through deep interactions. A single-layer 80-bit neuron sees each address
written TRUE by both classes.

## 3. Encoding gate (`gate_enc.*`): 5 random 2×250×80 draws per encoding, one training pass, VAL

| arm      | bits | F1 (VAL)     | ΔF1    | F1 wins | FPR   | ΔFPR   | FPR lower | Fuzzers rec |
|----------|------|--------------|--------|---------|-------|--------|-----------|-------------|
| cutE     | 1104 | 95.642±0.079 |  0.000 | —       | 0.305 |  0.000 | —         | 66.0        |
| cap64    |  894 | 95.446±0.086 | −0.196 | 0/5     | 0.332 | +0.028 | 1/5       | 65.8        |
| fuzS+64  | 1149 | 95.651±0.037 | +0.009 | 2/5     | 0.316 | +0.011 | 2/5       | 67.2        |
| fuzS+128 | 1204 | 95.677±0.096 | +0.035 | 3/5     | 0.309 | +0.005 | 2/5       | 66.9        |
| mdl      | 1170 | 95.574±0.066 | −0.068 | 1/5     | 0.268 | −0.036 | 5/5       | 61.9        |

The draw-to-draw SD is about 0.07 pp, so any difference under 0.1 pp is noise.
- **Adding Fuzzers-targeted cuts** (`fuzS+64`, `fuzS+128`): noise.
- **Capping at 64 bits:** worse.
- **`mdl`:** the only consistent direction, and it trades F1 for FPR. A threshold move gives the same trade.

## 4. Connectivity gate (`gate_conn.*`)

- **Reallocation and coarsening on 3 E genomes** (base F1 95.681):
  - `realloc_uniform_0.25`: +0.064 (2/3 wins).
  - `realloc_uniform_0.5`: +0.006.
  - `realloc_time`, `coarsen_2`, `coarsen_4`: −0.05 to −0.21.
- **Random-draw variants on 5 draws** (vs bit-uniform, F1 95.642):
  - `sqrt`: +0.034 (3/5 wins).
  - feature-uniform: −0.20 (0/5).
  - Focused on Fuzzers features: `focused8` −0.92, `focused4` −2.71 (FPR 0.95).

Packing neurons onto the Fuzzers-relevant features hurts.

## Verdict

**No cut or connectivity lever is worth a GA A/B against E.** The best candidates (`fuzS+128`,
`realloc_uniform_0.25`, `sqrt`) are all within about 1 draw SD of their reference. Sections 1–2 locate
the gap in the model: on the hard Fuzzers rows, both clusters' neurons fire on addresses shared with
benign traffic.

That points to a semantic lever: the abstaining wide-neuron group (IDS-77 lever 1) or per-cluster vote
share. It does not point to more input bits. Per CLAUDE.md, a new neuron semantics is a design
discussion with Luiz before any code.

`mdl` is the only consistent signal, and it is an FPR-for-F1 trade. It would go to experiment-design
before any flow.
