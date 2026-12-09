# WNN-11 connectivity diagnostic: feature spread of controller output neurons

Date 09/12/2026. Read-only analysis (no retrain, no source change). Script: `/tmp/wnn11/conn_diag.py` + `/tmp/wnn11/report.py` (not committed).

## What was analysed

| arm | run | genome analysed | output neurons (4 banks) |
|---|---|---|---|
| base `..._trpl2h5otb10_full` | s1 | NEURONS#1 | 256 (64/bank) |
| base | s2 | NEURONS#2 | 432 (108/bank) |
| base | s3 | GRID#0 | 256 (64/bank) |
| n512 `..._trpl2h5otb10n512_full` | s1 | GRID#0 | 512 (128/bank) |
| n512 | s2 | GRID#2 | 512 (128/bank) |

- Source: `logs/controller/ctrl48/<tag>_winner.yaml.gz`, `best_genome`. Each run's log has `[save-winner] best_genome = pop[0] = the published HEADLINE genome ...`, so this genome is the published headline, and it carries its trained cells. No retrain was needed.
- n512 s3 was still flying and has no winner yet, so it is excluded.
- Memory occupancy was **measured**. The TRUE-cell totals per run (268010 / 435299 / 260064 / 468616 / 538802) exactly match `experiments/h743_keys.json` `true_keys`.
- Geometry:
  - 37 features x 10 thermometer bits = a 370-bit frame. Output neurons have 24 bits, `sn=0`, `output_full_window=False`, so each neuron sees the current frame only.
  - Bank = n / levels, in the order T, p, q, r.
  - The address is MSB-first: connection i is address bit 23-i (`neuron_memory.rs::address_over`).
  - Dropped as constant: tgt_r, tgt_p, tgt_y. They are encoded, but no neuron reads them.
- Memory mode is BINARY (IDS-style 1-bit, as the recipe uses `--memory-mode BINARY`). Only TRUE cells are stored, and all stored values = 1. A cell trained FALSE cannot be told apart from an unwritten one. So "written" below means **TRUE addresses**. Addresses visited but labelled FALSE are not counted, which makes W/R a lower bound on visited addresses.
- Thresholds are not saved in the checkpoint. Reachability assumes the thermometer ladder is monotone in bit index. This is validated empirically: **100.0% of written addresses in all 5 runs are legal thermometer codes in ascending-index order (1..1 0..0 per feature)**, versus 2.6% under the reversed order.

## Headline caveat: the connectivity in these winners was NOT optimised

- The recipe runs `--skip-stages connections,bits,memory`.
- The grid "expand" candidates are fresh `RecurrentArchGenome.random` draws (`controller_grid_search.py::_make_variant`), and the NEURONS stage only resizes the output layer.
- So each neuron's connectivity is the random `spread` initial draw (`conn_policy_min 2`) passed through the axis receptive-field projection (`receptive_fields.rs`, rf_cross 0.2). The only "selection" is best-of-~55 random whole-genome draws.
- The data confirm this:
  - **Every one of the 1968 neurons has exactly 20 in-family bits and 4 cross bits.** floor(0.2 x 24) = 4, so the cross budget is always fully spent.
  - **All co-occurrence lifts are 1.00 +/- 0.05.** The few >1.1 lifts are low-support (10-20%) noise and do not repeat across arms.
- Section 4 therefore measures the sampler, not GA selection. It is **not** a valid source for a correlation table. A correlation signal would need a run with the connections stage enabled, or a data-side correlation measured from feature traces.
## 1. Per run x bank summary

Columns: nrn = neurons in bank; feat/nrn = distinct features per neuron mean/med/max; inFam = share of the 24 bits on in-family features; log2R = log2 reachable addresses = sum_f log2(bits_f+1), mean/med/min/max (vs 24 for 2^24); W = TRUE addresses written per neuron mean/med/max; W/R = written / reachable (median over neurons); W/2^24 (median); obsP = mean over (neuron,feature) of distinct observed thermometer sub-patterns / (bits_f+1); log2O = log2 of the product over features of observed sub-patterns (marginal-observed box), median; W/O = written / that box (median).

```
run      bank  nrn |       feat/nrn | inFam |  log2R mean/med/min/max |     W mean/med/max |      W/R |   W/2^24 |  obsP | log2O |      W/O
base_s1  T      64 | 10.59/11.0/ 11 |  0.83 |  16.9/ 16.9/ 15.5/ 17.5 |   1420/  687/11496 | 5.89e-03 | 4.09e-05 |  0.90 |  15.7 | 1.61e-02
base_s1  p      64 | 14.22/14.0/ 16 |  0.83 |  19.3/ 19.4/ 17.9/ 20.5 |    936/  601/ 4043 | 1.09e-03 | 3.58e-05 |  0.90 |  17.2 | 3.78e-03
base_s1  q      64 | 14.75/15.0/ 17 |  0.83 |  19.6/ 19.7/ 17.8/ 20.9 |   1008/  658/ 4692 | 6.47e-04 | 3.92e-05 |  0.92 |  17.8 | 2.96e-03
base_s1  r      64 |  6.89/ 7.0/  7 |  0.83 |  12.7/ 12.8/ 12.2/ 12.8 |    824/  838/ 2212 | 1.20e-01 | 5.00e-05 |  0.96 |  12.7 | 1.36e-01
base_s1  ALL   256 | 11.61/11.5/ 17 |  0.83 |  17.1/ 17.7/ 12.2/ 20.9 |   1047/  714/11496 | 2.05e-03 | 4.25e-05 |  0.92 |  15.8 | 8.71e-03
base_s2  T     108 | 10.67/11.0/ 11 |  0.83 |  16.9/ 17.1/ 15.6/ 17.6 |   1293/  906/ 6063 | 6.90e-03 | 5.40e-05 |  0.94 |  16.2 | 1.32e-02
base_s2  p     108 | 14.48/14.0/ 17 |  0.83 |  19.5/ 19.4/ 17.9/ 20.9 |    946/  554/ 7723 | 8.00e-04 | 3.30e-05 |  0.91 |  17.3 | 4.19e-03
base_s2  q     108 | 14.63/15.0/ 17 |  0.83 |  19.5/ 19.5/ 17.6/ 20.9 |   1004/  616/ 5143 | 8.01e-04 | 3.67e-05 |  0.92 |  17.3 | 3.90e-03
base_s2  r     108 |  6.89/ 7.0/  7 |  0.83 |  12.7/ 12.8/ 12.3/ 12.8 |    787/  804/ 2329 | 1.19e-01 | 4.79e-05 |  0.97 |  12.8 | 1.29e-01
base_s2  ALL   432 | 11.67/11.5/ 17 |  0.83 |  17.1/ 17.6/ 12.3/ 20.9 |   1008/  668/ 7723 | 2.42e-03 | 3.98e-05 |  0.93 |  15.9 | 9.36e-03
base_s3  T      64 | 10.50/11.0/ 11 |  0.83 |  16.7/ 16.9/ 14.9/ 17.5 |   1314/  796/ 8296 | 5.46e-03 | 4.74e-05 |  0.94 |  15.8 | 1.58e-02
base_s3  p      64 | 14.52/15.0/ 17 |  0.83 |  19.4/ 19.3/ 17.3/ 20.7 |    968/  550/ 5007 | 8.70e-04 | 3.28e-05 |  0.92 |  17.5 | 3.95e-03
base_s3  q      64 | 14.41/14.0/ 17 |  0.83 |  19.4/ 19.3/ 17.3/ 20.9 |   1038/  786/ 4559 | 1.05e-03 | 4.68e-05 |  0.93 |  17.7 | 4.02e-03
base_s3  r      64 |  6.92/ 7.0/  7 |  0.83 |  12.7/ 12.8/ 12.2/ 12.8 |    744/  664/ 2409 | 9.71e-02 | 3.96e-05 |  0.96 |  12.7 | 1.10e-01
base_s3  ALL   256 | 11.59/11.0/ 17 |  0.83 |  17.1/ 17.4/ 12.2/ 20.9 |   1016/  670/ 8296 | 2.79e-03 | 3.99e-05 |  0.93 |  15.9 | 8.56e-03
n512_s1  T     128 | 10.62/11.0/ 11 |  0.83 |  16.9/ 17.0/ 14.8/ 17.6 |   1243/  790/ 7476 | 5.98e-03 | 4.71e-05 |  0.94 |  15.9 | 1.30e-02
n512_s1  p     128 | 14.55/15.0/ 17 |  0.83 |  19.5/ 19.5/ 17.6/ 20.9 |    890/  636/ 4458 | 7.82e-04 | 3.79e-05 |  0.91 |  17.1 | 4.71e-03
n512_s1  q     128 | 14.45/14.0/ 17 |  0.83 |  19.4/ 19.3/ 17.1/ 20.9 |    835/  551/ 2998 | 8.11e-04 | 3.28e-05 |  0.92 |  17.3 | 3.92e-03
n512_s1  r     128 |  6.84/ 7.0/  7 |  0.83 |  12.7/ 12.8/ 12.1/ 12.8 |    694/  686/ 2298 | 1.01e-01 | 4.09e-05 |  0.96 |  12.6 | 1.14e-01
n512_s1  ALL   512 | 11.62/11.0/ 17 |  0.83 |  17.1/ 17.5/ 12.1/ 20.9 |    915/  644/ 7476 | 2.50e-03 | 3.84e-05 |  0.92 |  15.9 | 9.57e-03
n512_s2  T     128 | 10.57/11.0/ 11 |  0.83 |  16.8/ 17.0/ 15.0/ 17.5 |   1361/  674/ 9120 | 6.72e-03 | 4.02e-05 |  0.95 |  16.1 | 1.24e-02
n512_s2  p     128 | 14.41/14.5/ 17 |  0.83 |  19.4/ 19.4/ 17.2/ 20.9 |   1036/  782/ 4465 | 1.15e-03 | 4.66e-05 |  0.93 |  17.3 | 4.48e-03
n512_s2  q     128 | 14.48/14.0/ 17 |  0.83 |  19.4/ 19.5/ 17.5/ 20.9 |   1064/  714/ 6565 | 1.11e-03 | 4.26e-05 |  0.92 |  17.3 | 4.17e-03
n512_s2  r     128 |  6.88/ 7.0/  7 |  0.83 |  12.7/ 12.8/ 12.3/ 12.8 |    749/  709/ 2273 | 1.12e-01 | 4.23e-05 |  0.97 |  12.7 | 1.13e-01
n512_s2  ALL   512 | 11.58/11.0/ 17 |  0.83 |  17.1/ 17.5/ 12.3/ 20.9 |   1052/  726/ 9120 | 2.94e-03 | 4.32e-05 |  0.94 |  16.1 | 9.67e-03
```

Validity check: 100.0% of written TRUE addresses in every run are legal thermometer codes in ascending-threshold-index order (bits 1..1 0..0 per feature); no negative/padded or duplicate connections in any genome.

## 2. Bits per (neuron, feature) histogram (pooled per arm)

Count of (neuron, feature) pairs whose neuron holds exactly k of that feature's 10 thermometer bits; last col = mean k.

```
arm    bank |     1     2     3     4     5     6     7     8     9    10 | mean k
base ( T    |  1058   451   482   345   126    34     4     2     0     0 | 2.26
base ( p    |  1884   958   410   123    26     2     0     0     0     0 | 1.66
base ( q    |  1952   944   402   122    26     0     0     0     0     0 | 1.64
base ( r    |   896    25     5    19    98   199   198   144    35     9 | 3.48
base ( ALL  |  5790  2378  1299   609   276   235   202   146    35     9 | 2.06
n512 ( T    |  1130   513   530   357   132    40    10     0     0     0 | 2.27
n512 ( p    |  2082  1019   439   138    25     5     0     0     0     0 | 1.66
n512 ( q    |  2060  1018   472   129    22     1     0     0     0     0 | 1.66
n512 ( r    |   952    36     4    31   100   202   231   151    43     6 | 3.50
n512 ( ALL  |  6224  2586  1445   655   279   248   241   151    43     6 | 2.07
```

## 3. Features attracting the most bits per bank (top 10, pooled per arm)

bits% = share of all bank connection bits; nrn% = share of bank neurons touching the feature; k|on = mean bits when present; fam = feature axis family (T/R/P/Y).

### base (otb10, 3 seeds)

```
bank T (236 neurons, family T)
  feature      fam  bits%   nrn%  k|on
  vz           T     12.5   97.5  3.09
  vz_o         T     12.3   97.5  3.02
  coll_cmd     T     12.1   97.5  2.98
  ar_y         RT    12.0   97.0  2.97
  ar_x         PT    11.6   99.6  2.80
  acc_z        T     11.5   95.3  2.89
  alt_err      T     11.4   97.9  2.78
  ev_y         R      0.9   20.3  1.06
  pitch_err_o  P      0.8   17.8  1.10
  roll_i       R      0.8   17.4  1.07
  -- every T-family / vertical feature in bank T:
  acc_z        T     11.5   95.3  2.89
  coll_cmd     T     12.1   97.5  2.98
  alt_err      T     11.4   97.9  2.78
  vz           T     12.5   97.5  3.09
  ar_x         PT    11.6   99.6  2.80
  ar_y         RT    12.0   97.0  2.97
  vz_o         T     12.3   97.5  3.02
bank p (236 neurons, family R)
  feature      fam  bits%   nrn%  k|on
  roll_err_o   R      6.9   86.4  1.91
  gyro_x       R      6.7   83.9  1.92
  acc_y        R      6.7   83.9  1.90
  e_y          R      6.5   79.2  1.98
  roll_err     R      6.5   82.2  1.89
  acc_y_o      R      6.5   84.7  1.83
  roll_i_o     R      6.4   81.4  1.90
  ar_y         RT     6.3   81.4  1.87
  roll_i       R      6.3   84.7  1.79
  ev_y         R      6.2   79.2  1.89
bank q (236 neurons, family P)
  feature      fam  bits%   nrn%  k|on
  v_x          P      6.8   83.9  1.95
  pitch_err    P      6.8   86.9  1.87
  acc_x_o      P      6.7   84.7  1.90
  pitch_i      P      6.5   83.1  1.88
  abp_p        P      6.5   82.2  1.89
  ar_x         PT     6.4   82.6  1.87
  gyro_y       P      6.4   83.1  1.85
  ev_x         P      6.4   81.8  1.87
  pitch_err_o  P      6.4   84.3  1.81
  acc_x        P      6.3   83.9  1.81
bank r (236 neurons, family Y)
  feature      fam  bits%   nrn%  k|on
  yaw_err      Y     28.1  100.0  6.75
  gyro_z       Y     28.0  100.0  6.72
  yaw_err_i    Y     27.2  100.0  6.53
  vz           T      0.7   16.5  1.05
  ev_y         R      0.7   16.5  1.05
  alt_err      T      0.7   14.8  1.06
  gyro_y_o     P      0.7   15.3  1.03
  coll_cmd     T      0.6   14.4  1.06
  abp_p        P      0.6   14.4  1.06
  abp_r        R      0.6   14.8  1.00
```

### n512 (otb10n512, 2 seeds)

```
bank T (256 neurons, family T)
  feature      fam  bits%   nrn%  k|on
  ar_x         PT    12.5   98.4  3.04
  vz_o         T     12.2   96.1  3.04
  alt_err      T     11.9   97.3  2.95
  ar_y         RT    11.8   96.1  2.95
  vz           T     11.7   97.3  2.88
  acc_z        T     11.7   98.0  2.85
  coll_cmd     T     11.6   97.7  2.85
  roll_i_o     R      0.8   19.1  1.04
  acc_x        P      0.8   17.2  1.07
  abp_p        P      0.7   16.4  1.07
  -- every T-family / vertical feature in bank T:
  acc_z        T     11.7   98.0  2.85
  coll_cmd     T     11.6   97.7  2.85
  alt_err      T     11.9   97.3  2.95
  vz           T     11.7   97.3  2.88
  ar_x         PT    12.5   98.4  3.04
  ar_y         RT    11.8   96.1  2.95
  vz_o         T     12.2   96.1  3.04
bank p (256 neurons, family R)
  feature      fam  bits%   nrn%  k|on
  roll_i_o     R      6.8   82.8  1.96
  gyro_x_o     R      6.6   80.9  1.97
  roll_err     R      6.6   84.4  1.88
  v_y          R      6.6   84.8  1.86
  acc_y        R      6.5   78.9  1.99
  gyro_x       R      6.5   84.4  1.84
  abp_r        R      6.5   81.6  1.90
  e_y          R      6.4   82.8  1.87
  ev_y         R      6.3   81.6  1.87
  roll_i       R      6.3   84.8  1.79
bank q (256 neurons, family P)
  feature      fam  bits%   nrn%  k|on
  gyro_y       P      6.8   85.5  1.90
  e_x          P      6.6   83.2  1.91
  pitch_i      P      6.6   82.4  1.92
  gyro_y_o     P      6.5   83.2  1.88
  ev_x         P      6.5   82.4  1.89
  pitch_err    P      6.5   80.1  1.94
  pitch_err_o  P      6.4   80.1  1.93
  acc_x        P      6.4   84.8  1.80
  acc_x_o      P      6.3   80.5  1.89
  v_x          P      6.3   84.0  1.80
bank r (256 neurons, family Y)
  feature      fam  bits%   nrn%  k|on
  yaw_err      Y     28.1  100.0  6.74
  yaw_err_i    Y     27.8  100.0  6.67
  gyro_z       Y     27.5  100.0  6.59
  abp_r        R      0.8   18.4  1.09
  ev_y         R      0.7   14.8  1.11
  pitch_err_o  P      0.6   14.5  1.05
  vz           T      0.6   14.8  1.03
  pitch_i      P      0.6   13.7  1.09
  acc_y_o      R      0.6   14.5  1.00
  acc_x_o      P      0.6   14.1  1.03
```

## 4. Feature co-occurrence within a neuron (top 15 pairs per bank, pooled per arm)

both% = share of bank neurons holding >=1 bit of each feature; lift = P(a,b) / (P(a) P(b)) over bank neurons (1.0 = independent; >1 = GA keeps them together more than marginals predict).

### base (otb10, 3 seeds)

```
bank T (236 neurons)
  pair                          both%  lift
  alt_err + ar_x                 97.5  1.00
  coll_cmd + ar_x                97.0  1.00
  vz + ar_x                      97.0  1.00
  ar_x + vz_o                    97.0  1.00
  ar_x + ar_y                    96.6  1.00
  acc_z + ar_x                   95.3  1.00
  coll_cmd + alt_err             95.3  1.00
  alt_err + vz                   95.3  1.00
  alt_err + vz_o                 95.3  1.00
  coll_cmd + vz                  94.9  1.00
  alt_err + ar_y                 94.9  1.00
  vz + ar_y                      94.9  1.00
  coll_cmd + vz_o                94.9  1.00
  vz + vz_o                      94.9  1.00
  coll_cmd + ar_y                94.5  1.00
  top-5 by lift (support >= 10%):
  acc_z + pitch_err              11.4  1.05
  acc_x + acc_z                  17.8  1.05
  acc_y + acc_z                  16.1  1.05
  acc_z + pitch_i                13.1  1.05
  acc_z + gyro_x_o               16.1  1.05
bank p (236 neurons)
  pair                          both%  lift
  roll_i + acc_y_o               73.3  1.02
  gyro_x + roll_err_o            72.9  1.00
  roll_err_o + acc_y_o           72.9  0.99
  acc_y + roll_err_o             72.5  1.00
  roll_i + roll_err_o            72.5  0.99
  gyro_x + acc_y_o               70.8  1.00
  ar_y + roll_err_o              70.8  1.01
  gyro_x + acc_y                 70.3  1.00
  gyro_x + roll_i                70.3  0.99
  acc_y + acc_y_o                70.3  0.99
  gyro_x_o + roll_err_o          70.3  1.01
  acc_y + roll_i                 69.9  0.98
  roll_err + roll_err_o          69.9  0.98
  roll_err + acc_y_o             69.9  1.00
  gyro_x + roll_err              69.5  1.01
  top-5 by lift (support >= 10%):
  gyro_y + roll_i_o              14.0  1.19
  e_x + abp_r                    14.8  1.17
  vz + ev_y                      14.4  1.16
  gyro_x + v_x                   14.0  1.16
  roll_i + e_x                   16.1  1.15
bank q (236 neurons)
  pair                          both%  lift
  pitch_err + acc_x_o            73.7  1.00
  pitch_err + v_x                73.3  1.01
  pitch_err + e_x                72.9  0.99
  pitch_err + pitch_err_o        72.5  0.99
  gyro_y + pitch_err             72.5  1.00
  pitch_err + ar_x               72.5  1.01
  acc_x + pitch_err              72.0  0.99
  pitch_err + pitch_i            72.0  1.00
  acc_x + e_x                    71.6  1.01
  e_x + v_x                      71.6  1.01
  pitch_err + abp_p              71.2  1.00
  pitch_err + ev_x               71.2  1.00
  gyro_y + acc_x_o               71.2  1.01
  e_x + pitch_err_o              70.8  0.99
  e_x + acc_x_o                  70.8  0.99
  top-5 by lift (support >= 10%):
  vz + gyro_y_o                  13.6  1.20
  coll_cmd + acc_x_o             14.0  1.18
  v_y + gyro_y_o                 16.5  1.16
  ar_x + acc_y_o                 20.8  1.14
  gyro_y_o + roll_i_o            10.6  1.14
bank r (236 neurons)
  pair                          both%  lift
  gyro_z + yaw_err              100.0  1.00
  gyro_z + yaw_err_i            100.0  1.00
  yaw_err + yaw_err_i           100.0  1.00
  gyro_z + vz                    16.5  1.00
  yaw_err + vz                   16.5  1.00
  yaw_err_i + vz                 16.5  1.00
  gyro_z + ev_y                  16.5  1.00
  yaw_err + ev_y                 16.5  1.00
  yaw_err_i + ev_y               16.5  1.00
  gyro_z + gyro_y_o              15.3  1.00
  yaw_err + gyro_y_o             15.3  1.00
  yaw_err_i + gyro_y_o           15.3  1.00
  gyro_z + alt_err               14.8  1.00
  yaw_err + alt_err              14.8  1.00
  yaw_err_i + alt_err            14.8  1.00
  top-5 by lift (support >= 10%):
  gyro_z + acc_z                 12.3  1.00
  gyro_z + yaw_err              100.0  1.00
  gyro_z + yaw_err_i            100.0  1.00
  gyro_z + alt_err               14.8  1.00
  gyro_z + v_x                   14.4  1.00
```

### n512 (otb10n512, 2 seeds)

```
bank T (256 neurons)
  pair                          both%  lift
  acc_z + ar_x                   96.5  1.00
  coll_cmd + ar_x                96.1  1.00
  acc_z + coll_cmd               95.7  1.00
  alt_err + ar_x                 95.7  1.00
  vz + ar_x                      95.7  1.00
  acc_z + alt_err                95.3  1.00
  acc_z + vz                     95.3  1.00
  coll_cmd + alt_err             94.9  1.00
  coll_cmd + vz                  94.9  1.00
  alt_err + vz                   94.9  1.00
  acc_z + ar_y                   94.5  1.00
  ar_x + ar_y                    94.5  1.00
  ar_x + vz_o                    94.5  1.00
  acc_z + vz_o                   94.1  1.00
  coll_cmd + ar_y                94.1  1.00
  top-5 by lift (support >= 10%):
  ar_y + gyro_x_o                16.4  1.04
  abp_r + ar_y                   10.2  1.04
  abp_r + vz_o                   10.2  1.04
  acc_y_o + vz_o                 13.3  1.04
  gyro_z + vz_o                  15.2  1.04
bank p (256 neurons)
  pair                          both%  lift
  roll_err + v_y                 72.7  1.02
  gyro_x + roll_i                72.3  1.01
  roll_i + v_y                   71.1  0.99
  gyro_x + roll_err              70.7  0.99
  roll_err + roll_i              70.7  0.99
  gyro_x + v_y                   70.7  0.99
  gyro_x + roll_i_o              70.3  1.01
  roll_i + roll_i_o              70.3  1.00
  roll_i + e_y                   69.9  1.00
  roll_err + acc_y_o             69.9  1.01
  e_y + v_y                      69.9  1.00
  gyro_x + e_y                   69.5  1.00
  roll_i + acc_y_o               69.5  1.00
  v_y + ar_y                     69.5  1.00
  v_y + acc_y_o                  69.5  1.00
  top-5 by lift (support >= 10%):
  roll_err + abp_p               13.7  1.15
  gyro_y + ev_y                  17.6  1.15
  vz + roll_err_o                12.9  1.14
  coll_cmd + roll_i_o            12.9  1.14
  coll_cmd + roll_err_o          12.5  1.14
bank q (256 neurons)
  pair                          both%  lift
  gyro_y + acc_x                 71.9  0.99
  acc_x + v_x                    71.9  1.01
  gyro_y + e_x                   71.5  1.00
  gyro_y + gyro_y_o              71.5  1.00
  gyro_y + pitch_i_o             71.5  1.00
  gyro_y + pitch_i               70.7  1.00
  gyro_y + ev_x                  70.7  1.00
  acc_x + ev_x                   70.7  1.01
  acc_x + gyro_y_o               70.7  1.00
  acc_x + pitch_i_o              70.7  1.00
  gyro_y + v_x                   70.3  0.98
  e_x + pitch_i_o                70.3  1.02
  gyro_y_o + pitch_i_o           69.9  1.01
  pitch_i + v_x                  69.5  1.00
  v_x + gyro_y_o                 69.5  1.00
  top-5 by lift (support >= 10%):
  yaw_err + ev_x                 17.6  1.16
  e_y + acc_x_o                  14.8  1.15
  acc_z + pitch_i_o              14.8  1.14
  alt_err + abp_p                16.8  1.14
  acc_x + roll_i                 19.9  1.14
bank r (256 neurons)
  pair                          both%  lift
  gyro_z + yaw_err              100.0  1.00
  gyro_z + yaw_err_i            100.0  1.00
  yaw_err + yaw_err_i           100.0  1.00
  gyro_z + abp_r                 18.4  1.00
  yaw_err + abp_r                18.4  1.00
  yaw_err_i + abp_r              18.4  1.00
  gyro_z + vz                    14.8  1.00
  yaw_err + vz                   14.8  1.00
  yaw_err_i + vz                 14.8  1.00
  gyro_z + ev_y                  14.8  1.00
  yaw_err + ev_y                 14.8  1.00
  yaw_err_i + ev_y               14.8  1.00
  gyro_z + pitch_err_o           14.5  1.00
  yaw_err + pitch_err_o          14.5  1.00
  yaw_err_i + pitch_err_o        14.5  1.00
  top-5 by lift (support >= 10%):
  gyro_z + acc_y                 11.7  1.00
  gyro_z + pitch_i               13.7  1.00
  gyro_z + yaw_err              100.0  1.00
  gyro_z + yaw_err_i            100.0  1.00
  gyro_z + e_x                   13.7  1.00
```

## Reading

1. **Spread is set by the projection, not learned.** Each bank's 20 in-family bits are spread almost evenly over that family's features:
   - T bank: 7 features at about 2.9 bits each. vz, vz_o, coll_cmd, ar_y, ar_x, acc_z and alt_err each hold 11.4-12.5% of bank bits, and each is touched by 95-100% of neurons.
   - p and q banks: 14 features at about 1.9 bits each, 6.2-6.9% of bits each.
   - r bank: 3 features (yaw_err, gyro_z, yaw_err_i) at about 6.7 bits each, about 28% each.
   - Cross bits: 4 per neuron, almost always 1 bit each, scattered over about 14-20% of neurons per foreign feature.
2. **Reachable versus 2^24.** These are thermometer products sum log2(bits+1):
   - T: 2^16.9
   - p and q: 2^19.4
   - r: 2^12.8
   - Overall mean: 2^17.1
   - Per-neuron fan-in is 2^24, but the reachable space is 2^5 to 2^11 smaller.
3. **Used addresses.** The median neuron holds about 670-730 TRUE addresses (p10 about 40-150, p99 about 4.4k-5.7k). As fractions:
   - Of 2^24: about 4e-5.
   - Of thermometer-reachable (median W/R): 6e-3 (T), about 1e-3 (p, q), 0.10-0.12 (r).
   - Of the "observed-marginal box": 1.3-1.6e-2 (T), about 4e-3 (p, q), 0.11-0.14 (r). The box is the product of distinct thermometer sub-patterns each feature actually shows in that neuron's writes.
   - Each feature's own sub-ladder is about 90-97% exercised (obsP). So the sparsity is **joint**: features are correlated along the flight manifold, and the neuron sees combinations far fewer than the product of its marginals.
4. **n512 vs base:** the same structure in every column (same projection, same spread). Doubling neurons does not change per-neuron fill (median W 644-726 vs 668-714).
