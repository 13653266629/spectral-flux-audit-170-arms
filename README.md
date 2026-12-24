# Spectral-flux audit of learned turbulence solvers

Public data and code repository for:

**Beyond the energy spectrum: amplitude- and shape-resolved audit of spectral flux in learned turbulence solvers**  
Mingjian Zhang and Xin Dong, Xinjiang College of Chinese Medicine (under establishment), Kashgar, Xinjiang, China.

This repository supports the audit of shell-summed energy spectra `E(k)` and cumulative enstrophy flux `Pi_Z(k)` across CNN and Fourier neural-operator solvers of forced two-dimensional turbulence. It contains the audited arm-level summary table, the core metric/training code, a script that reproduces the headline correlations, and the three-arm control that separates the legacy/current pipeline from the unroll factor.

## Contents

```text
code/
  spectral_audit.py        metric definitions and audit routines
  audit_lib.py             shared I/O and numerical helpers
  flux_loss.py             training script (CNN / FNO, MSE + flux loss)
  rebuild_statistics.py    reproduces headline statistics from the CSV
data/
  arms_summary_L40.csv     167 audited arms (compact 7-column extract)
  reproduced_statistics.json
  three_arm_unroll_control.json
README.md
```

## Quick check

Requires Python 3.10+ with `numpy` and `scipy` (generated with Python 3.10.11, numpy 2.2.6, scipy 1.15.3).

```bash
python code/rebuild_statistics.py
```

This reads `data/arms_summary_L40.csv` and writes `data/reproduced_statistics.json`. Expected headline values:

- discovery arms: `n = 137` (the sorted 12-arm low-`dev_E` table is also written);
- `Spearman(dev_E, dev_Pi) = 0.2158`, `p = 0.0113`;
- `Spearman(dev_E, |1 - A_Pi|) = 0.1465`, `p = 0.0877`;
- linear fit `dev_Pi = 1.0517 * |1 - A_Pi| + 0.0016`, `R^2 = 0.9929`.

The `arms_summary_L40.csv` file is a compact 7-column extract (`arm`, `dataset`, `architecture`, `unroll`, `dev_E`, `dev_Pi`, `abs_1_minus_A_Pi`) covering 167 audited arms with matched `L = 40` summaries. The paper audits 170 arms in total; the five `N = 128` P1-1 arms and the remaining full per-arm records are not included here. The full 27-column table (adding `dev_PiE`, shape correlations `r_Pi` and `r_PiE`, `rmse`, `A_Pi`, band means, sign consistency, source batch and wall time) is in the per-arm archive available on request.

## Three-arm unroll control

`data/three_arm_unroll_control.json` records the current-pipeline control: R2-CNN, width 32, 12 modes, `lambda = 0`, **unroll 1**, seeds 0-2, 6000 steps each. It is directly comparable with the legacy unroll-1 baseline and the current-pipeline unroll-2 `lambda = 0` baseline.

| Cohort (R2-CNN, lambda=0, seeds 0-2) | unroll | dev_E (seeds 0,1,2) | median | dev_Pi (seeds 0,1,2) | median | median rmse |
|---|---:|---|---:|---|---:|---:|
| legacy baseline | 1 | 0.1580, 0.0764, 0.0519 | 0.0764 | 0.5736, 0.3366, 0.4307 | 0.4307 | 0.7840 |
| current-pipeline control | 1 | 0.1889, 0.1144, 0.0523 | 0.1144 | 0.5825, 0.3710, 0.4299 | 0.4299 | 0.7840 |
| current-pipeline baseline | 2 | 0.2194, 0.2808, 0.3722 | 0.2808 | 0.5759, 0.4287, 0.4885 | 0.4885 | 0.7174 |

Descriptive median decomposition (three seeds, no significance test claimed): the legacy-to-current-unroll-2 `dev_E` ratio of 3.67 combines a 1.50-fold pipeline factor (current unroll 1 vs legacy unroll 1) and a 2.46-fold unroll factor (current unroll 2 vs current unroll 1). The 13% `dev_Pi` difference is attributable to unroll (1.14) rather than the pipeline change (1.00). The full per-seed rollout records (including the raw curves for these three arms) are part of the per-arm archive available from the corresponding author.

## What is not in this repository

To keep the public repository small, the following are available from the corresponding author upon reasonable request:

- the full 27-column `L = 40` summary table;
- full per-arm rollout curves and per-arm JSON records for all 170 arms;
- reference-state snapshots and input windows;
- trained model weights;
- the complete figure-reproduction package and source data for the plotted panels.

All reported FNO arms were run on the CUDA path; identical FNO weights can differ between CUDA and CPU, whereas CNN paths agree to about `1e-7`. See the manuscript's Methods and Limitations for the device-path caveat.

To rerun training with `code/flux_loss.py`, point the `NATURE4_DATA` environment variable at the directory holding the input-window `.npz` files (and optionally `NATURE4_CACHE` at a cache directory); the snapshots themselves are not redistributed here.

## Contact

Mingjian Zhang and Xin Dong, Xinjiang College of Chinese Medicine (under establishment). For questions about the package, please open an issue or use the corresponding-author contact listed in the manuscript.
