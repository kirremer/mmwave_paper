# Phase 2.47 Final Report: Plan A + Plan B (3-Seed & Convergence Calibration) + Sealed Test Evaluation

**Date**: 2026-12-02  
**Integrity Status**: Historical SHA-256 (`PHASE234` 50/50, `PHASE245` 46/46 + 6 untouched reference checkpoints `bad=0`) intact; `PHASE247_SHA256.json` regenerated over `647` files; `109/109` CPU unit tests pass (`LD_LIBRARY_PATH` conda `libstdc++`).

---

## 1. Plan B Multi-Seed & Convergence Calibration (`PHASE247_PLANB_*`)

- **HIBER `fit_holdout` (3 seeds `{12345, 2026, 3407}`, `20 epochs`)**:
  - `RMSR (Ours, 3s)`: `19.66 ± 0.08 cm` (`Rel 11.08 cm`, `Bone 2.49 cm`)
  - `Causal Mamba (3s)`: `19.63 ± 0.07 cm` (`Rel 11.68 cm`, `+0.03 cm` diff vs RMSR, `p=0.575`)
  - `GRU-D (3s)`: `20.97 ± 0.08 cm` (`p < 1e-4` worse)
  - `EqMotion-Adapted (3s)`: `23.69 ± 0.24 cm` (`p < 1e-4` worse)
  - `GCNext-Adapted (1s)`: `22.34 cm` (`p < 1e-4` worse)
- **MM-Fi `dev` (3 seeds, `RawPointCloudDropout` `IndependentPT`)**:
  - `RMSR (20ep, 3s)`: `Main 12.79 ± 0.03 cm`, `All-k 13.79 ± 0.01 cm`
  - `Causal Mamba (20ep, 3s)`: `Main 12.90 ± 0.06 cm`, `All-k 13.91 ± 0.04 cm` (`RMSR -0.10 cm` on Main)
  - `Causal Mamba (30ep Cosine, 3s, 3,840 updates)`: `Main 12.56 ± 0.03 cm`, `All-k 13.44 ± 0.05 cm`
  - `GRU-D (20ep, 3s)`: `Main 13.61 ± 0.02 cm`, `All-k 14.71 ± 0.02 cm`

---

## 2. Sealed HIBER `val/MULTI` (10 sess) & Zero-Tuning `val/WALK` (11 sess) (`Raw_Dropout R1`)

- **Frozen `RAPTR` Frontend Modes**:
  - `HIBER_MULTI_val`: `Clean = 23.03 cm`, `Native Dropout` matched `21.42 cm` (`Cov 97.42%`, `Prec 98.77%`, `Rec 97.31%`, Missing = `N/A`), `Zero Input = 688.38 cm`
  - `HIBER_WALK_val`: `Clean = 24.72 cm`, `Native Dropout` matched `22.80 cm` (`Cov 58.00%`, `Prec 97.94%`, `Rec 96.89%`, Missing = `N/A`), `Zero Input = 685.93 cm`
- **Recovery Backends (`M2RR` exact match verified: `21.4889 ± 0.0743` / `23.4746 ± 0.5267 cm`)**:
  - `HIBER MULTI val`: `Causal Mamba (3s)` `21.24 ± 0.13` (`Root 18.04`, `Rel 12.56`, `Bone 2.96`, `p=0.5874` vs RMSR) | `RMSR (3s)` `21.49 ± 0.07` (`Root 18.36`, **`Rel 12.04`**, **`Bone 2.83`**) | `GRU-D (3s)` `22.21 ± 0.07` (`p=0.0088`) | `GCNext (1s)` `23.08` (`p=0.0702`) | `VanillaGRU-203k (1s)` `23.76` (`p<1e-4`) | `EqMotion (3s)` `24.61 ± 0.21` (`p=0.0010`)
  - `HIBER WALK val`: `Causal Mamba (3s)` `22.11 ± 0.24` (`Root 20.32`, `Rel 13.22`, `p=0.0164`) | `Causal TCN (1s)` `22.72` (`Root 20.83`) | `RMSR (3s)` `23.47 ± 0.53` (`Root 20.97`, **`Rel 11.97`**, **`Bone 2.50`**) | `GRU-D (3s)` `23.72 ± 0.28` (`p=0.7490`) | `VanillaGRU-203k (1s)` `25.03` (`p=0.0022`) | `GCNext (1s)` `26.05` (`p<1e-4`) | `EqMotion (3s)` `40.98 ± 1.97` (`p<1e-4`)

---

## 3. Sealed MM-Fi Official `TEST` (216 seqs & 192 unexposed, `RawPointCloudDropout`)

- **Frozen `IndependentPT` Frontend Modes (`64,152` test frames)**:
  - `Clean = 12.98 cm`, `Native Dropout` empty `450 / 64,152` (`Cov 99.30%`, `Prec 99.96%`, `Rec 99.26%`, Missing = `N/A`), `Zero Input` `Main = 29.84 cm` / `All-Miss = 29.85 cm` (`k1..k12: 29.99 / 29.91 / 29.84 / 29.79 / 29.79 / 29.90 cm`)
- **Recovery Backends (`M2RR` exact match verified: `14.0686 ± 0.0394 / 15.1315 ± 0.0257 cm`)**:
  - `Plan B Causal Mamba (30ep Cos, 3s)`: `Main 13.71 ± 0.03`, `All-k 14.62 ± 0.05`, `Root 11.67`, `Rel 9.63`, `k12 15.59`
  - `Causal Mamba (20ep, 3s)`: `Main 13.98 ± 0.03`, `All-k 15.02 ± 0.00`, `Root 12.02`, `Rel 9.99`, `k12 16.08` (`p=0.111` Main / `0.141` All-k subject-level vs RMSR; `2.3x` slower)
  - `RMSR (Ours, 20ep, 3s)`: `Main 14.07 ± 0.04`, `All-k 15.13 ± 0.03`, **`Root 11.97`** (best 20ep), **`Rel 9.97`** (best 20ep), `k12 16.24` (`192 unexposed`: `14.03 / 15.04 cm`; beats `CausalTCN`, `SiMLPe`, `GCNext`, `VanillaGRU`, `GRUD`, `Hold`, `Kalman`, all $p \le 0.0006$ sequence-level)
  - `GCNext-Adapted (1s)`: `Main 14.62`, `All-k 16.06`, `k12 17.53`
  - `GRU-D (3s)`: `Main 14.79 ± 0.02`, `All-k 15.96 ± 0.03`, `k12 17.13`

---

## 4. Sealed Streaming `0%–80%` Burst + `CausalRefresh` Verification

- **Sealed `HIBER val/MULTI` (`10 × 590f`)**: `M2RR_Unreset` `47.76–51.93 cm`, `Causal Mamba` `24.77–80.07 cm`, **`M2RR_CausalRefresh` `22.33 / 23.62 / 23.52 / 23.90 / 25.86 / 28.25 / 30.88 / 36.24 cm`** (`10%–80%`, ranking #1 at `10%–40%` and `80%`).
- **Sealed `MM-Fi Official TEST` (`216 × 297f`)**: **`M2RR_CausalRefresh`** outperforms `M2RR_Unreset` and all baselines across `10%–50%` (`15.77 / 15.54 / 15.81 / 15.85 / 15.96 cm` vs. `Unreset 16.41 / 16.23 / 16.28 / 16.27 / 16.13 cm`), while at extreme `60%–80%` sparsity `M2RR_Unreset` (`16.16 / 16.34 / 16.66 cm`) holds slightly lower error than `CausalRefresh` (`16.19 / 16.54 / 17.30 cm`), directly verifying the mixed-buffer refresh limitation boundary.
