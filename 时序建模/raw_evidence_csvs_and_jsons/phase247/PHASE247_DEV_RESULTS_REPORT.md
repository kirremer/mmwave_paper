# Phase 2.47 Batch 1 Development Results, Convergence Audit, and Compute Report

**Date**: 2026-12-02  
**GPU Budget**: `~2.45 GPUh` used across Pilot + Frontend Evals + 8-Group Plan A Training + Dev/Burst Evals + FLOPs/Latency Benchmark (strictly within the `4.5 GPUh` cap).  
**Split Isolation**: ZERO access to `HIBER val`, `HIBER WALK`, `MM-Fi Official TEST`, or `mRI test`.

---

## 1. Original Radar Frontend Dev Evaluations (`PHASE247_FRONTEND_DEV_EVAL.csv`)

| Dataset (Dev Only) | Frontend Mode | Clean MPJPE (cm) | Missing MPJPE (cm) | Precision / Recall / Coverage | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `HIBER MULTI fit_holdout` (21 sess, 12,390f) | `RAPTR Clean` | `22.34` | `N/A` | `100.0% / 100.0% / 100.0%` | Root `20.57`, Rel `15.32` |
| `HIBER MULTI fit_holdout` (21 sess, 12,390f) | `RAPTR Native Dropout` | `20.08` (matched) | **`N/A`** | `98.84% / 96.87% / 91.44%` | `11,330/12,390` supported 2p frames (`tp=24005, fp=281, fn=775`) |
| `HIBER MULTI fit_holdout` (`K=1..12`) | `RAPTR Zero Input` | `22.34` | `683.55` | `0%` | Zeroed pose at missing frames without recovery (Root `687.84`, Rel `46.97`) |
| `MM-Fi dev` (216 seqs, 64,152f) | `IndependentPT Clean` | `12.13` | `N/A` | `99.97% / 99.97% / 100.0%` | Root `10.04`, Rel `8.48` |
| `MM-Fi dev` (216 seqs, 64,152f) | `IndependentPT Native Dropout` | `12.06` (non-empty) | **`N/A`** | `99.97% / 98.79% / 98.83%` | Natural empty PC frames: `753 / 64,152` |
| `MM-Fi dev` (6,048 eps `RawPC`) | `IndependentPT Zero Input` | `12.13` | `28.54` | `0%` | `IndependentPT` forward on `(5,150,5)` zero PC (Root `22.88`, Rel `14.25`) |

---

## 2. Plan A 8-Group Training Summary & Convergence Audit (`Ep 15 -> Ep 20`)

All 8 trainings used `seed=12345`, `20 epochs`, `8,192 eps/ep`, `bs=64`, `K_train={0,1,2,4,6,8}`. After eliminating CPU-GPU Hungarian sync bottlenecks via mathematically exact vectorized 2-person GPU set loss (`val_diff = 2.38e-7`, `grad_diff = 0.0`), total 8-group training took **`~1.79 GPUh`**.

| Dataset | Model | Params | Train Wall (s) | Peak VRAM (MiB) | Ep10 Seen (cm) | Ep15 Seen (cm) | Ep20 Seen (cm) | Best Ep / Seen (cm) | $\Delta_{15\to20}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HIBER` | `GRUDAdapted` | `94,520` | `81.2` | `112` | `21.9001` | `21.7528` | `22.0134` | `ep19` / `21.7078` | `+0.2606` |
| `HIBER` | `GCNextAdapted` | `76,210` | `2808.4` | `1031` | `22.2381` | `22.2688` | `21.9680` | `ep18` / `21.9206` | `-0.3008` |
| `HIBER` | `EqMotionAdapted` | `136,132` | `569.2` | `10368` | `22.6110` | `22.3245` | `22.2303` | `ep19` / `22.2025` | `-0.0942` |
| `HIBER` | `CausalMambaAdapted` | `149,130` | `135.1` | `362` | `21.8685` | `21.6510` | `21.5745` | `ep19` / `21.4294` | `-0.0765` |
| `HIBER` | `VanillaGRU_203k` | `202,578` | `25.3` | `124` | `22.1007` | `21.9224` | `21.8800` | `ep18` / `21.8748` | `-0.0424` |
| `MM-Fi` | `GRUDAdapted` | `94,520` | `56.8` | `75` | `12.4298` | `12.4526` | `12.4236` | `ep17` / `12.4204` | `-0.0290` |
| `MM-Fi` | `GCNextAdapted` | `76,210` | `2660.1` | `539` | `12.4609` | `12.5255` | `12.5485` | `ep8` / `12.4445` | `+0.0230` |
| `MM-Fi` | `CausalMambaAdapted` | `149,130` | `113.7` | `199` | `12.3439` | `12.3027` | `12.2538` | `ep20` / `12.2538` | `-0.0489` |

**Convergence Note for Plan B**: All HIBER models peaked at `ep18–19` (cleanly converged within 20 epochs). On MM-Fi, `CausalMambaAdapted` steadily improved through `ep20` (`best_ep = 20`, $\Delta_{15\to20} = -0.049\text{ cm}$), making it the primary candidate if the user authorizes a 3-seed / 30-epoch Plan B before unlocking sealed test splits.

---

## 3. Unified Dev Results & 10k Paired Bootstrap (`PHASE247_DEV_*_RESULTS.csv`)

### 3.1 HIBER MULTI `fit_holdout` (21 sessions, frame-pooled `K={0..12}`, `Pose_Dropout`)

| Model | Params | All-Miss (cm) | $k=12$ (cm) | Root (cm) | Rel. (cm) | Bone (cm) | 10k Bootstrap vs `RMSR` (`diff`, 95% CI, $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Hold` | `0` | `39.84` | `53.38` | `39.36` | `16.55` | `4.33` | `-20.19` `[-22.06, -18.26]`, $p<10^{-4}$ |
| `Kalman` | `0` | `35.00` | `45.53` | `33.62` | `17.74` | `4.77` | `-15.35` `[-16.68, -14.01]`, $p<10^{-4}$ |
| `EqMotion-Adapted` | `136,132` | `23.53` | `28.49` | `21.27` | `14.44` | `4.13` | `-3.87` `[-5.00, -2.87]`, $p<10^{-4}$ |
| `Vanilla GRU (72k)` | `71,850` | `22.95` | `29.34` | `20.39` | `12.72` | `2.82` | `-3.29` `[-3.67, -2.91]`, $p<10^{-4}$ |
| `GCNext-Adapted` | `76,210` | `22.34` | `28.06` | `19.82` | `14.11` | `3.93` | `-2.69` `[-3.10, -2.30]`, $p<10^{-4}$ |
| `VanillaGRU-203k` | `202,578` | `22.32` | `28.88` | `20.14` | `12.30` | `2.90` | `-2.67` `[-3.01, -2.35]`, $p<10^{-4}$ |
| `Enlarged GRU (172k)` | `172,398` | `22.03` | `27.72` | `19.58` | `12.28` | `2.71` | `-2.38` `[-2.74, -2.02]`, $p<10^{-4}$ |
| `SiMLPe` | `9,084` | `21.99` | `27.39` | `19.49` | `13.66` | `3.56` | `-2.34` `[-2.69, -1.97]`, $p<10^{-4}$ |
| `Causal TCN` | `159,786` | `21.09` | `26.36` | `18.68` | `11.77` | `2.57` | `-1.43` `[-1.87, -1.01]`, $p<10^{-4}$ |
| `GRU-D` | `94,520` | `20.93` | `25.83` | `18.14` | `12.06` | `2.66` | `-1.27` `[-1.66, -0.90]`, $p<10^{-4}$ |
| `Causal Mamba` | `149,130` | **`19.58`** | **`24.19`** | **`16.92`** | `11.51` | `2.60` | `+0.08` `[-0.27, +0.43]`, $p=0.674$ |
| **`RMSR (Ours)`** | `202,666` | `19.66` | `24.43` | `16.93` | **`11.15`** | **`2.51`** | Reference (`2.2x` fewer FLOPs & `2.3x` faster than Mamba) |

### 3.2 MM-Fi `dev` (216 seqs, `RawPointCloudDropout`, `IndependentPT`)

| Model | Params | Main (`100-600ms`) | All-$k$ | $k=12$ | Root | Rel. | 10k Bootstrap vs `RMSR` (`diff`, 95% CI, $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Kalman` | `0` | `14.43` | `15.91` | `17.43` | `11.37` | `9.80` | `-1.59` `[-1.84, -1.35]`, $p<10^{-4}$ |
| `Hold` | `0` | `13.89` | `15.02` | `16.14` | `11.01` | `9.45` | `-1.05` `[-1.27, -0.84]`, $p<10^{-4}$ |
| `GCNext-Adapted` | `76,210` | `13.71` | `14.91` | `16.16` | `10.86` | `9.41` | `-0.87` `[-1.04, -0.70]`, $p<10^{-4}$ |
| `SiMLPe` | `9,084` | `13.66` | `14.79` | `15.95` | `10.80` | `9.35` | `-0.82` `[-0.99, -0.66]`, $p<10^{-4}$ |
| `GRU-D` | `94,520` | `13.64` | `14.74` | `15.87` | `10.72` | `9.35` | `-0.80` `[-0.96, -0.64]`, $p<10^{-4}$ |
| `Vanilla GRU` | `71,850` | `13.61` | `14.67` | `15.76` | `10.71` | `9.29` | `-0.77` `[-0.93, -0.61]`, $p<10^{-4}$ |
| `Causal TCN` | `159,786` | `13.39` | `14.42` | `15.48` | `10.66` | `9.26` | `-0.56` `[-0.70, -0.42]`, $p<10^{-4}$ |
| `Causal Mamba` | `149,130` | `12.87` | `13.91` | `15.03` | `10.18` | **`9.00`** | `-0.04` `[-0.16, +0.09]`, $p=0.289$ |
| **`RMSR (Ours)`** | `202,666` | **`12.84`** | **`13.80`** | **`14.84`** | **`10.16`** | **`9.00`** | Reference (`864-win Rel ADE10 = 9.89 cm`) |

---

## 4. Full Compute & Overhead Benchmark (`PHASE247_RESOURCES.csv`, RTX 5090, `bs=1`, CUDA Sync)

- `RMSR (Ours)`: `202,666` params | `0.30M` 1f FLOPs / `1.94M` 10-step FLOPs | `0.562 ms` 1f / `3.063 ms` 10-step Mean / `3.134 ms` 10-step P95.
- `RMSR (Streaming Refresh)`: `202,666` params | `0.41M` 1f / `3.10M` 10-step FLOPs | `0.855 ms` 1f / `5.563 ms` 10-step Mean / `5.651 ms` P95.
- `Causal Mamba (Pure-PyTorch step)`: `149,130` params | `1.71M` 1f / `4.34M` 10-step FLOPs | `2.663 ms` 1f / `7.120 ms` 10-step Mean / `7.193 ms` P95.
- `GRU-D`: `94,520` params | `1.07M` 1f / `2.76M` 10-step FLOPs | `1.451 ms` 1f / `4.042 ms` 10-step Mean / `4.116 ms` P95.
- `Causal TCN`: `159,786` params | `4.60M` 1f / `46.03M` 10-step FLOPs | `0.457 ms` 1f / `4.001 ms` 10-step Mean / `4.074 ms` P95.
- `SiMLPe`: `9,084` params | `0.14M` 1f / `1.40M` 10-step FLOPs | `3.346 ms` 1f / `32.768 ms` 10-step Mean / `32.956 ms` P95.
- `GCNext-Adapted`: `76,210` params | `0.77M` 1f / `7.71M` 10-step FLOPs | `11.059 ms` 1f / `109.471 ms` 10-step Mean / `110.516 ms` P95.
- `EqMotion-Adapted`: `136,132` params | `36.83M` 1f / `368.32M` 10-step FLOPs | `2.205 ms` 1f / `21.560 ms` 10-step Mean / `21.665 ms` P95.

---

## 5. Stop & Await Authorization

Batch 1 is 100% complete within `4.5 GPUh`, and ALL 10 publication figures have been regenerated (`v2_baselines`), visually verified, and synced cleanly into `mmwave_paper`. **Sealed test splits (`HIBER val`, `HIBER WALK`, `MM-Fi TEST`, `mRI test`) remain completely untouched**, awaiting user authorization for Plan B (e.g., 3-seed / 30-epoch `Causal Mamba`, `GRU-D`, `GCNext-Adapted` + `CausalRefresh` on `val/TEST`) and final sealed evaluation.
