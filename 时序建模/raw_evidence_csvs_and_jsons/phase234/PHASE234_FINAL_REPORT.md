# Phase 2.34 Final Sealed Evaluation Report (`PHASE234_FINAL_REPORT.md`)

**Approved Base Commit**: `db78c58` -> **Stage A Execution Commit**: `680f59e657d2847c7ebf5d84c48d9e9deaf79586`  
**Status**: **COMPLETE** — One-pass evaluations executed cleanly on `HIBER MULTI val` (`10` sessions), `HIBER WALK val` (`11` sessions, `P=1`), and `MM-Fi Official Test` (`216` full & `192` Pilot-excluded sensitivity subset) with zero retraining, zero threshold changes, and zero git pushes.

---

## 1. Stage A — Asset Freeze & Workspace Integrity
- Verified **50** frozen assets against `audits/phase233/PHASE233_SHA256.json` + Phase 2.34 scripts ([PHASE234_FINAL_SHA256.json](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase234/PHASE234_FINAL_SHA256.json)).
- Recorded clean git HEAD `680f59e657d2847c7ebf5d84c48d9e9deaf79586` (preprocessing strictly matched Stage A/B `150`-point zero-padding for MM-Fi and `R1` for HIBER).

## 2. Stage B — HIBER `MULTI` `val` (`P=2`, `10` Sessions)
- **Clean (`k=0`)**: `22.92 cm`.
- **`M2-RR` (`F0_R1`, 3 seeds)**: `Raw missing_all = 21.49 ± 0.07 cm`, `unseen = 23.19 ± 0.14 cm`, `k=12 = 26.31 ± 0.22 cm`, `Root = 18.36`, `Rel = 12.04`, `Bone = 2.83`. Beats all same-budget `20-ep T2` baselines (`B0+R0 40.70`, `Kalman 36.54`, `GRU 24.48`, `TCN 22.74`, `M2_Align 22.43`, `M2RR_NoAlign 22.32`, `SiMLPe_Align_T2 22.77`); `40-ep` Cosine `SiMLPe_Align_Cos40ep` achieves `21.06 cm` (`p = 0.662`, non-significant) with inferior `Rel` (`14.11 vs 12.04`) and `Bone` (`3.83 vs 2.83`).
- **`M3_StateUpdate` (3 seeds)**: Cuts single-gap `reapp1` from `25.28` (`F0_R1`) and `25.40` (`F1_R2`) to **`18.28 ± 0.17 cm`** (`p < 1e-4` against all rule/blend baselines), bringing `all_rollout` to **`22.22 ± 0.02 cm`** and `F1 = 0.9701`. On two-gap (`(4,1,4)`, `(6,2,6)`), cuts `miss2` by **`-1.53 cm`** (`35.67 -> 34.15 cm`, `p = 0.0256`) and `reapp2` from `28.76 -> 27.12 cm`.

## 3. Stage C — HIBER `WALK` (`P=1`, `11` `val` Sessions, Zero-Tuning Transfer)
- Kept strictly separate from `MULTI P=2` (`6,490` frames, `0` natural uninformative frames, `Clean = 24.86 cm`, `bs=1` latency **`0.4917 ms`**).
- **`RMSR (M2-RR + M3_StateUpdate)`**: Best `all_rollout = 24.04 ± 0.17 cm`, best `Rel = 11.97 ± 0.05 cm`, best `Bone = 2.50 ± 0.06 cm`, and best `reapp1 = 23.28 ± 0.50 cm` (`-5.59 cm` vs `F0_R1`), with `missing_all = 23.47 ± 0.53 cm` (strongly outperforming `B0 45.59`, `Kalman 41.48`, `GRU 25.90`, `SiMLPe 24.06–24.65`, while `CausalTCN_T2` single-seed reached `22.72 cm`).

## 4. Stage D — MM-Fi Official Test (`216` Full & `192` Pilot-Excluded Sensitivity, `10 Hz`)
- Explicit provenance note: `24` test sequences (`PILOT_24_SEQUENCES`) were accessed once in Phase 2.30 for zero-shot diagnostics; neither `216` nor `192` is described as untouched or unseen-subject (the `192` subset evaluates robustness on the remaining sequences of `[S05..S40]`).
- **`RawPointCloudDropout`**: `Clean = 12.90 cm` (`216`) / `12.88 cm` (`192`). **`M2-RR`** ranks strictly #1 across every duration (`main = 14.07 ± 0.04 cm` on `216` / `14.03 ± 0.04` on `192`; `k=12 = 16.24` / `16.09`; `Root = 11.97`, `Rel = 9.97`), beating `B0 (14.62)`, `Kalman (15.01)`, `SiMLPe (14.62)`, `GRU (14.74)`, `CausalTCN (14.48)` significantly at sequence (`< 1e-4`) and subject levels.
- **`M3` Single & Two-Gap**: `M3_PC_GVD` (`14.26 ± 0.04 cm`) & `M3_noQ` (`14.25 ± 0.04 cm`) beat `F0_R1` (`15.25`, `p < 1e-4`), `F1_R2` (`16.15`, `p < 1e-4`), `F3_RuleK` (`15.42`, `p < 1e-4`). On Two-Gap, `M3_PC_GVD_StateUpdate` achieves best `miss2 = 16.18 cm` (`-0.56 cm` vs `OutOnly`, `< 1e-4` seq / `p = 0.0036` sub; `192: -0.62 cm`) and `reapp2 = 15.72 cm` (`jump = 0.73 vs 1.96 cm`).
- **Natural Empty Streaks (`233` on `216`, `222` on `192`)**: `M2-RR` (`16.17 ± 0.18`) outperforms `GRU/TCN/B1/B2`, while pure hold `B0` (`15.55`) holds an edge during genuinely static multi-frame sensor zeros; at reappearance, `M3` (`15.84–16.32`) suppresses radar jump (`2.87 vs 11.21 cm`) below `F0/F1/F3`.

## 5. Sealed Deliverables Index
- CSVs: `PHASE234_HIBER_MULTI_FINAL.csv`, `PHASE234_HIBER_WALK_FINAL.csv`, `PHASE234_MMFI_TEST_FINAL.csv`, `PHASE234_MMFI_192_SENSITIVITY.csv`
- JSONs: `PHASE234_FINAL_BOOTSTRAP.json`, `PHASE234_FINAL_RUNTIME.json`, `PHASE234_FINAL_SHA256.json`
- Paper 2 Sync: `PAPER2_MASTER_RESULTS.csv`, `PAPER2_ABLATION_RESULTS.csv`, `PAPER2_FINAL_RESULTS.md`, `PAPER2_EXPERIMENT_DRAFT_CN.md`

**Execution stopped cleanly without pushing, awaiting final manuscript review.**
