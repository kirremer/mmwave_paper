# Stage 3: Scientific Figure & Statistical Presentation Audit Log

**Target Journal**: *IEEE Internet of Things Journal (IEEE IoT-J)* (`\columnwidth = 3.5 in`, `\textwidth = 7.16 in` double-column)  
**Directory**: `iotj_submission_review/figures/`  
**Methodology**: `nature-figure` + `nature-statistics`

---

## 1. Per-Figure Audit, Vector Repairs Executed, and Residual Action Items

All 10 figures from `phase247_figures/` were audited for typography, colorblind accessibility (Okabe–Ito palette compliance: blue `#0072b2`, vermilion `#d55e00`, bluish-green `#009e73`, orange `#e69f00`, reddish-purple `#cc79a7`, sky blue `#56b4e9`), physical unit consistency, formula-to-code fidelity, and internal ID leakage.

| Paper Fig. # | Source Filename | Vector SVG Fix Applied Locally? | Issues Found & Resolved in `.svg` | Residual Server-Side Re-Plot Items (Requires Matplotlib + `viz_bundle.pt`) |
| :--- | :--- | :---: | :--- | :--- |
| **Fig. 1** | `fig1_overview.svg` | **Yes** | **(1)** Panel (a): split `20 Hz` HIBER (`50–200 ms`, `0.25–0.6 s`) vs. `10 Hz` MM-Fi (`100–400 ms`, `0.5–1.2 s`) dropout durations; renamed Box 4 to `Pre-Gap & Reappearance Spikes` with honest `(passthrough diagnostic)` scope. **(2)** Panel (b): corrected fabricated `pred_t = (u_root + d_root_anchor) + (u_rel + delta_t)` & `p_t` formula to exact code contract `Y_hat_t = u_t + delta_t; C_t = P_tilde_t if a_t=1 else Y_hat_t`; unified mask symbol $m_t \to a_t$, state index $h_4 \to h_5$, and refresh trigger `(refresh at each a_t=1)`. | Re-export `.pdf`/`.png` via `inkscape fig1_overview.svg --export-type=pdf` before LaTeX compilation. |
| **Fig. 2** | `fig6_ablation_and_efficiency.svg` | **Yes** | **(1)** Fixed `D1: M2-R (No Rel Delta)` to **`D1: M2-R (w/o Explicit Vel)`** since `M2-R` omits both root and relative velocity deltas. **(2)** Updated `mmPred` param tag to **`(33.78M; 41.78M E2E)`** to align internal S1+S2 params with E2E latency (`355.86 ms`). | Optional matplotlib re-plot to add paired bootstrap CIs for `VanillaGRU (72k)` and `T0-LB (10ep)` rows (currently omitted because `PHASE245_ABLATION_BOOTSTRAP.json` only stores 20-epoch Phase 2.45 pairs). |
| **Fig. 3** | `fig5_missing_rate_curves.svg` / `.png` | Unchanged (Clean) | Verified Okabe–Ito palette, non-occluding shared top legend, and consistent `0% -> N/A` Missing MPJPE ticks. | **Caption/Text Sync**: Explicitly note in caption that panels (a)–(d) report `fit_holdout` / `MM-Fi dev` (`MetaFi_PT`) development streams, and `SiMLPe` remains competitive/superior at 40%–80% HIBER Burst. |
| **Fig. 4** | `fig2_query_alignment.svg` | **Yes** | **(1)** Panel (b): fixed HIBER x-axis label from `10 Hz` to true **`20 Hz`** (`Rollout Step (20 Hz, HIBER Session Trace)`). | Export `.pdf`/`.png` from patched `.svg`. |
| **Fig. 5** | `fig3_motion_stratification.svg` | **Yes** | **(1)** Relabeled orange bar legend from `D0: World GRU` to **`D0: World (NoAlign)`** in both panels to prevent confounding multi-person query alignment with root decoupling. | Optional matplotlib re-plot to add `±95% CI` error bars (`P2`) and pair directly with `M2_Align_T2` (`query_align=True, root_rel=False`). |
| **Fig. 6** | `fig4_long_horizon_drift.svg` | **Yes** | **(1)** Panel (a): fixed HIBER `k=12` gap duration from `1.2 s` to **`0.6 s @ 20 Hz`** (`12-Step Missing Gap (0.6 s @ 20 Hz)`). **(2)** Verified Step 13 (`22.29 cm`) equality across models in `PHASE245_STEPWISE_CONSOLIDATION.csv` is accurately explained in caption as observation passthrough. | Export `.pdf`/`.png` from patched `.svg`. |
| **Fig. 7** | `fig9_raw_sensor_diagnosis.svg` / `.png` | Unchanged (Clean) | Newly integrated into Section 5 (Discussion) to provide direct visual evidence of `Reapp_1` sliding-window contamination on HIBER `R1` (`25.28 cm` on `val`, `23.5–24.8 cm` on `fit_holdout`) and MM-Fi `RawPointCloudDropout` (`~27.0–27.2 cm`). | None required; ready to export to `.pdf`. |
| **Fig. 8** | `fig8_hidden_state_tsne.svg` | **Yes** | **(1)** Updated Panel (a) legend `m_t=1` -> **`a_t=1`** for global notation consistency. **(2)** Fixed dimensionally mixed colorbar label `log(1 + GT Root Speed [cm/frame])` to **`GT Root Speed (cm/frame, log1p scale)`**. | Export `.pdf`/`.png` from patched `.svg`. |
| **Fig. 9** | `fig7_3d_pose_comparison.svg` | **Yes** | **(1)** Replaced internal trace codes `HIBER 06_19 (Multi-Person, dt=6)` and `MM-Fi E03_S24_A19 (Single-Person, k=10)` with clear domain labels **`HIBER Multi-Person (k=6, 300 ms)`** and **`MM-Fi Single-Person (k=10, 1.0 s)`**. | Optional matplotlib re-plot to add meter-scale axis ticks, replace `Enlarged GRU (172k)` with `Causal TCN` for symmetric baseline comparison across top/bottom rows, and document pre-gap frontend error in caption. |
| **Fig. 10** | `fig7b_trajectory_and_boundary.svg` | **Yes** | **(1)** Replaced raw IDs `06_16` and `02_70` with **`(HIBER Walk, 50% Burst)`** and **`HIBER Blind Turn (k=10, 500 ms)`**. **(2)** Widened Panel (b) legend box and clarified **`RMSR (Ours, Slots 1/2: Blue/Green)`** so both predicted person skeletons are identified. | Export `.pdf`/`.png` from patched `.svg`. |

> **Rasterization Note**: Stale raster `.png` files for the 8 modified SVGs were removed from `iotj_submission_review/figures/` so no outdated raster asset can be accidentally embedded; before running `pdflatex` on a TeX/Linux host, run:
> ```bash
> for f in figures/*.svg; do inkscape "$f" --export-type=pdf --export-filename="${f%.svg}.pdf"; done
> ```

---

## 2. Analytical Computational Cost Audit (`FLOPs / MACs` Check)

To eliminate unpopulated `-` FLOPs cells for completed neural models whose exact tensor contract is documented in `PAPER2_FORMULA_CODE_MAPPING.md` and `PHASE245_PRETRAIN_CHECK.json`:
- **RMSR (`M2-RR`, `202,666` params)**:
  - Init/Refresh `ObservationAwareMotionEncoder` (`110,848` params): `Linear(91,128)` (`11,648` MACs) + `GRU(128,128)` (`98,304` MACs) = **`109,952` MACs/frame/slot** (`0.220 MFLOPs`). Over a 5-frame window (`5 × 109,952 = 549,760` MACs), amortized init over 17 steps is `32,339` MACs/step/slot.
  - Per-step decoder (`GRUCell(95,128)` + `Linear(128,42)`): `3×(95×128 + 128²) + 128×42 = 85,632 + 5,376` = **`91,008` MACs/step/slot** (`0.182 MFLOPs`).
  - Total per 10-step rollout (`N=1`, excl. 5-frame init): **`0.910 MMAC`** (`1.820 MFLOPs`); incl. 5-frame init: **`1.460 MMAC`** (`2.920 MFLOPs`). For `N=2` (`HIBER MULTI`, 22-f clip amortized per frame): **`0.247 MMAC/frame`** (`0.493 MFLOPs`).
- **Vanilla GRU (`h=128`, `71,850` params)**:
  - `GRUCell(43,128)` (`65,664` MACs) + `Linear(128,42)` (`5,376` MACs) = **`71,040` MACs/step/slot** (`0.142 MFLOPs`; `0.710 MMAC` / `1.421 MFLOPs` per 10 steps at `N=1`).
- **Enlarged GRU (`h=212`, `172,398` params)**:
  - `GRUCell(43,212)` (`162,180` MACs) + `Linear(212,42)` (`8,904` MACs) = **`171,084` MACs/step/slot** (`0.342 MFLOPs`; `0.342 MMAC` at `N=2`).
- *Note*: `CausalTCN`, `SiMLPeAdapted`, and `mmPred` exact MACs depend on multi-layer kernel/DCT weights in external model files and are marked `[Verify via thop/ptflops on GPU host]` rather than estimated.
