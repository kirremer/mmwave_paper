# `figures/experiments/` 实验定量图表规划

本目录用于存放第 4 章定量实验曲线图（当前待后续执行纯推理脚本及补全消融后生成真实图形文件）。

## Fig.3：统一效率-精度权衡散点/帕累托图（`4.2 / 4.4.1`）
- **真实数据源**：`output/rmsr_phase243/evidence/PHASE243_RESOURCES.csv` & `output/rmsr_phase233/PHASE233_EFFICIENCY_BENCHMARK.csv` & `paper2/tables/Table02_HIBER_Main.csv` / `Table03_MMFi_Test.csv`
- **状态**：数值已完备，仅缺绘图脚本出图。

## Fig.4：不同观测缺失率 `0%–80%`（Random & Burst）鲁棒性曲线（`4.4.2`）
- **状态**：`[TBD_FIGURE]` —— 需先运行冻结模型在 `HIBER (T=590)` 与 `MM-Fi` 上的缺失率评估脚本产出真实 CSV，严禁虚构平滑曲线。

## Fig.5：跨连续缺失时长 `k=1..12` 误差退化曲线（`4.4.3`）
- **真实数据源**：`output/rmsr_phase234/PHASE234_HIBER_MULTI_FINAL.csv` & `PHASE234_MMFI_TEST_FINAL.csv`
- **状态**：全数据已齐备，待出图（可同步附加 `VanillaGRU_200k` 补测曲线）。

## Fig.6：`k=12` 长程自由递推稳定性与暴露偏差机制曲线（`4.4.6`）
- **真实数据源**：`output/rmsr_phase243/evidence/PHASE243_STEPWISE_ERRORS.csv` & `PHASE243_E_DIAGNOSIS.json`
- **对比曲线**：`C0 (Free Rollout)` vs `C1 (Teacher Forcing)` vs `C2 (Sched Sampling)` vs `D0 (M2)` vs `D1 (M2-R)` vs `D3 (NoAlign)` 的 `Step 1..13` Full / Root / Rel / Velocity / Acc 曲线。
- **状态**：数据已齐备，待出图。
