# Paper 2 表格总规划表 (`PAPER2_TABLE_PLAN.md`)

本文件索引第 4 章全部规划表格的物理位置、内容范围、真实数据来源及当前完成状态（严格区分已填充实测值与 `[TBD_RESULT]` / `[TBD_TABLE]` 占位条目）。

| 表号 | 论文章节 | 文件路径 | 核心内容与包含字段 | 证据来源 | 当前状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **表 4-1** | `4.1.1` | [Table01_Datasets.csv](file:///F:/desktop/mmwave3d/mutimmpose/raptp/paper2/tables/Table01_Datasets.csv) | 四大基准（`HIBER MULTI`, `HIBER WALK`, `MM-Fi`, `mRI`）模态、帧率、人数、关节定义、严格划分与自然空帧统计 | `PAPER2_REMAINING_EXPERIMENTS.md`, `PHASE234_*` | **已完成** |
| **表 4-2** | `4.2.1` | [Table02_HIBER_Main.csv](file:///F:/desktop/mmwave3d/mutimmpose/raptp/paper2/tables/Table02_HIBER_Main.csv) | `HIBER MULTI val` (`Raw_Dropout` & `Pose_Dropout`) 与 `HIBER WALK` (`P=1` 零微调迁移) 横向对比及 Bootstrap $p$ 值 | `PHASE234_HIBER_MULTI_FINAL.csv`, `PHASE234_HIBER_WALK_FINAL.csv`, `PHASE234_HIBER_VAL_MULTI_BOOTSTRAP.json` | **主表已完成**（预留 1 行 `VanillaGRU_200k` `[TBD_RESULT]`） |
| **表 4-3** | `4.2.2` | [Table03_MMFi_Test.csv](file:///F:/desktop/mmwave3d/mutimmpose/raptp/paper2/tables/Table03_MMFi_Test.csv) | `MM-Fi` 官方测试集 `216` 序列（`RawPointCloudDropout` & `PoseObservationDropout`）及与 `mmPred (AAAI 2026)` 在 `dev` 864 局部窗口对比 | `PHASE234_MMFI_TEST_FINAL.csv`, `PAPER2_EXPERIMENT_DRAFT_CN.md` | **已完成** |
| **表 4-4** | `4.3` | [Table04_Ablation.csv](file:///F:/desktop/mmwave3d/mutimmpose/raptp/paper2/tables/Table04_Ablation.csv) | 统一组件消融表（`A0`–`A11`：编码输入、对齐与运动解耦、缺失范围覆盖、Free Rollout vs TF/SS） | `output/rmsr_phase244/evidence/PAPER2_UNIFIED_ABLATION.csv`, `PHASE243_C/D_FINAL_RESULTS.md` | **10/12 组已完成**（缺 `A0_NoSource`, `A1_NoDeltaT`） |
| **表 4-5** | `4.4.1` | [Table05_Efficiency.csv](file:///F:/desktop/mmwave3d/mutimmpose/raptp/paper2/tables/Table05_Efficiency.csv) | 参数量、`bs=1` 单步延迟/FPS、10 步 `10Hz` 恢复及端到端耗时、显存占用 | `PHASE243_RESOURCES.csv`, `PHASE233_EFFICIENCY_BENCHMARK.csv` | **已完成** |
| **表 4-6** | `4.4.6` | [Table06_Stepwise_Stability.csv](file:///F:/desktop/mmwave3d/mutimmpose/raptp/paper2/tables/Table06_Stepwise_Stability.csv) | `k=12` 未见长缺失 `Step 1..13` 逐步误差轨迹与 3 种子速度/骨长/幅度动力学归因 | `PHASE243_STEPWISE_ERRORS.csv`, `PHASE243_E_STABILITY_DIAGNOSIS.md` | **已完成** |
| **表 4-7** | `4.4.7` | [Table07_Natural_Gaps.csv](file:///F:/desktop/mmwave3d/mutimmpose/raptp/paper2/tables/Table07_Natural_Gaps.csv) | `MM-Fi (dev / Test 216)` 与 `mRI val (sub18,20)` 真实自然空帧与 `DynLong` 分层恢复表现 | `PHASE234_MMFI_TEST_RESULTS.json`, `PHASE240_NATURAL_STREAM_RESULTS.csv` | **已完成**（`mRI test` 封存不动） |
| **`Table_MissingRate`** | `4.4.2` | `[TBD_TABLE]` | `0%–80%` `Random` 与 `Burst` 观测缺失率鲁棒性定量对比 | 冻结模型对 `HIBER` / `MM-Fi` 长序列只读推理脚本（未运行） | **待执行评估 (`NEED_EVALUATION`)** |
