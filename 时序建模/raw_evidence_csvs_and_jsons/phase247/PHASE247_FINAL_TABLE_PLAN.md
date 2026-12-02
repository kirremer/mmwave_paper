# Phase 2.47 论文主表与附表重排规划 (`PHASE247_FINAL_TABLE_PLAN.md`)

> 目标：在不混同训练预算、协议、Root 能力与前后缀流水线的前提下，全面提升论文第四章主表（Table 2 & Table 3）说服力，并新增“雷达前端 vs 完整 RMSR 系统”专门对照。

---

## 一、拟调整的表格矩阵总览

| 论文表格 | 核心调整点 | 保留/新增列与行 | 严防误写约束 |
| :--- | :--- | :--- | :--- |
| **Table 1（数据集与协议）** | 无结构变动 | 保留 HIBER `MULTI` (`20 Hz`)、`WALK` (`20 Hz`)、MM-Fi (`10 Hz`)、mRI (`~8.4-9.1 Hz`) 划分说明 | 明确标明 MM-Fi `TEST 216` vs `192` 敏感性子集口径 |
| **Table 2（HIBER `MULTI val` & `WALK val`）** | 1. **删除 `B1_ConstVel` 与 `B2_DampedVel`**（移至补充材料 `Table S1`）；<br>2. **补入 HIBER 5 组新强基线**（均报同预算 20ep，若有明显提升再附 Plan B 收敛标定行）。 | 传统：`B0_Hold`, `CausalKalman`；<br>经典与缺失核：`VanillaGRU (72k)`, `VanillaGRU_203k (h=232)`, `GRUDAdapted (Sci.Rep'18)`；<br>现代因果与图网络：`CausalTCN`, `SiMLPe (WACV'23)`, `GCNext (AAAI'24)`, `EqMotion (CVPR'23)`, `CausalMamba (COLM'24)`；<br>本文：`M2-RR (Ours, 202.7k)`。 | 1. `CausalMamba` 明确注明 *Pure-PyTorch exact recurrence*；<br>2. `HIBER WALK` 为冻结 `MULTI` 模型**零调参迁移**；<br>3. `T2` 3-seed 不加 `CausalRefresh`（短 Episode 协议）。 |
| **Table 3（MM-Fi `TEST 216` 主对比）** | 1. **删除 `B1_ConstVel` 与 `B2_DampedVel`**（移至补充材料）；<br>2. **补入 MM-Fi 3 组新强基线**：`GRUDAdapted`, `GCNextAdapted`, `CausalMambaAdapted`；<br>3. **同表底部分栏（严格分割线区分任务）加入 `mmPred (AAAI'26, 80ep)`**：仅当完成 `TEST 216` 局部冻结推理后填入（**Root 标 `—`**，缺失流 `Main/All-Miss` 标 `—`，仅同栏比较 `Common-Win Rel ADE10/FDE10` 与 `Params / 10-step Latency`）。 | 所有后端共享**完全相同的冻结 `IndependentPT (150-pt)` 前端**与 `RawPointCloudDropout` 掩码。 | **绝不将 `MM-Fi dev (864 win)` 数值放进 `TEST` 主表！** `mmPred` 的 `Best-of-10` 仅置脚注说明为 Oracle。 |
| **Table 4（统一消融 `A0–A11`）** | 保持 Phase 2.45 全 12 组受控消融不变 | 完整保留 `A0_NoSource`, `A1_NoDeltaT`, `D0/D1/D3`, `VanillaGRU 72k/172k`（+ 可引用 `VanillaGRU_203k`）, `T0_LB/T0_Short`, `C1_TF/C2_SS` | 与新主表分开，专注验证三项核心贡献本身 |
| **Table 5（连续长流 `0%–80%` 缺失率与 `CausalRefresh`）** | **显式并列展示原型与刷新机制**：`M2-RR (Unreset)` vs `M2-RR (CausalRefresh)`；并将各流式基线按各自原生因果状态更新方式同表对比 | 补充 `GCNext`（滑窗）、`GRUD` / `CausalMamba`（连续流原生推进 vs 5 帧暖刷新对照，如获批运行） | **严格注明开发集 (`fit_holdout` / `dev`) 验证边界**，或待 P1 封印测试批复后同步更新 `val/TEST` 行 |
| **Table 6 / 新增系统表（Stage E 雷达前端系统对比）** | **拆为两张清表**：<br>• `Table 6a`: 原始前端系统横向对比（`RAPTR Clean`, `RAPTR Native Dropout`, `RAPTR Zero Input`, `RAPTR+Hold`, `RAPTR+RMSR` 与 `IndependentPT` 对应项）<br>• `Table 6b`: 固定同一前端下的后端恢复横向对比 | 必报指标：`Clean MPJPE`, `Missing MPJPE`（无输出标 **`N/A`**）, `Full MPJPE`, `Root`, `Root-Rel`, `Precision`, `Recall`, `Matched Coverage` | **绝不为 `RAPTR Native` / `PT Native` 缺失无输出帧伪造 MPJPE，也不允许剔除无输出帧后宣称整体精度反超！** |
| **补充材料 `Table S1`** | 收录下移的传统启发式与旧基线全量数据 | `B1_ConstVel`、`B2_DampedVel` 在 HIBER MULTI / WALK / MM-Fi TEST 上完整指标 | 保持历史数据可追溯性 |
