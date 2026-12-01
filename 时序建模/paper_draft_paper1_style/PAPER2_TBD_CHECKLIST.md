# RMSR 第二篇论文待补清单 (`PAPER2_TBD_CHECKLIST.md`)

本清单按“纯推理（零训练）”、“可控轻量补训”与“图表与写作定稿”三类梳理当前初稿中的全部 `[TBD_*]` 占位项（严守**不修改 `M2-RR` 核心结构、不启 `E1`、不动历史冻结权重、不解封 `mRI test` GT** 边界）。

---

## 一、纯推理导出实验（零训练，总计约 10–15 分钟 GPU 时间）

1. **`[TBD_TABLE / TBD_RESULT]` `4.4.2` 缺失率实验 (`0%–80%`, Random & Burst)**
   - **目标模型**：冻结 `B0_Hold`, `CausalKalman`, `VanillaGRU`, `CausalTCN`, `SiMLPe_Align`, `D0_M2`, `D1_M2R`, `M2-RR`。
   - **执行范围**：`HIBER fit_holdout / val`（`T=590` 长序列）与 `MM-Fi`（`dev / test`）跨 `0%–80%` 缺失率，分别按 `Random` 帧丢弃与 `Burst` 连续段丢弃导出 `Full / Root / Rel / Bone` 结果表并绘制 **Fig.4**。
2. **`[TBD_RESULT]` `4.4.4` 人工排列扰动注入压力测试**
   - **目标模型**：冻结 `D2 (M2-RR)` vs `D3 (M2-RR NoAlign)`（可附 `M2` vs `M2_Align`）。
   - **内容**：在 `0%, 10%, 20%, 30%, 50%` 人为相邻帧人槽置换率下统计 MPJPE / Vel Err / Jump 退化曲线。
3. **`[TBD_RESULT]` `4.4.5` 真值全局根速度 × 局部关节速度三层离线诊断**
   - **目标模型**：冻结 `D0 (M2)`, `D1 (M2-R)`, `D2 (M2-RR)`（`20-ep T2` 权重）。
   - **内容**：在 `fit_holdout` 按 GT Root Speed（低/中/高）与 GT Local Speed（低/中/高）切分报告，定量验证解耦与显式速度在高速运动下的真实收益边界。
4. **`[TBD_FIGURE / TBD_ANALYSIS]` `4.5.1–4.5.3` 可视化真实样本导出**
   - **内容**：从冻结 `C0, C1, D0, D1, D2, B0, Kalman, VanillaGRU, CausalTCN` 单次前向导出：
     - `res["state"]` (`128-d`) -> 绘制真实 `t-SNE`（**Fig.7**）；
     - 典型 `k=12 + reapp` 事件 MPII-14 三维骨架 -> 绘制 **Fig.8**；
     - `100+` 帧多缺失流连续 Root `(x, y, z)` 轨迹 -> 绘制 **Fig.9**。

---

## 二、轻量补训消融实验（按需执行，不改动主模型代码与历史权重）

1. **`[TBD_RESULT]` P1 核心补训：`A0_NoSource` & `A1_NoDeltaT`（`4.3` 表 4-4 与 `4.4.4`）**
   - **必要性**：补全创新点 1 `ObservationAwareMotionEncoder` 中来源编码 $\mathbf{s}_t$ 与时间间隔 $\tilde{\Delta t}_t$ 两个从未单独消融的因子（精确同 `fit_train` 采样计划、2 组单种子 `20-ep` 隔离输出至新目录）。
2. **`[TBD_RESULT]` P2 审稿防线：`VanillaGRU_200k` 参数量匹配对照（`4.2` 表 4-2）**
   - **必要性**：将 `VanillaGRU` 隐维由当前 `71,850` 扩展至 `~200k` 参数（`hidden_dim ≈ 212`）跑 1 组 `20-ep T2` 对照，直接回应审稿人对 `71.9k vs 202.7k` 参数差异的潜在质疑。
3. **`[TBD_RESULT]` P3 可选对照：`T0_20ep` 短缺失等更新次数对照（`4.3` 表 4-4）**
   - **说明**：当前表 4-4 已有缺失帧预算对齐组（`T0-LB 10ep` `144,156` 帧 vs `T2 Ep5` `~143k` 帧）；若需消除“10-ep vs 20-ep 更新次数不同”疑虑，可补跑 1 组 `{0,1,2,4}` 20-epoch 对照。
4. **可选外域扩展（不阻塞投稿，见 `4.4.8`）**：`mmBody` / `mmRadPose` 仅在许可审批与因果对齐满足协议后再评估是否补充。

---

## 三、图表绘制与正文收尾

1. 绘制第 3 章架构矢量图 **Fig.1**（及可选 **Fig.2**）并在第 4 章已有完备数据章节直接渲染 **Fig.3**（效率-精度）、**Fig.5**（`k=1..12` 退化）与 **Fig.6**（`Step 1..13` 逐步归因曲线）。
2. 完成上述评测及消融后，统一刷新：
   - `00_Abstract_CN.md` 与 `05_Conclusion_CN.md` 中的最终全套定量数字占位符；
   - 中英文投稿排版检查、公式序号核对、引用格式 `[1]–[24]` 全文校验与 `References.bib` 终审。
