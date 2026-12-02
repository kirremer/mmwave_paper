# Phase 2.47 `mmPred` (AAAI 2026) 专项协议审计 (`PHASE247_MMPRED_PROTOCOL.md`)

> 本审计明确界定 `FanJunqiao/mmPred` (commit `0cce8b4694b34e917b6e0f75f980ace82f94e450`) 与 RMSR 在任务、Root、数据集划分、指标口径与算力上的四重边界，确保不发生跨任务混表或测试集违规混用。

---

## 一、四维专项对比剖析

| 审计维度 | `mmPred` (AAAI 2026) 真实实现 | RMSR (`M2-RR`, Ours) 真实实现 | 不可混同边界 |
| :--- | :--- | :--- | :--- |
| **1. 任务设置与时间形态** | 离线干净历史窗口运动预报：`t_his = 5` 帧干净雷达特征/姿态 $\to$ `t_pred = 10` 帧未来预测（无随机中间缺失与重现事件流） | 在线因果间歇缺失恢复与连续流推演：任意随机/突发缺失（$k=1..12$ / `0%–80%`）及重现边界恢复 | **不可直接将“干净历史预报”等价于“随机间歇-重现流恢复”**。在未针对随机掩码重训前，`mmPred` 仅能在“连续 10 步盲区（相同干净 5 帧起步）”子任务上做**条件受控对齐**。 |
| **2. 全局 Root 恢复** | Stage 1 (`PointTransformerReg`, `8,006,017` 参数) 输出 17 关节后，Stage 2 (`GST_mmfi.py`, `25,773,827` 参数) **明确剔除第 0 号 Pelvis 关节**，仅在根相对 `16` 关节空间做 DCT+扩散 | 显式保留全局世界根节点 `right_hip` (Index `8`) + 去根相对姿态（`14` 关节完整世界坐标输出：`pred_world = root + rel`） | **严禁拿 `mmPred` 的去根相对误差直接对比 `M2-RR` 的全骨架世界坐标 MPJPE**；二者必须仅在 **相同去根 `HIBER-14 Relative ADE10 / FDE10`** 下比较局部动作，全局 `Root` 栏须如实标 **`— (未预测)`**。 |
| **3. 数据集划分与既有资产** | 5090 已有独立按 `fit_train (24 被试)` 重训并严选于 `dev (8 被试)` 的 **`80-epoch` Stage 2 checkpoint** (`audits/phase233/checkpoints/mmPred_Stage2_GST_80ep_best_dev.pt`, `best_ep=71`)，全程未接触 `TEST_SUBJECTS`。 | 同 `24 -> 8 dev -> 8 TEST` 跨被试划分；主表 3 评测 `MM-Fi TEST (216)`。 | **严禁将 `MM-Fi dev (864 windows)` 成绩直接填入 `MM-Fi TEST (216)` 主表！** 如要在 `MM-Fi TEST` 主表或专项表纳入 `mmPred`，**必须使用现有 `80-epoch` checkpoint 对 `TEST (216)` 做一次冻结只读推理**（同时生成 `TEST` 的 Stage 1 特征并执行推理）。 |
| **4. 采样确定性与推理耗时** | 条件 DDIM-100 采样（训练 1000 步，默认测 `K=10` 样本）。**`Best-of-10` 依赖 GT 从 10 次采样中挑选最佳样本（Oracle）**，不可用于与单次确定性模型做公平主表比对。 | 确定性单遍前向推理（零未来信息、零多样本择优）。 | 公平比对只能报 **`K=1` 单次随机采样** 及 **`Mean-of-10` 确定性期望**，`Best-of-10` 仅可带 `*Oracle*` 标注入脚注；必须同列 `33.78M` 参数与 **`355.86 ms` E2E (`11.19 ms` RMSR)**。 |

---

## 二、可执行方案建议（两种授权口径，当前均未执行）

1. **方案 M-A（低预算零重训推荐：`~0.08 GPUh`）**：
   - 直接复用 `audits/phase233/checkpoints/mmPred_Stage2_GST_80ep_best_dev.pt`，在已批准解冻测试后对 `MM-Fi TEST (216)` 的同窗 (`t_his=5 -> t_pred=10`) 提取特征并跑一次冻结推理；
   - 在**单独子表（或主表下方专属“仅局部预测对比”区块）**报告 `mmPred (80ep, K=1 / Mean-10)` 的 `H14 Rel ADE10 / FDE10`，全局 `Root` 与 `Random/Reappearance` 缺失流清晰标 `—`，实现领域最新 AAAI 2026 基准覆盖。
2. **方案 M-B（高预算完整适配重训：`~2.5–3.5 GPUh`，不建议首轮盲动）**：
   - 将 `mmPred GST` 改造为支持 `Pelvis Root` 联合输出 + 随机 `[0..12]` 观测掩码重训，使其原生具备缺失-重现流能力；但由于架构已非原版且 `500` 轮/100 步采样耗时极高，性价比显著低于 `GCNext`/`EqMotion`/`CausalMamba`/`GRUD`。
