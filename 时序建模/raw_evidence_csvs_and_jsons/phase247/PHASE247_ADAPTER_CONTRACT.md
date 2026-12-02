# Phase 2.47 统一基线适配与流式推理契约 (`PHASE247_ADAPTER_CONTRACT.md`)

> 所有 Phase 2.47 新增强基线严格独立封装于 `rmsr/phase2/phase247_baselines.py`，与冻结主线 `m2_rr.py`、`motion_encoder.py` 及历史基线 `fair_baselines.py` / `external_baselines.py` 彻底隔离，共同遵守以下数据、因果与评价契约。

---

## 一、统一张量、坐标系与数据集映射契约

- **输入输出张量**：
  - 候选观测序列：`p: FloatTensor[B, T, P, J, 3]`，单位 **米 (`m`)**，世界坐标系 **`+Y` 竖直向上、`+Z` 深度前向、`+X` 水平横向**。
  - 在线观测可用掩码：`a: BoolTensor[B, T]`（`True` 表示当前步可读取前端候选姿态，`False` 表示观测缺失；当 `a[:, i] == False` 时**严禁读取 `p[:, i]` 的任何坐标**）。
  - 推演输出：`rollout(p, a) -> FloatTensor[B, T - 5, P, J, 3]`（`t = 5 .. T-1`）。
- **骨架拓扑与根节点（严格以源码 `rmsr/phase2/motion_dataset.py` 为准）**：
  - 统一目标骨架：`J = 14`（`HIBER-14 / MPII-14` 顺序：`0:head, 1:neck, 2:r_sh, 3:r_elb, 4:r_wri, 5:l_sh, 6:l_elb, 7:l_wri, 8:r_hip, 9:r_knee, 10:r_ank, 11:l_hip, 12:l_knee, 13:l_ank`）。
  - **全局根节点索引：`ROOT_JOINT_INDEX = 8` (`right_hip`)**（严禁误用 Index 11）。
  - 各数据集真实映射：
    - **HIBER (`MULTI P=2`, `WALK P=1`)**：原生 HIBER-14 世界米制，`20.0 Hz`（`dt = 0.05 s`，`T = 590` 帧）。
    - **MM-Fi (`P=1`)**：`H36M-17 -> HIBER-14` (`MMFI_H36M17_SPEC = (9, 8, 14, 15, 16, 11, 12, 13, 1, 2, 3, 4, 5, 6)`) + SO(3) `rot_z180: (x, y, z) -> (-x, -y, z)`，因果 `10.0 Hz`（`dt = 0.10 s`，`T = 297` 帧）。
    - **mRI (`val P=1`)**：严格 $t_{\text{rad}} \le t_{\text{cam}}$ 去重对齐，12 共享关节子集，`~8.4–9.1 Hz`。

---

## 二、Episode 训练与评测协议

- **切片规格**：`EP_LEN = 22`，前 `INIT_FRAMES = 5`（`a[:, :5] = True`）初始化，后 `17` 步（`t = 5..21`）自由闭环推演。
- **训练缺失分布**：`TRAIN_K = {0, 1, 2, 4, 6, 8}`，统一使用 `audits/phase217/episodes/MANIFEST.json` 的 `fit_train`（`61` 会话）与固定 `np.random.default_rng(seed)` 抽样计划（每 epoch `8,192` 条，`batch_size = 64`，`128` 更新步），所有对比模型接收**完全逐位一致的训练序列与缺失掩码**。
- **损失与多人对齐**：统一使用与 `M2-RR` 同源的帧级匈牙利二分匹配集合损失 `frame_set_permutation_loss`（`pose_loss + 0.25*extra + 0.10*card`；全有效 `P=2` 序列与 `fast_set_loss_2p` 数学等价）。推理阶段同样严禁读写任何未来步 `t' > t` 或 GT 身份。
- **两种缺失协议明确分列**：
  1. **`Pose-Observation Dropout`**：掩蔽预先导出的干净连续前端姿态序列（分离运动恢复本体能力）。
  2. **`Raw Radar Dropout` (`HIBER R1` / `MM-Fi RawPointCloudDropout`)**：在真实原始热力图/点云滑窗层实施缺失屏蔽，重现首帧触发真实前端历史残缺/复制畸变（如 `RAPTR` `[t, t]` 复制策略 `R1`）。

---

## 三、连续长流协议与 `CausalRefresh` 公平性边界（Section 七专项核查）

1. **原始 `M2-RR` vs `M2RR_CausalRefresh` 本质差异**：
   - `M2-RR` 主体权重（`T2_seed{12345,2026,3407}`）完全未变，但在 `22` 帧短切片中仅于 `t=0..4` 调用一次编码器 `self.e` 后即交由 `GRUCell` 单步推进。
   - **长流状态陈旧问题**（Phase 2.45 实测）：当 `M2-RR` 不刷新直接连跑 `T = 590` 帧长流（`UnresetStream`）时，`self.e` 的初始状态因长期累积逐步偏离短训分布，致使 `HIBER 10% Burst` 达 `46.05 cm`（相同盲区若切回 22 帧短窗仅 `14.30 cm`）。
   - `m2rr_causal_refresh_rollout`（`tools/phase245_frozen_eval_and_export.py:94-137`）在不改动任何模型权重的前提下，在每步观测恢复 (`ob=True`) 时仅用**最近 5 帧因果观测/预测缓冲 `(hu, hob, hdt, hsrc)`** 重算 `self.e` 状态替换隐状态（`+0.255 ms/frame`, `1.69×`）。
2. **历史成绩严格隔离声明**：
   - Phase 2.34 密封测试集（`HIBER MULTI val` `21.49 cm`、`WALK` `23.47 cm`、`MM-Fi TEST` `15.13 cm`）均是在 **`22` 帧短 Episode 协议 + 原始 `M2-RR`** 上跑出，**未使用 `CausalRefresh`**。绝不允许将历史 Episode 测试成绩张冠李戴为 `CausalRefresh` 版本成绩；同样，`M2RR_CausalRefresh` 目前仅在 `fit_holdout` 与 `MM-Fi dev` 验证。
3. **长流状态下各新基线的公平状态更新规则（预先冻结）**：
   - **滑窗确定性模型（`SiMLPeAdapted`, `GCNextAdapted`, `EqMotionAdapted`, `CausalTCNRecovery`）**：天然基于定长因果历史窗（`L=5` 或 `W=15`）前向计算，**无长期递归隐状态漂移问题**，连续流中逐帧滑动最近 $L$ 帧因果历史即可（无需也不可人为强加额外未来帧）。
   - **全序列循环模型（`VanillaGRU`, `CausalMambaAdapted`, `GRUDAdapted`, `M2RR`）**：
     - 在 `0%–80%` 连续流基准中，统一先按模型各自**原生不重置（Unreset Continuous）**方式推进全序列 `t=5..T-1`，同时将 **`M2RR_Unreset`** 与 **`M2RR_CausalRefresh`** **两行同时报告**，让审稿人清晰看到长流状态漂移影响与刷新收益；
     - 若需测试 `CausalMambaAdapted` / `GRUDAdapted` 的公平周期性因果复位变体（如每当连续观测满 `5` 帧时可选用 trailing 5 帧因果重热状态），必须预先在评测脚本冻结并在表中显式标注 **`(w/ 5f-WarmRefresh)`** 对照，不隐匿原始无刷新版本。
   - **前端重现策略对齐**：同一主对比内，所有后端固定接入完全相同的观测前置输入（例如 HIBER Raw 均接入同一 `RAPTR + Q-B1 + R1` 观测流，MM-Fi 均接入同一 `IndependentPT + 150pt` 流），消除前端差异混杂。
