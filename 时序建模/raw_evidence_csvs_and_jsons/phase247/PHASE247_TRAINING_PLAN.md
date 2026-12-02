# Phase 2.47 公平训练计划与执行方案 (`PHASE247_TRAINING_PLAN.md`)

> 本文件依据最终审定的 **8 组新增训练任务（HIBER 5 组 + MM-Fi 3 组）** 与“**短程 Pilot -> 同预算（Plan A）+ 充分收敛（Plan B）双口径 -> 无测试集调参**”原则制定。**当前阶段尚未执行任何 GPU 训练或测试集访问，以下方案等待正式授权后启动。**

---

## 一、最终确定基线范围（禁止无限扩张）

1. **保留历史冻结基准**：`Hold (B0)`、`CausalKalman`、`VanillaGRU (71.9k)`、`CausalTCN (160k)`、`SiMLPe (9.1k)`；`B1_ConstVel` 与 `B2_DampedVel` 从正文主表移至补充材料（保留全部历史数据）。
2. **HIBER 新增 `5` 组**（在 `HIBER MULTI fit_train (61 sess) -> fit_holdout (21 sess)` 训练与选模；冻结后在 `HIBER WALK` 零调参迁移评测）：
   - `HIBER-G1`: **`GRUDAdapted`**（经典 `obs_mask + \Delta t` 衰减循环对照，`94,520` 参数）
   - `HIBER-G2`: **`GCNextAdapted`**（AAAI 2024 动态图卷积运动预测，`76,210` 参数）
   - `HIBER-G3`: **`EqMotionAdapted`**（CVPR 2023 E(3) 多人等变预测，`136,132` 参数）
   - `HIBER-G4`: **`CausalMambaAdapted`**（COLM 2024 单向因果 Mamba 精确 PyTorch Recurrence，`149,130` 参数）
   - `HIBER-G5`: **`VanillaGRU_203k`**（`hidden_dim = 232`，实测 **`202,578` 参数** vs `M2-RR` `202,666`，**严格参数差 `-0.043%` < 2%**）
3. **MM-Fi 新增 `3` 组**（在固定 `24 fit_train -> 8 dev` 跨被试划分及冻结 `IndependentPT` 前端上训练，单人 `P=1`）：
   - `MMFi-G1`: **`GRUDAdapted`**（`94,520` 参数）
   - `MMFi-G2`: **`GCNextAdapted`**（`76,210` 参数）
   - `MMFi-G3`: **`CausalMambaAdapted`**（`149,130` 参数）
4. **暂不执行**：`HumanMAC`、`DePOSit`、`iTransformer`、`TimesNet`、`Causal-SAITS`；不增加新数据集，不重训 `RAPTR`，不改 `RMSR` 主体。

---

## 二、执行前硬性防翻车门禁：短程 Pilot（先导验证）

在启动 20–60 轮全量训练前，先在 `fit_train -> fit_holdout` / `MM-Fi dev` 上跑一次 **2-epoch 短程 GPU Pilot**：
- 验证 48 层 `GCNextAdapted`（Gumbel-Softmax 动态路由 `tau` 在 GPU 上的显存与每步真实秒数）与 `EqMotionAdapted`（`28`-节点交互图 `P=2`）无 OOM、无梯度 NaN/爆炸、真实单 epoch 耗时准确校准后续总预算；
- 预计 Pilot 总计仅 **`~0.12 GPUh`**。

---

## 三、双轨公平训练方案（Plan A vs Plan B，严格在开发集选模）

审稿中“机械限制 20 epochs 可能对非 RNN 架构不公平”，因此设置**同预算基准 + 充分收敛基准**双轨报告：

| 方案维度 | Plan A：严格同预算对照 (`Same-Budget`) | Plan B：原生充分收敛对照 (`Full-Convergence on Dev`) |
| :--- | :--- | :--- |
| **训练集与切片** | 完全相同的 `fit_train`（HIBER 61 sess / MM-Fi 24 subj），`TRAIN_K={0,1,2,4,6,8}`，逐位一致抽样计划 | 相同训练数据与 `TRAIN_K={0,1,2,4,6,8}`，零访问 `val`/`WALK`/`TEST` |
| **轮数与更新** | 固定 `20 epochs`，`8,192` eps/ep，`bs=64`（`2,560` updates），选 `fit_holdout / dev seen` 最优 | 检查 Ep 1–20 收敛斜率：若第 15–20 轮在 `fit_holdout/dev` 仍明显下降（`>0.15 cm/5ep`），延长至 **`40–60 epochs`**（含 Cosine LR 退火 + 模型适配初始化/学习率） |
| **优化器与调度** | `AdamW(lr=1e-3, wd=1e-4, clip=1.0)`（或 `EqMotion` 若梯度大则对比 `5e-4`） | 允许基线采用原生推荐优化器与学习率：`GCNext` (`AdamW lr=3e-4->1e-5 Cosine`, $\tau: 5\to 1$ 退火), `EqMotion` (`Adam lr=5e-4 Step/Cosine`), `CausalMamba` (`AdamW lr=1e-3->1e-5 Cosine`), `GRUD` (`AdamW lr=1e-3 Cosine`) |
| **损失函数** | 统一逐帧集合置换损失 `frame_set_permutation_loss`（确保全量 Pose 监督无偏） | 保持同目标损失函数（保证可微几何一致），禁止使用测试集标签或指标挑选 epoch |
| **随机数种子路线** | **阶段一（单种子 `12345` 筛选与验证）** $\to$ **阶段二（对主表最终入围对比模型补齐 `2026, 3407` 形成 `3-seed`）** | 若 Plan B 某模型相比 Plan A 已有实质收敛改善，则主表同时标注 `(20ep)` 与 `(Conv-ep, val/dev selected)` |

> **选模铁律**：所有模型（无论 Plan A 还是 Plan B）只能依据 **`HIBER fit_holdout`** 与 **`MM-Fi dev`** 曲线挑选 `best_seen.pt` 与是否延长 epoch；**严禁查看或利用 `HIBER MULTI val`、`HIBER WALK val` 或 `MM-Fi TEST` 来调超参、选轮数或早停**。仅在全部 8 组训练冻结并在 `fit_holdout/dev` 定版后，才申请一次一次性只读封存评估。
