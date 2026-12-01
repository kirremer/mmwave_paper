# RMSR Phase 2.43 C 消融实验方案：Free Rollout vs Teacher Forcing (`PHASE243_C_ABLATION_PLAN.md`)

**目的**：独立验证 RMSR 第三大核心创新点 **Long-Horizon Causal Motion Learning** 中 **多步闭环自回归训练（Free Autoregressive Rollout）** 的真实必要性，排除审稿人对“收益仅来自训练样本覆盖更长 `k`”的质疑。

---

## 一、对照组设置（严格控制单一变量）

| 组别 ID | 训练模式 (`train_forward`) | 推理模式 (`eval_forward`) | 实现方式与参数量 | 复用 / 新增 |
| :--- | :--- | :--- | :--- | :--- |
| **`C0`** | **Free Rollout (`tf_prob = 0.0`)** | Free Rollout (`M2RR.rollout`) | `rmsr.phase2.m2_rr.M2RR` (`202,666` params) | **直接复用冻结 `T2_seed12345`**（零重训） |
| **`C1`** | **Teacher Forcing (`tf_prob = 1.0`)** | **严格 Free Rollout (`M2RR.rollout`)** | `rollout_c_ablation_train(..., gt=y, tf_prob=1.0)` (`202,666` params) | 隔离目录新增单种子训练 (`seed=12345`) |
| **`C2`** | **Scheduled Sampling (`tf_prob: 1.0 → 0.0`)** | **严格 Free Rollout (`M2RR.rollout`)** | 随 Epoch `1..20` 线性衰减 `tf_prob = 1.0 - (ep - 1) / 19.0`，使用独立 `torch.Generator(seed=12345)` | 隔离目录新增单种子训练 (`seed=12345`) |

---

## 二、训练期 vs 推理期严格隔离机制

1. **Teacher Forcing 只发生在训练期**：
   - 在 `C1` / `C2` 训练前向 `rollout_c_ablation_train`（`rmsr/phase2/phase243_ablations.py:107-167`）中，仅当缺失步 `a[:, i] == False` 且采样命中 `use_tf == True` 时：
     - 用前一帧真实 GT（仅按当前轨迹槽因果对齐：`gt_prev_aligned = align_poses_causally(cur, gt[:, i-1]).detach()`）替换模型上一步预测 `cur` 作为输入 `u_miss`；
     - 下一步携带 `gt_curr_aligned = align_poses_causally(gt_prev_aligned, gt[:, i]).detach()` 进入后续递推，从而阻断预测位姿漂移通过输入端的梯度自反馈（Exposure Bias 未在训练时暴露）。
   - **关键不变量**：输出张量仍保留所有缺失步的模型预测 `res["pose"]`（shape 严格为 `[B, 17, 2, 14, 3]`），因此 **`C0 / C1 / C2` 对 `lf(outputs, y)` 贡献完全相同的监督帧数与丢失步损失接口**。
2. **推理期强制零泄漏**：
   - 验证选优（`fit_holdout`）与测试评测全部统一且强制调用原生无 GT 接口 `model.rollout(p, a)`（闭环 Free Rollout），绝对不允许读取 `gt`！

---

## 三、全部锁定不变的训练与评测条件

- **训练集 / 验证集**：`MANIFEST.json` 冻结 `fit_train`（`61` 会话）训练，`fit_holdout`（`21` 会话）评测；绝对隔离 `validation` 与 `WALK`。
- **`TRAIN_K`**：`{0, 1, 2, 4, 6, 8}`
- **`seed`**：`12345`；**`hidden_dim`**：`128`；**参数量**：全部 `202,666`
- **Episode 采样计划**：精确复用 `build_plan(fit_train, (0,1,2,4,6,8), 12345, 20)`（已通过断言与 `PHASE224_T23_SAMPLE_PLAN.json` 前 5 epoch 及 `PHASE225_RUNTIME.json` 累计 **`573,787` 监督缺失帧**完全一致）。
- **优化器与更新次数**：`AdamW(lr=1e-3, weight_decay=1e-4)`，`batch_size=64`，`8,192` eps/ep × `20` ep = **`2,560` 次更新**，`grad_clip=1.0`，无 LR scheduler。
- **Checkpoint 选择规则**：严格 `best_seen`（仅按训练可见长度 `k ∈ {0, 1, 2, 4, 6, 8}` 的 `fit_holdout` 平均 MPJPE 选点，禁止偷看 `k ∈ {3, 5, 12}`）。

---

## 四、报告与判据指标

- 统一报告 `fit_holdout` 上 **`k = 0 (clean)`、`k = 1`、`k = 4`、`k = 8`、`k = 12`（unseen extrapolation）** 的 `missing-only` 与 `all_rollout` MPJPE（cm），及 **`k = 12` 逐帧步长误差（Step `t = 1..12` missing 与 `Step 13 reapp_1`）**。
- 同时记录训练期收敛与测试期预测 `delta_norm` / `state_norm`，定量检验 `C1 (Teacher Forcing)` 是否因训练-推理分布失配而在未见长缺失 `k=8, 12` 出现显著退化，以及 `C2 (Scheduled Sampling)` 与 `C0 (全程 Free Rollout)` 的差异。
