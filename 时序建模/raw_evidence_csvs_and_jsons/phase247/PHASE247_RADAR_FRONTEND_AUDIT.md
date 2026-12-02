# Phase 2.47 雷达姿态估计前端基线审计报告 (`PHASE247_RADAR_FRONTEND_AUDIT.md`)

> 本报告对应 Phase 2.47 补充任务 **Stage A–E（只读审计与方案设计）**，系统盘点 Phase 0–2.45 已有 `RAPTR`、`Independent PointTransformer` 与第一篇论文前端资产，厘清“原始前端”与“后端补全流水线”的统计边界，未启动 GPU 训练、未修改第一篇工程、未重训 `RAPTR`、未触碰密封测试集。

---

## Stage A：原始 `RAPTR` 历史资产与 6 种系统口径辨析

### 1. 已核实冻结资产
- **官方权重**：`checkpoints/raptr_multi_1.ckpt`（`83,070,396` 字节，`SHA-256 = 6e5f7700cc...832f03`，上游 `merlresearch/radar-pose-transformer` commit `82be0bf...`，`401` 张量 `strict=True` 加载，`7,167,700` 参数）。
- **因果 Layout 修复**：Phase 0.1–0.2 已发现上游 `src/networks/transformer.py` 中 5 层 `nn.MultiheadAttention` 默认 `batch_first=False` 导致跨批/未来帧泄漏；`rmsr/attention_layout.py` 在不改原权重的前提下修复为 `per_sample / fp32 / canonical_sample`，使 `04_15` 未来扰动差由 `0.0953888 m` 降至精确 `0.0`。
- **Q-B1 选择器校准**：`audits/phase13/calibration/calibration.pt`（`SHA = 7ff4f718...`，仅用 `fit 82 sess` 离线分数 Otsu 拟合，`0` 可训参数）。
- **已有历史推理目录**：
  - `audits/phase02/PHASE02_VALIDATION_COMPARISON.csv`：`MULTI val (5,900/5,155 帧)` 原版 GT 条件匹配前向 (`20.63 cm`) vs 全 10 Query GT-free 无选择 (`394.15–399.11 cm`)。
  - `audits/phase13/gpu_p1_raw_11210`：`MULTI holdout (5,310) + val (5,900)` 真实 GPU 推理（**注：其 `missing` 段使用了 Hold/弃权，且原始缓存采用了 `R0` 历史窗**）。
  - `audits/phase13/gpu_p2_walk_6490`：`WALK val (6,490 帧)` 真实 GPU 推理（`Clean=21.50 cm, P=69.60%, R=97.33%, Cov=98.92%`）。
  - `audits/phase245/cache/hiber_holdout_raw_clean_dup_r1.pt`：`fit_holdout (21 sess × 590 帧)` 上的 `R1` 双通干净/复制缓存。

### 2. 六类不可混同的系统定义

| 编号 | 准确名称 | 缺失步内部行为 | 已有数据可用性（不得张冠李戴） |
| :---: | :--- | :--- | :--- |
| **1** | **原始 `RAPTR` (GT-free All-Query / Orig-Conditional)** | 无 Q-B1，10 个 Query 全部输出（或原版 GT 匹配） | 仅 `PHASE02_VALIDATION_COMPARISON.csv` Clean 5,900/5,155 帧；**GT-free 无 Q-B1 为 `394–399 cm`**（不可用） |
| **2** | **`RAPTR + Q-B1 (Native Dropout)`** | `available=False` 时跳过前向、**输出为空 `[]`**（不 Hold） | Phase 1.3 `gpu_p1_raw_11210` 与 `gpu_p2_walk_6490` 已跑完前向推理，**但当时的 `SUMMARY.csv` 混入了 Hold 或只报了阶段拆分**；需用已有 `PREDICTIONS.pt` / `holdout` 离线按 Native 规则重算（无需重跑 `RAPTR`！） |
| **3** | **`RAPTR + Q-B1 + Zero Input`** | 缺失帧向冻结 `RAPTR` 喂入**全零 RA/RE 热力图**强行推理 | **历史尚未运行**，需一次只读冻结 GPU 推理以检验“雷达断帧黑屏但前端强制吐数”行为 |
| **4** | **`RAPTR + Q-B1 + Hold` (`B0`)** | 缺失步直接保留上一观测到的 `Q-B1` 姿态，重现配 `R0/R1` | **已完整存在**（Phase 2.34 `HIBER MULTI val 40.70 cm`, `WALK val 45.59 cm`） |
| **5** | **`RAPTR + Q-B1 + Kalman / 其它后端`** | 缺失步分别使用 `Kalman / VanillaGRU / CausalTCN / SiMLPe` 及 Phase 2.47 新基线 | 已有基线已封存在 Phase 2.34 CSV；新基线待 Phase 2.47 训练后填入 |
| **6** | **`RAPTR + Q-B1 + RMSR (M2-RR)`** | 缺失步使用 `M2-RR` 闭环因果运动恢复（`R1` 重现 / 连续流配 `CausalRefresh`） | **已完整存在**（`MULTI val 21.49 cm`, `WALK val 23.47 cm`, `fit_holdout Burst 0-80%`） |

> **关键防误写禁令**：绝对不能把 `B0_Hold (40.70 cm)` 写成“原始 `RAPTR`”，更不能只挑有输出帧计算 `Conditional MPJPE (21.3–22.3 cm)` 就宣称原生雷达无需恢复。

---

## Stage B：原始前端缺失统一评价规范（防作弊口径）

针对 `RAPTR Clean`、`RAPTR Native Dropout`、`RAPTR Zero Input`、`RAPTR + Hold`、`RAPTR + RMSR` 与 `MM-Fi IndependentPT` 对应项，强制实行**双层面 8 指标同步汇报**：
1. **`Clean MPJPE (cm)`**：仅 $k=0$ 洁净参考（所有同一前端的方法该值应一致或标明微小滤波差别）。
2. **`Missing MPJPE (cm)`**：
   - 若方法对缺失帧产出预测（`Zero Input`、`Hold`、`Kalman`、`RMSR`）：严格在**全部缺失帧**按逐帧二分匹配计入 MPJPE；若某缺失帧漏出空输出（如 `Zero Input` 被 `Q-B1` 全部拒绝），**绝不能悄然剔除！须如实记录并伴随 `Recall / Coverage` 大幅下跌**。
   - 若协议定义缺失步“无输出”（**`RAPTR Native Dropout` / `IndependentPT Native Dropout`**）：**`Missing MPJPE` 强制填写 `N/A (No Output)`**，严禁伪造数值或排除缺失帧后只报观测帧误差！
3. **`Full MPJPE (cm)`**（针对全流有输出者）：全序列 `All-Rollout` 平均误差；对 Native Dropout 同样标 **`N/A (Incomplete Stream)`**，不得用观测帧子集均值冒充 `Full MPJPE`。
4. **`Root Error (cm)`** 与 **`Root-relative MPJPE (cm)`**（在有效预测/补全帧上统一汇报，标明覆盖率）。
5. **`Precision`、`Recall`（0.5 m 3D 检测阈值）与 `Matched Coverage`（每帧被成功预测且匹配的人数比例）**：
   - 示例：在连续流 `20%` 或 `Episode 缺失`下，`RAPTR Native Dropout` 的 `Recall` 与 `Matched Coverage` 必然按缺失比例等幅掉至 **`~70%–75%`**，一眼暴露其连续感知断档短板；而 `RAPTR + RMSR` 则把有效输出覆盖率拉回 **`96.9%–100%`**（`F1 = 0.9694`）。

---

## Stage C：MM-Fi 前端资产复用盘点

- **`Independent PointTransformer` (`IndependentPT_fittrain_best_dev.pt`, `8,004,515` 参数)**：
  - `fit_train -> dev` 完全独立从零训于 `24` 训练被试、`best_epoch = 11` 选于 `8 dev`，已完整生成 `fit_train / dev / test` 的冻结前向缓存（`audits/phase231` / `phase233` / `phase234/mmfi_final/cache`）。
  - **可零重跑直接复用**：`Clean (12.90 cm)`、`IndependentPT + Hold (B0: 15.89 cm)`、`+ Kalman (16.74 cm)`、`+ RMSR (15.13 cm)`（来自 `PHASE234_MMFI_TEST_FINAL.csv`）。
  - **`IndependentPT Native Dropout`**：仅需从 `test_indep_frontend_cache.pt` 与相同 `6,048` 掩码统计其 `Precision / Recall / Matched Coverage`，缺失帧 `Missing MPJPE = N/A`，**无需重训前端**。
  - **`IndependentPT Zero Input`**：待批复后将全零点云 `[5, 150, 5]` 过一遍冻结 `IndependentPT`（`~3.49 ms/frame`，216 序列仅约 `1–2 分钟`），实测全零点云输入是否坍缩至原点/训练集均值姿态！

---

## Stage D：第一篇论文前端与公开前向资产跨前端适用性（只读审计）

| 前端模型 | 来源与已有冻结资产 | 输入模态与拓扑兼容性 | 跨前端适配 RMSR 可行性与结论 |
| :--- | :--- | :--- | :--- |
| **`RAPTR`** | `/home/jlh/temprol/RMSR/checkpoints/raptr_multi_1.ckpt` (`7.17M` 参数) | HIBER 双视角 2 帧 RA/RE `[2,160,200]` $\to$ HIBER-14 世界米制 | **原生完全兼容**（已用于 RMSR 全部 HIBER 主实验）。 |
| **Paper 1 `Ours`** (`temporal_ghost_v1` / DRS) | `/home/jlh/raptr/logs/hiber_temporal_ghost_v1_seed12345/multi/seed12345/full/checkpoints/best.ckpt` (`val/mpjpe = 18.32 cm`, 5,155 帧) | HIBER 双视角 **8 帧历史窗口** RA/RE $\to$ HIBER-14 世界米制 | **输出格式 100% 兼容 RMSR**（同样输出 `[B, 10, 14, 3]` 查询集合，可经 `Q-B1` 或独立校准接入 `M2-RR`）。<br>**两种实验协议严格区分**：<br>1) **冻结 RMSR 零调参迁移**：直接将冻结 `T2 M2-RR` 接在 Paper 1 `Ours` 8 帧前端之后（验证跨更强前端的即插即用性，需核查 8 帧滑窗重现策略，严禁混入 Paper 1 核心模块）；<br>2) **重新训练 RMSR 后端**：用 `Ours` 输出重缓存重训 `M2-RR`。当前优先仅将 **方案 1（零训练冻结迁移试验）** 列入可选加分预算，不改第一篇代码、不引入 DRS/GhostMix。 |
| **`HRRadarPose`** (`ipl-uw/RT-POSE`) | `/home/jlh/raptr/code/baselines_official_20260806/hr_radar_pose_rt_pose`（仅在 `/home/jlh/raptr/logs/adapted_baselines_raptr_seed12345_recovery_v1` 有非原版适配训练日志 `ep8 val=29.33 cm`） | **原生输入为 4D 雷达张量** `[1,1,16,64,160]`，官方仓无预训练权重 | 原生输入模态与 HIBER 2D 视图不等价，Paper 1 adapted 版非官方原权且精度较弱 (`29.33 cm`)，不作为强代表前端迁移对象。 |
| **`Person-in-WiFi 3D`** | `/home/jlh/raptr/code/baselines_official_20260806/person_in_wifi_3d`（无官方预训练权重） | **原生输入为 Wi-Fi CSI 张量** `[1,3,3,20,60]` | 跨模态适配（非毫米波雷达原生），不纳入雷达前端迁移。 |
| **`milliMamba`** (WACV 2026) | `NYCU-MAPL/milliMamba` (`6c6fe4e`) | `TransHuPR` 原始 Chirp/Range/Azimuth/Ele 双雷达张量 $\to$ **2D COCO 关键点**，依赖 Py3.10 + `torch 2.1+cu121` + `mamba-1p1p1` + **双向 `Mamba4scan`** | **高成本不兼容**：数据集/任务（2D COCO AP vs 3D 米制骨架）、CUDA 版本及非因果多向扫描均不兼容，仅可在相关工作对比，**不予强行接入**。 |
