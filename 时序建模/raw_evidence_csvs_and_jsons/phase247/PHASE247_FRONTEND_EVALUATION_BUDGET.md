# Phase 2.47 雷达前端只读冻结评价预算 (`PHASE247_FRONTEND_EVALUATION_BUDGET.md`)

> 本轮**零新训练 `RAPTR`、零重训 `IndependentPT`、零改动第一篇工程、不触碰密封测试集**；下表列出获批执行冻结评价与缓存重算时的真实算力预估（全部基于 RTX 5090 D v2 实测速度校准）。

---

## 一、无需 GPU 训练、立即可复用与最小冻结推理清单

| 编号 | 评价任务 | 所需步骤与底层复用 | 预计 GPU / CPU 耗时 | 是否触碰密封 `val / TEST` | 当前状态 |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **F1** | `RAPTR Clean`、`RAPTR + Hold (B0)`、`+ Kalman`、`+ M2-RR`（HIBER MULTI/WALK） | 直接复用 `Phase 1.3` 与 `Phase 2.34` 已封存 CSV/JSON | **`0.00 GPUh`** | 已在 Phase 2.34 完成 | **已存在，直接复用** |
| **F2** | `IndependentPT + Hold`、`+ Kalman`、`+ M2-RR`（MM-Fi TEST 216） | 直接复用 `Phase 2.34` `PHASE234_MMFI_TEST_FINAL.csv` | **`0.00 GPUh`** | 已在 Phase 2.34 完成 | **已存在，直接复用** |
| **F3** | **`RAPTR Native Dropout`**（全 `Precision / Recall / Matched Coverage` 严格重算） | 纯 CPU 读取已缓存 `Clean` 预测与统一缺失掩码重算 Coverage/P/R，`Missing MPJPE` 显式填 `N/A` | **`0.00 GPUh`**（CPU 约 `2–3 min`） | 若先跑 `fit_holdout` 则零触碰；`val` 仅作只读统计 | 待授权统计 |
| **F4** | **`IndependentPT Native Dropout`**（Coverage/P/R 统计） | 纯 CPU 读取已有 `test_indep_frontend_cache.pt` 与 `6,048` 掩码统计 | **`0.00 GPUh`**（CPU `< 1 min`） | 仅只读读取既有 cache | 待授权统计 |
| **F5** | **`RAPTR Zero Input` 冻结前向**（missing 步传全零 `[2,160,200]` 进 `RAPTR`） | 对 `fit_holdout` (`21 sess`) 或 `MULTI val` (`10 sess`) 仅前向推理 1 遍（按 Phase 1.3 `16.3 ms/frame` 实测，约 `3 min` / pass） | **`~0.05 GPUh`** (`fit_holdout`) / **`~0.08 GPUh`** (含 `val`) | 先在 `fit_holdout` 跑；`val` 待封存批复 | **最小补充推理项** |
| **F6** | **`IndependentPT Zero Input` 冻结前向**（全零 `[5,150,5]` 进冻结 `PT`） | 单次前向推理 `bs=64` 仅需 `1` 次全零前向即可得全零伪预测向量 + 按 `6,048 eps` 映射对齐（按 `3.49 ms/frame` 实测 `< 10 s`！） | **`< 0.01 GPUh`**（仅几十秒） | 可先在 `dev` 验证，获批后对 `TEST` 统计 | **极低成本补充项** |
| **F7** *(可选加分)* | **第一篇 `Ours` 8 帧前端 -> 冻结 `M2-RR` 跨前端迁移对照**（`fit_holdout` 仅推理） | 复用 `/home/jlh/raptr/logs/hiber_temporal_ghost_v1_seed12345/.../best.ckpt` 导出 `fit_holdout` 缓存（约 `3 min`）再跑冻结 `M2-RR` | **`~0.08 GPUh`** | 仅 `fit_holdout`（不碰密封 `val`） | 可选跨前端扩展 |

---

## 二、汇总预算决策参考

- **零新训练纯前端基线最小补全包（`F3 + F4 + F5 + F6`）**：总计仅 **`~0.06–0.09 GPUh`**（约 **4–6 分钟** RTX 5090 单卡冻结推理），即可把 `RAPTR Clean / Native Dropout / Zero Input` 与 `IndependentPT Native / Zero Input` 全部精确数补全进论文系统对比表。
- 若另加 `mmPred 80ep` 在 `MM-Fi TEST (216)` 上的一遍局部推理（`~0.08 GPUh`）与 `CausalRefresh` 在密封集评估（`~0.15 GPUh`），全部只读冻结推理合计也仅约 **`~0.35 GPUh`**（约 `21` 分钟）。
