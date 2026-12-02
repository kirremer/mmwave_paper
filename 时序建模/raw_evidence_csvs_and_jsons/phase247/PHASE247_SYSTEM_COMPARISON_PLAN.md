# Phase 2.47 Stage E：系统级与后端级双横向对比规划 (`PHASE247_SYSTEM_COMPARISON_PLAN.md`)

> 清晰区分“**雷达前端本身在真实缺失下的失效表现**”与“**固定前端后各运动恢复后端的对比能力**”，彻底杜绝概念混淆。

---

## 一、主表架构 1：原始雷达姿态前端 vs 完整 RMSR 端到端系统（系统级对比表）

说明：**证明为何仅有单帧/短窗雷达前端无法在真实间歇传感流中独立工作，必须搭配后端运动恢复**。

| 系统配置（固定 `HIBER MULTI` 与 `MM-Fi TEST`） | Clean MPJPE | Missing MPJPE | Full Rollout | Root / Rel | 3D Precision | 3D Recall | Matched Coverage | 结论意义 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **HIBER `RAPTR Clean` (`Q-B1`)** | `22.92` *(流 `21.27`)* | `N/A` | `22.92` | `—` | `0.9878` | `0.9731` | `0.9852` | 前端正常感知上限参照 |
| **HIBER `RAPTR Native Dropout`** | `22.92` | **`N/A` (无输出)** | **`N/A` (断流)** | `N/A` | 待重算 | **显著下降** | **按缺失率暴跌** | 揭示原生检测器遇盲区即“静默失明” |
| **HIBER `RAPTR Zero Input`** | `22.92` | 待冻结推理 | 待冻结推理 | 待测 | 待测 | 待测 | 待测 | 揭示雷达全零输入下强制前向的退化/错检模式 |
| **HIBER `RAPTR + Q-B1 + Hold`** (`B0+R0`) | `22.92` | `40.70` | `27.89` | `39.48 / 17.16` | `0.9163` | `0.9163` | `1.0000` | 最简连续维持：严重位置滞后 |
| **HIBER `RAPTR + Q-B1 + RMSR (M2-RR)`** | `22.92` | **`21.49`** | **`22.59`** | **`18.36 / 12.04`** | **`0.9694`** | **`0.9694`** | `1.0000` | **端到端系统：在补全 100% 缺失步的同时将误差压低至接近 Clean 水平** |
| **MM-Fi `IndependentPT Clean`** | `12.90` | `N/A` | `12.90` | `—` | `—` | `—` | `1.0000` | 点云前端基准精度 |
| **MM-Fi `IndependentPT Native / ZeroIn`** | `12.90` | `N/A` / 待测 | `N/A` / 待测 | 待测 | 待测 | 待测 | 待重算 / 待测 | 显式呈现缺帧覆盖率损失或零输入伪预测 |
| **MM-Fi `IndependentPT + Hold`** | `12.90` | `15.89` | `13.98` | `12.39 / 10.50` | `—` | `—` | `1.0000` | 无学习时域保持 |
| **MM-Fi `IndependentPT + RMSR (M2-RR)`** | `12.90` | **`15.13`** | **`13.77`** | **`11.97 / 9.97`** | `—` | `—` | `1.0000` | 点云域同样保持全年表最低误差 |

---

## 二、主表架构 2：固定相同雷达前端，不同运动恢复后端对比（对应 Table 2 & Table 3）

在完全相同的冻结前端观测序列（HIBER `RAPTR+Q-B1 R1 / Pose` 与 MM-Fi `IndependentPT`）下，横向比对：
- 传统滤波：`Hold`、`CausalKalman`（`Const.Vel` / `Damped.Vel` 移入补充材料）；
- 经典及缺失循环核：`VanillaGRU (72k)`、`VanillaGRU_203k (h=232, -0.043% 容量严格匹配)`、`GRUD (Sci.Rep'18)`；
- 现代时序与图预测：`CausalTCN`、`SiMLPe (WACV'23)`、`GCNext (AAAI'24)`、`EqMotion (CVPR'23, HIBER)`、`CausalMamba (COLM'24)`；
- 生成式局部预测对照（单栏分离）：`mmPred (AAAI'26, MM-Fi 局部 Rel ADE10/FDE10)`；
- 本文方法：`M2-RR (RMSR)`（及长流 `Unreset` vs `CausalRefresh`）。

> **多前端迁移附加对照（视预算可选）**：在 `fit_holdout` 上用第一篇 `Ours` 8 帧前端验证冻结 `M2-RR` 即插即用迁移，说明后端恢复框架不绑定单一 `RAPTR` 权重。
