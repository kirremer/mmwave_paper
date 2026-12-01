# Paper 2 最终投稿前核查与可选补充实验清单 (`PAPER2_FINAL_SUBMISSION_CHECKLIST.md`)

**当前文档状态**：**Writing & Evidence Chain Verified（无虚构数据、无架构误写、零测试集泄漏）**。若存在需要补充的实验，本文档**仅作登记与预算评估，不启动 GPU 训练**。

---

## 一、待审定补充实验登记表（仅登记，不自动启动）

| 优先级 | 建议实验项 | 缺失原因与审稿风险 | 预计 GPU 预算 | 当前稿件处置方式 |
| :---: | :--- | :--- | :---: | :--- |
| **P1（强烈建议，若目标冲刺 CVPR/ICCV/ECCV 正刊）** | 在密封 **`HIBER MULTI val` (`10 sess`)**、**`HIBER WALK val` (`11 sess`)** 与 **`MM-Fi Official TEST` (`216 seqs`)** 上运行一次只读冻结评估以验证 **`M2RR_CausalRefresh`**（连续流 `0%–80%` 与单隙对照） | 当前 `CausalRefresh` 仅在 `HIBER fit_holdout` 与 `MM-Fi dev` 上验证通过，尚未在密封测试集进行盲测证实 | **`~0.15 GPUh`**（仅冻结前向推理，约 9 分钟，零训练） | 已在 4.4.1 与 5.2 节明示其“开发集验证边界” |
| **P1（建议，消除容量最后微弱差）** | 增补一组严格参数匹配 **`VanillaGRU_203k`**（精确调 `hidden_dim=230` 匹配 `~202,666`）对照 | 目前 `Cap_VanillaGRU_200k`（`h=212`）实测 `172,398` 参数（`M2-RR` 的 `85.1%`），严格挑剔审稿人仍可追问余下 30k 参数差 | **`~0.32 GPUh`**（单种子 20 ep 约 19 分钟） | 已在 4.3 节如实披露 `172,398 vs 202,666` 非严格等参 |
| **P2（视审稿需求可选）** | 为 Phase 2.43/2.45 新增消融组（`A0_NoSource`, `A1_NoDeltaT`, `Cap_VanillaGRU`, `T0_Short_20ep`, `C1`, `C2`, `D0`, `D1`, `D3`）补齐其余两个随机种子（`2026, 3407`） | 目前上述 9 组为 `seed=12345` 单种子配对 Bootstrap；`A1_NoDeltaT` 微弱反超（`-0.062 cm`）需多种子确认是否属单种子随机波动 | **`~5.5 GPUh`**（9 组 × 2 种子 × 18.3 分钟） | 已在正文与表注中显式声明 `1-seed` 范围与 Bootstrap 统计意义 |
| **P3（按投稿定位决定）** | 在 **`mRI TEST` (`4` 密封被试)** 执行一次零调参封存测试，或在自然空帧上测试轻量动静门控与完整 `mmPred`（加 Pelvis 头 + 缺失重训） | 当前仅使用 `mRI val`（未触碰 `TEST`），且 `mmPred` 未重训用于随机缺失与全局平移任务 | `mRI TEST`: `~0.05 GPUh`；`mmPred` 适配重训: `~2.5–3.5 GPUh` | 已在 4.2.2 与 4.5 节完整交代范式差距与适配预算 |

---

## 二、写作与提交形式审查 Checklist（10 项科学严谨性自检全部通过）

- [x] **1. 容量匹配真实口径**：文中已将 `Cap_VanillaGRU_200k` (`h=212`) 精确写为 **`172,398`** 参数（约 `M2-RR` `202,666` 的 `85.1%`），绝不宣称完全等参。
- [x] **2. `T0` 与 `T2` 预算拆分解释**：已清晰区隔 `T0_LossBudget_10ep`（`144,156` 缺失帧 ≈ `T2 Ep5` `143k`）与 `T0_Short_20ep`（`20 ep / 2,560 upd / 287,389` 缺失帧 ≠ `T2 573,787`）。
- [x] **3. TF / SS / Free Rollout 实证核实**：`C1_TeacherForcing (26.37 / 34.79 cm)`、`C2_SchedSampling (18.51 / 25.22 cm)`、`C0 Free Rollout (17.83 / 24.35 cm)` 全部核对无误。
- [x] **4. 如实报告 `A1_NoDeltaT`**：显式陈述 `17.7648 / 24.1529 cm` 略优于完整模型并给出循证机理解释。
- [x] **5. 如实报告自然空帧 `B0 > M2-RR`**：完整列出 `MM-Fi dev` (`14.30 vs 14.53`)、`MM-Fi TEST` (`15.55 vs 16.17`) 与 `mRI val` (`10.10 vs 10.31`) 实测及静止微多普勒物理解释。
- [x] **6. Query 对齐概念边界**：多次明确其仅作相邻步匿名槽位运动学对齐，不等价于持久身份 Re-ID 跟踪。
- [x] **7. `CausalRefresh` 全链披露**：说明开发集（`fit_holdout/dev`）发现过程、5 帧滑窗公式、`+0.255 ms/fr` (`1.69×`) 开销，并作为第三项贡献的连续流推理机制（非第四创新点）。
- [x] **8. `mmPred` 粒度拆解**：明确 Root-Relative vs Global Pelvis、H36M-16 vs HIBER-14、`K=1 (9.37/10.58)` vs `Mean-10 (8.14)` vs `Oracle Best-10 (7.84/7.63)` 及 `355.86 vs 3.08/11.19 ms` 延迟。
- [x] **9. 数据划分严格分权**：严格划分 `fit_train`、`fit_holdout`、`dev`、`val`、`WALK` 与 `TEST`/`mRI sealed test`。
- [x] **10. 单种子 Bootstrap 口径**：明确 10k 配对 Bootstrap（`seed=12345`）仅度量跨会话变异，非跨随机种子稳定性证明；所有公式已通过源码精确映射核查（含纠正旧草稿 `ROOT_JOINT_INDEX = 8`, `pose + delta`, raw `delta_t`, HIBER `20 Hz`）。
- [ ] **待完成形式工作**：英文学术翻译、LaTeX `.tex`/`.pdf` 排版与矢量图 `.svg -> .pdf` 嵌入、`author` 匿名化检查。
