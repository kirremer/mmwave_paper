# RMSR Paper 2 跨会话交接与压缩包说明 (`README_FOR_NEW_SESSION.md`)

本压缩包汇集了 **Paper 2（RMSR）** 截至 Phase 2.45 的全部可用写作底稿、精确冻结实验数据、9 组真实成图（`.png` + `.svg`）、源码契约映射以及前作风格参考文档，便于直接在新会话中无缝继续定稿与英文/LaTeX 撰写。

## 压缩包目录结构
1. `paper_draft_paper1_style/`: 按前作论文结构与朴实学术风格撰写的中文分章稿、汇总稿、表格与映射（已严格避开“口径 / 证据 / 物理”及 AI 腔高频词；注：其中部分早期待补占位可在下述 Phase 2.45 数据中直接替换落地）。
2. `phase245_frozen_data_and_writing/`: Phase 2.45 最新汇整的写论文数据包（重点看 `PAPER2_EXPERIMENTAL_DATA_FOR_WRITING.md`、`PAPER2_FORMULA_CODE_MAPPING.md`、`PAPER2_FINAL_SUBMISSION_CHECKLIST.md`、`PAPER2_CLAIM_EVIDENCE_MAPPING.csv`、`PAPER2_FULL_CN_V2.md`）。
3. `phase245_figures/`: 全部 9 组论文配图（`fig1_overview` 至 `fig9_raw_sensor_diagnosis`，均含 `.png` 与 `.svg`，共 18 个文件）。
4. `raw_evidence_csvs_and_jsons/`: 来自 Phase 2.33 / 2.34 / 2.40 / 2.43 / 2.45 的原始 CSV/JSON 实测数据与 Bootstrap 结果，供核验或重绘图。
5. `paper1_reference_style/`: 上一篇论文终稿（`毫米波雷达三维姿态估计_正文修订版.docx`），供新会话继续对齐结构、语态与去 AI 化表达。

## 新会话接手必须遵守的硬性事实与写稿规范
1. **三项固定核心创新点**（严禁扩写成第四个，严禁加入 U3/R5/EMA/GhostMix）：
   - 创新点一：Observation-Aware Causal Motion State Encoding（`ObservationAwareMotionEncoder` 91->128 + 匿名 Query 因果最小代价槽位一致化 + `obs_mask`, raw `delta_t = gap + 1.0`, `source_onehot`；含长流推理 5 帧滑窗 `CausalRefresh`，归属创新点三连续流机制）。
   - 创新点二：Root-Relative Motion-Decoupled Causal Recovery（`M2-RR`：`95` 维输入解耦，`ROOT_JOINT_INDEX = 8 (right_hip)`，缺失步显式速度置零；**唯一共享 `GRUCell(95, 128)`** + **唯一单头线性有界残差 `Linear(128, 42) + 0.5*tanh`**，`pred = u + delta`，总计 `202,666` 参数，严禁画/写成双分支解码头）。
   - 创新点三：Long-Horizon Free-Rollout Motion Learning（`K_train={0,1,2,4,6,8}` + 全闭环 `Free Rollout` + 逐帧匈牙利集合损失 + 连续流 `CausalRefresh`）。
2. **写作风格约束**：延续前作正文修订版结构与平实中文表达，避免 AI 味重词及“口径”“证据”“物理”等字眼；将 `phase245_frozen_data_and_writing/` 中的新实测数值（`Cap_VanillaGRU_200k` 172,398 params、`T0_Short_20ep`、`A0_NoSource`、`A1_NoDeltaT`、`0%–80% Burst + CausalRefresh`、`p_swap`、速度三分位、`t-SNE` 等）与 `fig1–fig9` 合入 `paper_draft_paper1_style/` 即可完成终稿合稿。
3. **10 项严谨性边界**：如实报告 `Cap_VanillaGRU_200k`（172,398 = 85.1%，非严格等参）、区分 `T0_LossBudget_10ep` vs `T0_Short_20ep`、如实报告 `A1_NoDeltaT` 微优、如实报告自然空帧下静态主导 `B0_Hold > M2-RR`、`CausalRefresh` 仅在 `fit_holdout/dev` 验证尚未重跑密封 `val/TEST`、`mmPred` 拆解 `K=1 / Mean-10 / Oracle Best-10` 与无 Root、`mRI TEST` 保持封存未读。
