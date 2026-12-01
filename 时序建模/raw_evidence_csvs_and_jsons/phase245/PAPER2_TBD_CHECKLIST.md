# Paper 2 投稿前待核查与可选完善清单 (`PAPER2_TBD_CHECKLIST.md`)

**状态综述（Phase 2.45 完成后）**：Paper 2 核心方法（Model 章节）、三大核心贡献、Tables 1–7 全部核心数据以及 Figures 1–9（SVG + 300 DPI PNG）已实现全量真实支撑与自洽闭环，无任何“缺失训练/占位符/合成点云”。以下列明投稿前供研究者最终拍板的 **可选项与形式审查项**（当前冻结基线不需任何额外重训即可直接进入排版投稿）：

1. **单种子消融扩展多种子（可选，`NO_NEW_TRAIN` 默认不启动）**
   - 现状：`C0/D2 (T2)` 在 HIBER & MM-Fi 主表已具备严格 **3 种子 (`12345, 2026, 3407`)** 验证；`A0_NoSource`、`A1_NoDeltaT`、`Cap_VanillaGRU_200k`、`T0_Short_20ep` 与 `C1/C2/D0/D1/D3` 为严格同源配对的 **`seed=12345` 单种子可控对照**（带 10k 会话级配对 Bootstrap CI）。
   - 建议：已在正文与表注中显式区分 `3-seed` 与 `1-seed`；除非审稿阶段明确要求对某组次要消融补齐 3 种子均值方差，当前单种子控制组已具备完整统计说服力。

2. **mRI `test` 密封集启用与否（待研究决策）**
   - 现状：mRI 仅使用了 `val (2 subj: 18, 20)`，严格遵守 `mRI TEST (4 subj)` 密封禁用约束；自然空帧以 `MM-Fi dev/test` + `mRI val` 完整呈现，并诚实说明静态场景下接近 `B0_Hold` 边界。
   - 建议：在正式投稿前由作者决定是否保持现状或启动一次只读 `mRI TEST` 一次性封存盲测（若保持现状即可零风险直接投稿）。

3. **`mmPred` 全局适配完整重训决策（待定，默认保持对比引用而不启动）**
   - 现状：已完成 `MM-Fi dev` 同窗公平对比（`mmPred 80ep: 9.37/10.58 cm` Rel `ADE10/FDE10`, `33.78M` 参数, `355.86 ms` 耗时, 无 Pelvis 预测 vs `M2-RR 3.08 ms`, 含 Global Root `10.92 cm`）。
   - 建议：若后续投稿 Target 期刊/会议审稿人强烈要求在 HIBER 或带全球根节点场景运行端到端改造版 `mmPred`，预算约 `~2.5–3.5 GPU 小时`（参见正文 4.2.2 节说明）；当前稿件无需重训即可公平论证互补边界。

4. **多图/正文排版与匿名化检查（投稿前常规工序）**
   - 将 [PAPER2_FULL_CN_DRAFT.md](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase245/evidence/PAPER2_FULL_CN_DRAFT.md) 翻译/润色为目标会议（如 CVPR/ICCV/ECCV/IEEE TMM/TMC）LaTeX 英文成稿。
   - 嵌入矢量 `.svg`/`.pdf` 图表（所有 `fig1..fig9` `.svg` 已就绪，可直转矢量 `.pdf`），逐一复核正文符号（$\mathbf{u}_t, \mathbf{h}_t, \boldsymbol{\delta}_t$）与代码 `m2_rr.py` 一致性。
   - 保持摘要/方法/结论对单头输出结构（`Linear(128,42) + 0.5*tanh`）、缺失步零速度哨兵、`M2RR_CausalRefresh` 连续流刷新以及 `A1_NoDeltaT` 中性消融的准确如实表述，杜绝“双分支独立头”误写。
