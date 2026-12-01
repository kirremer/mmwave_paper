# Stage 5：投稿前终审修改日志、前后版本对比与残留风险清单

**目标期刊**：*IEEE Internet of Things Journal (IEEE IoT-J)*  
**原始基线稿件**（完整保留未改动）：[RMSR_Paper2_CN_Complete_Draft.md](file:///c:/Users/14032/Desktop/mmwave/时序建模/RMSR_Paper2_CN_Complete_Draft.md)  
**优化后独立交付目录**：`c:\Users\14032\Desktop\mmwave\时序建模\iotj_submission_review\`  
**阶段执行方法论**：Stage 1 (`nature-reviewer` 三盲独立审稿 + 证据链矩阵) → Stage 2 (`nature-writing` 论证结构重构) → Stage 3 (`nature-statistics` + `nature-figure` 全量数值与矢量图审计) → Stage 4 (`nature-polishing` IEEE IoT-J LaTeX + BibTeX + 修订中文稿) → Stage 5 (终审核验与残留清单)

---

## 1. 全套交付物索引

| 交付文件 | 用途与内容 |
| :--- | :--- |
| [RMSR_IoTJ_Manuscript.tex](file:///c:/Users/14032/Desktop/mmwave/时序建模/iotj_submission_review/RMSR_IoTJ_Manuscript.tex) | 面向 IEEE IoT-J 的 `IEEEtran` 期刊双栏英文 LaTeX 主稿（含 7 张完整数据表、10 张矢量图引用、算法伪代码及 IEEE 风格数学推演） |
| [references.bib](file:///c:/Users/14032/Desktop/mmwave/时序建模/iotj_submission_review/references.bib) | 44 篇核验无误的 IEEE 格式 BibTeX 文献库（100% 对应正文 `\cite{}`，含 NeurIPS 2025 `RAPTR` 核验元数据） |
| [RMSR_IoTJ_Revised_CN.md](file:///c:/Users/14032/Desktop/mmwave/时序建模/iotj_submission_review/RMSR_IoTJ_Revised_CN.md) | 同步重构后的中文完整修订稿（对齐所有表格、统计显著性、物理边界与顺序图号 `图 1`–`图 10`） |
| [STAGE1_PEER_REVIEW_AND_AUDIT_REPORT.md](file:///c:/Users/14032/Desktop/mmwave/时序建模/iotj_submission_review/STAGE1_PEER_REVIEW_AND_AUDIT_REPORT.md) | Stage 1 三位互盲审稿人（算法数学 / 毫米波物理与 IoT / 统计与公平性）原件、证据映射表 `C-01`–`C-10` 与 `P0`–`P3` 分级台账 |
| [FIGURE_AUDIT_AND_REMEDIATION.md](file:///c:/Users/14032/Desktop/mmwave/时序建模/iotj_submission_review/figures/FIGURE_AUDIT_AND_REMEDIATION.md) | `figures/` 目录下 10 张修复后 `.svg` 矢量图及 `fig5`/`fig9` `.png` 审计与 `Fig. 1`–`Fig. 10` 顺序映射记录 |
| [STAGE5_MODIFICATION_LOG_AND_RISK_CHECKLIST.md](file:///c:/Users/14032/Desktop/mmwave/时序建模/iotj_submission_review/STAGE5_MODIFICATION_LOG_AND_RISK_CHECKLIST.md) | 本报告：修订前后对比、`P0`–`P3` 19 项问题闭环记录、静态编译检查结果与待补 GPU 实验/本地编译清单 |

---

## 2. 修订前后稿件核心对比

| 审查维度 | 原稿（`RMSR_Paper2_CN_Complete_Draft.md`） | 修订稿（`RMSR_IoTJ_Revised_CN.md` & `RMSR_IoTJ_Manuscript.tex`） |
| :--- | :--- | :--- |
| **定位与贡献叙事** | 声称输出级运动解耦、边缘端实时部署已验证、`CausalRefresh` 作为完整结论，且混有“非训练即插即用”模糊表述。 | 精准重构为 **202,666 参数因果后处理模块**三大可验证贡献：（1）基于无梯度步级匈牙利匹配的槽位对齐输入编码；（2）输入层根相对运动学解耦 + 零速度Sentinel + 共享 `GRUCell` 单残差头；（3）长时程自由推演（$K_{\text{train}} \in \{0,1,2,4,6,8\}$）抑制长盲区漂移。 |
| **公式与图 1(b) 一致性** | `fig1_overview` 编造不存在的 `d_root_anchor` 与 `p_t` 符号；Eq. (29) 索引越界使 Init 末尾帧权重归零；Eq. (15) 缺 `Dropout`；线边界伪用 GT 锚点；多处广播缺槽位维度或 $\mathbf{1}_J$。 | 全部修复为代码一致公式：$\hat{\mathbf{Y}}_t = \mathbf{u}_t + \boldsymbol{\delta}_t$，$\mathbf{C}_t = \tilde{\mathbf{P}}_t\ (\text{if } a_t=1)\ \text{else}\ \hat{\mathbf{Y}}_t$；Eq. (29) 修正为 $T_{\text{init}}+1 \le t \le T_{\text{init}}+k$；严格区分预测锚点偏差 $\|\hat{\mathbf{p}}_{t+k,j}-\mathbf{C}_{t,j}\|_2$ 与累积绝对误差。 |
| **基线完整性与诚实披露** | 表 3/4/6/7 含 6 处未测 `-` 行与全 `-` FLOPs；声称未训练的 `VanillaGRU-203k` 劣于 RMSR；隐瞒 40-epoch 收敛 `SiMLPe (21.06 cm)`、HIBER WALK `SiMLPe`、MM-Fi TEST 自然空帧 `Kalman (15.86)` / `SiMLPe (15.89)`。 | 删除虚假 `VanillaGRU-203k` 正文结论（改以实测 `Enlarged GRU h=212, 172,398 params` `19.74 cm` 对比）；补全全部已测基线（含 `40-ep SiMLPe 21.06 cm`、`WALK SiMLPe 24.65/24.06`、`MM-Fi TEST` 自然空帧 5 个基线、`M2_Align 22.43 cm` 独立解耦基线）；计算精确解析 MACs；将 8 组 Phase 2.47 GPU 在跑模型显式隔离标注为 `[Pending P2.47]`。 |
| **统计学严谨性** | 全文剥离 `± SD`、`n_seeds`、`95% CI` 与 `p` 值，掩盖 3-seed vs 1-seed 不对称性及 20-ep `SiMLPe (p=0.1794)` 非显著性。 | 新增独立统计与复现规程小节；逐表标明独立统计单元 $n$ 与种子数；恢复配对自助法 `95% CI` 与双侧 $p$ 值（如实报告 `20-ep SiMLPe p=0.1794`、192 序列敏感性测试 `15.04 cm`、`mRI` 验证集 2 受试者限制）。 |
| **消融正交性与反例分析** | `M1->M2 (-1.67 cm)` 混淆 `query_align` 与 `root_rel`；声称原始 `d_t` 有效；`Short Horizon` 未披露缺失帧监督数减半（`287,389 vs 573,787`）。 | 联合 `HIBER val` 无混淆基线 `M2_Align (22.43 -> 21.49 cm)` 与 Table IV 单步剥离；如实将反效果的 `w/o Δt (17.76 vs 17.83 cm)` 加粗并剖析“无界整数步数越界外推（$d_t>9$）”成因；补齐 `Short Horizon` 监督帧数与 `T0-LB` 定义。 |
| **自然缺失流与物理边界** | 表 8 混用分段 `RMSR (14.53)` 与连续流 `Hold (14.30)`；误称 MM-Fi 连续流动态段/Root 优于 Hold；`fig9_raw_sensor_diagnosis` 未引用且缺席分析；`CausalRefresh` 未标明 `fit_holdout/dev` 验证边界。 | 严格拆分分段/连续流统计表；纠正并解释 MM-Fi 连续流 `Hold (14.41)` 优于 `RMSR (14.78)` 的**盲区前低信噪比污染机理**（500 ms Oracle 误差下降 `71.1%` / `41.0%`，`r=0.914–0.992`）；明确 `CausalRefresh` 为仅在 dev 验证的零参数刷新策略及 OOD 混合缓冲局限；正面讨论 `Reapp_1` 污染与标量掩码 $a_t$ 单人遮挡边界。 |
| **图表物理尺度与排布** | 正文出现空缺占位“图 2–4”；`fig1/fig2/fig4` 将 20 Hz HIBER 错标为 `10 Hz / 1.2 s`；`fig6` 错标 `No Rel Delta` 与 `mmPred` 参数；`fig7/7b` 含内部样本号与未标注绿人；`fig8` 纵轴与正文指标错位。 | 全套 10 张核心矢量 `.svg` 图均已修正文本/公式/物理频率（HIBER 严格标 `20 Hz / 0.6 s`），顺序重新编号为 `Fig. 1`–`Fig. 10` / `图 1`–`图 10`，并与正文所有数值逐一咬合。 |

---

## 3. `P0`–`P3` 全部 19 项问题闭环台账

### 3.1 `P0` 级阻断项（6/6 已在文稿与图表中闭环解决或严格边界隔离）

| 编号 | 原始严重问题 | 修订后闭环措施及落位 |
| :--- | :--- | :--- |
| **`P0-01`** | 未测 `-` 占位行、虚假 `VanillaGRU-203k` 结论、遗漏不利已测基线 | 已移除 Sec. IV-C 无证据 `VanillaGRU-203k` 描述；Table II/III/VI 补齐已测 `40-ep SiMLPe (21.06 cm)`、`WALK SiMLPe (24.65/24.06)`、`MM-Fi TEST` 自然空帧 `Kalman/SiMLPe/TCN/GRU`；Table V 补全解析 MACs；未完成之 Phase 2.47 模型严格标为 `[Pending P2.47]` 并归入第 5 节待补清单。 |
| **`P0-02`** | Table 8 跨协议混合与 MM-Fi 连续流动态/Root 虚假结论 | `.tex` Table VII 与 `_CN.md` 表 8 明确分离 Episodic Window (`14.53`) 与 Continuous Stream (`15.37 ± 0.08`)；撤回 MM-Fi 连续流优越性宣称，如实报告 `mRI` 动态与双盲区 `Two-Gap Miss2` 表现，并给出 Pre-Gap 低信噪比 CFAR 污染归因（Sec. V-D）。 |
| **`P0-03`** | 输出解耦过度宣称、`fig1_overview` 公式伪造与 `M1->M2` 混淆 | `fig1_overview.svg` 已修复为 $\hat{\mathbf{Y}}_t = \mathbf{u}_t + \boldsymbol{\delta}_t$；Title/Abstract/Sec. I/Sec. III-C 精准重命名为输入层根相对运动学解耦；联合 Table II `M2_Align (22.43 cm)` 独立分离 `query_align` 与 `root_rel` 净增益。 |
| **`P0-04`** | 缺失统计量、`3-seed` vs `1-seed` 不对称及 `SiMLPe` 取舍不公 | Sec. IV-A3 新增独立样本单元 $n$ 与统计规程说明；Tables II–VII 全面恢复 `n_seeds`、`± SD`、`95% CI` 与 `p` 值；诚实讨论 20-ep `SiMLPe (p=0.1794)` 与 40-ep `SiMLPe (21.06 cm, Rel 14.11, Bone 3.83, 33.12 ms)` 及 40%–80% Burst 优势区间。 |
| **`P0-05`** | 长流状态失稳、`CausalRefresh` 仅在 dev 验证及 OOD 缓冲调用 | Sec. III-E、Sec. V-B 与 Conclusion 严格将 `CausalRefresh` 限定为 `HIBER fit_holdout / MM-Fi dev` 验证的零参数刷新机制；统一 Fig. 1(b)、Eq. (34) 与 Alg. 1 触发规则（每个 $a_t=1$ 刷新），并指出混合预测缓冲的 OOD 风险与 sealed split 待补跑预算（`~0.15 GPUh`）。 |
| **`P0-06`** | 二值感知门控 $a_t$ 物理来源缺失与 `Reapp_1` 重现期尖峰未滤除 | Sec. III-A 与 IV-A2 明确给出点云空集与热力图置信度门控实现方式，严格区分 `Pose_Dropout` 与 `Raw_Dropout`；纳入 Fig. 7 (`fig9_raw_sensor_diagnosis`) 揭示前端重现滑窗污染与硬直通 ($\mathbf{C}_t=\tilde{\mathbf{P}}_t$) 边界，撤销 Step 13 “快速收敛”误导表述。 |

### 3.2 `P1`–`P3` 级重要及排版问题（13/13 已全部闭环）

- **`P1-01`（数学规范）**：Eq. (29) 索引已修正为 $T_{\text{init}}+1 \le t \le T_{\text{init}}+k$；预测偏差界已改锚定 $\mathbf{C}_{t,j}$；补全槽位索引 $i$、$\mathbf{1}_J$ 广播、`Dropout`、Eq. (32) 损失各分量及 `HIBER WALK` $N=2$ vs $G=1$ 匹配逻辑；定义纯净盲区参考状态 $\mathbf{s}_t^*$。
- **`P1-02`（边缘开销定位）**：明确算力实测基于 **桌面端 RTX 5090**（`0.41 ms` 无刷新 / `0.62 ms` 带刷新 / `11.19 ms` E2E），给出 `Encoder ~0.167 MMAC/step` 与 `GRUCell+Head ~0.086 MMAC/person/step` 解析估算，并精准区分 `mmPred` Stage-2 (`25.77M, 345.03 ms`) 与全链路 (`41.78M, 355.86 ms`)。
- **`P1-03`（`w/o Δt` 与 $s_t$ 共线性）**：诚实加粗 `w/o Δt (17.76 cm)` 并阐明无界步数计数 $d_t \in [10,13]$ 越界外推成因；说明 $s_t=0$ 仅用于槽位填充占位。
- **`P1-04`（物理采样率）**：`fig1`、`fig2`、`fig4` 中 HIBER 均统一修正为 `20 Hz` 与 `0.6 s (600 ms)`。
- **`P1-05`（Fig. 8 / `fig3` 口径对齐）**：正文指标直接对齐图示 `Missing-Window Root MPJPE (17.55 -> 15.26 -> 15.12 cm)`，区分单样本跳跃 (`123.2 vs 10.8 cm`) 与全集均值 (`85.34 vs 11.71 cm`)，解释 `20.29 vs 17.83 cm` 测试集合权重差异。
- **`P1-06`（标量掩码与跨盲区 ID）**：在边界讨论中明确标量 $a_t$ 无法隔离双人非对称遮挡（$a_t^{(1)}=1, a_t^{(2)}=0$）及逐帧匹配在交错后重现区的身份互换风险。
- **`P1-07`（聚合准则与数据集细节）**：补全 $\mathcal{K}_{\text{test}}$ 聚合表达式、`MM-Fi` 192 序列剔除 Pilot 敏感性分析 (`15.04 cm`)、`dev` 早停准则，以及 `mRI` 12 有效关节与 `~8.4–9.1 Hz` 对齐帧率。
- **`P2-01`–`P2-04`（排版与图表视觉）**：删除失效占位图 2–4 并将 10 张实存矢量图严格按出现顺序编号；修正表格真最优加粗与 `Vanilla GRU (72k)` vs `Enlarged GRU (172k)` 描述归属；补充 `right_hip (j_r=8)` 侧向自遮挡与 `06_19/02_70` 前端先验误差背景；清洗 `fig6/fig7/fig7b/fig8` SVG 标签并记录两项缺少 bootstrap 样本的误差棒注记。
- **`P3-01`–`P3-02`（冗余特征与参考文献）**：说明 $w_t, b_t$ 兼容通道契约及步长速度归一化；44 篇 `.bib` 逐一核对，`RAPTR`（NeurIPS 2025 Vol. 38, `pp. 190749--190768`）已验证保留。

---

## 4. Stage 5 终审静态验证与环境说明

对最终修订并二次修补后的 [RMSR_IoTJ_Manuscript.tex](file:///c:/Users/14032/Desktop/mmwave/时序建模/iotj_submission_review/RMSR_IoTJ_Manuscript.tex)、[references.bib](file:///c:/Users/14032/Desktop/mmwave/时序建模/iotj_submission_review/references.bib)、[RMSR_IoTJ_Revised_CN.md](file:///c:/Users/14032/Desktop/mmwave/时序建模/iotj_submission_review/RMSR_IoTJ_Revised_CN.md) 与 `figures/*.svg` 执行自动化静态检查，**实测全部通过**：
- **花括号与环境匹配**：`{}` 开闭均为 `1327/1327`（差值 `0`）；`\begin`/`\end` 共 `55/55`，未闭合 `0`，错配 `0`。
- **文献与交叉引用闭环**：44 个 `\cite` 与 44 个 `references.bib` 条目精确一一对应（`missing=0, unused=0`）；41 个 `\label` 与 30 个 `\ref`/`\eqref` 零悬空（`missing=0`）。
- **表格与排版清洁度**：全部 7 个 `tabular` 环境的列声明与 `&` 列数完全一致（`tabular_bad_rows=0`，其中已修复 Table IV 原多出 1 列的 `llccclcccccc`）；全篇 `em_dashes=0`、`stray_bold=0`。
- **矢量图 XML 与顺序**：10 张 `.svg` 文件均存在且 XML 解析通过（`failed=0`）；中文修订稿配图严格按 `1,2,3,4,5,6,7,8,9,10` 顺序排列，`CN backtick_ge=0`。

> **重要编译边界声明**：当前本地 Windows 终端环境未安装 `pdflatex`、`xelatex`、`tectonic`、`latexmk` 与 Python 运行时，且受限于无头浏览器沙箱写盘权限限制，**本次仅完成上述静态结构与 SVG XML 校验，尚未产出本地 PDF 成稿**，需在 Overleaf 或装有 TeX Live / Inkscape 的工作站完成最终排版编译与人工目视审校。

---

## 5. 投稿前待补实验与最终编译清单（Action Checklist）

在正式向 **IEEE IoT-J** 投递前，建议按优先级完成以下 5 项动作：

1. **【P0 / 高优】回填 RTX 5090 Phase 2.47 已排队的 8 组对比实验**
   - 将在跑的 `GRU-D`、`Causal Mamba`、`GCNext-Adapted`、`EqMotion-Adapted`、`Zero-PC Input`、`VanillaGRU-203k`、`SiMLPe (40ep Align on WALK)` 与 `MM-Fi CausalTCN/VanillaGRU` 等结果填入 `.tex`（Tables II, III, V, VI）及 `_CN.md` 对应 `[Pending P2.47]` 单元格。
2. **【P0 / 高优】补跑 `CausalRefresh` 在冻结测试集上的消融对比（预计仅 ~0.15 GPUh）**
   - 在 `HIBER MULTI val`、`HIBER WALK val` 与 `MM-Fi Official TEST` 上运行 5 帧 `CausalRefresh`（同步在持续流与常规盲区测试下核验精度与滞后），彻底解除“仅在 dev 验证”的审稿风险。
3. **【P1 / 中优】补测外部重型基线实测 MACs 与嵌入式端推理延迟**
   - 使用 `thop` / `ptflops` 测算 `CausalTCN`、`SiMLPe`、`PointTransformer` 与 `mmPred` 的精确 MACs 替换 Table V 估算/待定项；并在实际 IoT 边缘节点（如 Jetson Orin Nano / Raspberry Pi 5 或 CPU 单线程）补一组实测帧延迟。
4. **【P1 / 中优】可选：验证 `w/o Δt` 对数或归一化时间编码**
   - 正文已坦诚披露原始无界 $d_t$ 在 $k>8$ 外推时的退化（$17.83$ vs $17.76\text{ cm}$）。若时间允许，可补充一组 $\min(d_t, K_{\text{train}})/K_{\text{train}}$ 或 $\log(1+d_t)$ 消融作为 Response / 终稿增益，否则保持现有诚实边界分析即可。
5. **【必须】SVG 转 PDF 并运行完整 IEEEtran LaTeX 编译**
   - 在 Linux / macOS TeX 环境或上传 Overleaf 前，将 `figures/*.svg` 批量转为矢量 `.pdf`（确保 `pdflatex` 直接嵌入高清矢量字体）：
   ```bash
   cd iotj_submission_review/figures
   for f in *.svg; do inkscape "$f" --export-type=pdf --export-filename="${f%.svg}.pdf"; done
   cd ..
   pdflatex RMSR_IoTJ_Manuscript.tex
   bibtex RMSR_IoTJ_Manuscript
   pdflatex RMSR_IoTJ_Manuscript.tex
   pdflatex RMSR_IoTJ_Manuscript.tex
   ```
   - 编译完成后通读 PDF 检查双栏跨页图（`figure*`）与宽表（`table*`）的浮置位置、`resizebox` 字体最小字号可读性以及所有图形子标题无裁切。
