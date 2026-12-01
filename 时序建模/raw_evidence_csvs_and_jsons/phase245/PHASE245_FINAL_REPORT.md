# RMSR Phase 2.45 最终执行报告 (`PHASE245_FINAL_REPORT.md`)

**任务周期**：Phase 2.45: Final Paper Evidence Completion  
**固定历史基线 Commit**：`680f59e657d2847c7ebf5d84c48d9e9deaf79586`（完全未改）  
**Phase 2.43 消融 Commit**：`727cd8ca634533289e4fe6d831a881d12d13af1d`（完全未改）  
**冻结主权重校验**：`T2_seed12345/best_seen.pt` SHA-256 = `d4d9ffc40667252dd7169c185c1b5b4d6ef3ca860ef50f831933b5738ef3e955`（全程前后校验 **100% 一致**）

---

## 一、预算与工程规范合规审计

1. **GPU 总工时统计（严格 $\le 2.0\text{ GPUh}$ 红线）**：
   - 四组可控训练 + `fit_holdout` 14 模型统一评测（`tools/phase245_train_4groups.py --run`）：**`1.234 GPU 小时`**（`4,442.4 s`；各组精确训练时长：`A0_NoSource 1107.06 s`, `A1_NoDeltaT 1099.24 s`, `Cap_VanillaGRU_200k 1068.54 s`, `T0_Short_20ep 1105.81 s`，VRAM 峰值 `99–147 MiB`）。
   - `RAPTR R1` 21 会话双通缓存构造（`402.9 s`, `diff=0.00e+00` bit-for-bit 一致性通过）+ 首轮冻结评测（`~520 s`）+ `viz-only` 复核（`~62 s`）+ `M2RR_CausalRefresh` 补充与 Per-Model 匹配可视化导出（`707.1 s`）：**`~0.470 GPU 小时`**。
   - **Phase 2.45 实耗 GPU 总时间**：约 **`1.70 GPU 小时`**，严格控制在 `2.0 GPU 小时` 授权预算上限之内。
2. **数据与测试集隔离合规**：
   - `HIBER val (10 MULTI)`、`HIBER WALK (11)`、`MM-Fi TEST_SUBJECTS`、`mRI TEST` 全程未触碰；所有新训练、消融与 `0%–80%` 曲线仅使用允许的 `HIBER fit_train/fit_holdout` 与 `MM-Fi fit_train/dev`。
   - 全仓库单元测试 `python -m unittest discover -s tests` 全部通过：**`Ran 105 tests in 3.522s | OK`**。

---

## 二、授权四组补充训练核心实证（`PHASE245_ABLATION_RESULTS.csv`）

在完全一致的 `fit_train (61 sess) -> fit_holdout (21 sess × 569 eps/k)`、`seed=12345`、Free Rollout 条件下：

1. **`Cap_VanillaGRU_200k` (`hidden_dim=212`, 精确代码参数 `172,398`)**：
   - 相比 `VanillaGRU_128` (`71,850` 参数，`All-Miss 20.5650 / k12 29.2264 cm`) 有显著改善（`19.7443 / 27.5928 cm`），但仍被 **`M2-RR` (`202,666` 参数，`17.8272 / 24.3504 cm`)** 显著拉开 **`+1.9171 cm` All-Miss / `+3.2424 cm` @ `k=12`**（`10k` 配对 Bootstrap $p < 10^{-4}$）。由此彻底排除了“主方法提升来自参数扩容”的质疑。
2. **`T0_Short_20ep` (`K_train={0,1,2,4}`, `20 ep / 2,560 upd`, 实际监督缺失帧 `287,389` vs `T2 573,787`)**：
   - 如实注明其并未与 `T2` 对齐监督缺失帧总数，仅检验等更新步下缺失长度覆盖域的影响。它在已见短窗 `k=1/4` 微优于 `T2`（`15.1185 / 16.2329 cm` vs `15.5867 / 16.4518 cm`），但因过拟合短步而在 **`k=12` 崩塌至 `48.2786 cm`（`+23.9282 cm` vs `T2`, 甚至比 10ep `T0-LB` 的 `44.2170 cm` 更差，Step 12 漂移高达 `126.94 cm`）**。
3. **`A0_NoSource` (`201,130` 参数)**：
   - 去除 `3` 维 `source_code` one-hot 后，整体平均仅微升 `+0.0241 cm`，但在长缺失极限 `k=12` 上显著退化 **`+0.2216 cm`**（95% CI `[+0.1289, +0.3183]`, $p < 10^{-4}$）。
4. **`A1_NoDeltaT` (`202,666` 参数，缺失步固定 `delta_t = 1.0`)**：
   - 如实报告其在单种子 `fit_holdout` 上取得 **`All-Miss = 17.7648 cm`、`k12 = 24.1529 cm`**（较 `T2` 微降 `-0.0624 / -0.1974 cm`）。这证明在 `GRUCell` 每帧因果推进且输入已带 `obs_mask` 与零速度哨兵条件下，隐状态本身已能隐式追踪连续缺失步数，显式递增长度计数器并非单头结构的主要增益项；论文正文已如实阐明，不予夸大。

---

## 三、连续流关键发现、机制诊断与 9 张真实可视化图表

1. **发现并定位 `Event-to-Stream` 编码器状态陈旧现象 (`M2RR_CausalRefresh` vs `M2RR_UnresetStream`)**：
   - 在初次审阅 `fig5` 时，发现直接调用 `M2RR.rollout()`（`590` 帧流仅第 0–4 帧调用前端编码器 `self.e`、后续全程由仅见过 `22` 帧的 `self.cell` 推进）会在 HIBER `10% Burst` 误漂移至 `46.05 cm`。
   - 零权重改动、严格因果地在每个观测步以近 5 帧因果滑窗刷新冻结 `self.e` 状态后（`M2RR_CausalRefresh`），HIBER `Burst 10%–80%` 立即由 `46.05 -> 43.30 cm` 大幅压低至 **`18.68 -> 34.41 cm`**（`Pose_Dropout`）与 **`18.70 -> 36.20 cm`**（`Raw_Radar_Dropout_R1`）；MM-Fi `dev` 亦从 `22.91 -> 22.51 cm` 改善至 **`15.89 -> 19.41 cm`**，在 `10%–80%` 全区间优于全部基线。`PHASE245_MISSING_RATE_RESULTS.csv` 已完整保留两条序列供透明对照。
2. **多目标置换、速度分层与真实传感器重现诊断**：
   - **Query Permutation (`0%–50%`)**：`C0_D2 (+Align)` 全程锁定 **`20.2898 cm`**（跳变 `11.71 cm`、翻转率 `0.443%`），完全不受随机槽位翻转冲击；`D3 (NoAlign)` 帧间跳变从 `33.72` 飙升至 **`85.34 cm`**。
   - **速度三分位分层**：高 GT Root Speed 组 `D2_M2RR` 较 `D0_M2` 将总误差压低 `-2.25 cm`（`k8-12` 降 **`-3.17 cm`**）；高 GT Local Speed 组将 `Rel MPJPE` 降至 **`11.19 cm`**。
3. **9 张矢量/高清可视化图表查验完成（`fig1..fig9`, SVG + 300 DPI PNG）**：
   - 已对全部 9 张本地渲染 PNG 完成逐张 `read_file` 人工视觉审查，排除了早期子图标题碰撞、`±` 缺字形、bar 标签与 CI 误差线重叠、图例遮挡以及 `fig7` 跨模型槽位不对齐导致的假性 `3.8 m` 误差等所有瑕疵。
   - 真实 PyTorch Van der Maaten `t-SNE`（`n=3,838` 条 `128-d` 隐状态，`PCA 50`, `perplexity=30`, `KL=1.16179`）与含失败极限样例（`02_70, 167.0 cm`）的 3D 骨架及 200 帧连续行走轨迹均已固化至 `viz_bundle.pt` 与 `PHASE245_VISUALIZATION_INDEX.json`。

---

## 四、Pre-Submission Freeze Readiness（投稿前冻结就绪度结论）

- **结论：已达到 `PRE-SUBMISSION READY (FROZEN MODEL & CHAPTER 4 EVIDENCE COMPLETE)` 状态。**
- 论文正文核心贡献、架构精确数学表述（单头残差输出+输入端解耦+缺失步零速度哨兵）、Tables 1–7 全部数值、10k 配对显著性检验以及 9 张全真图表已完全闭合且双向校验无误。
- 除论文英译与 LaTeX 排版润色外，无需任何进一步模型训练或补充试验；剩余可选项（如审稿人要求补 3 种子次要消融或开启 `mRI TEST` 盲测）均已清晰列入 [PAPER2_TBD_CHECKLIST.md](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase245/evidence/PAPER2_TBD_CHECKLIST.md)。
