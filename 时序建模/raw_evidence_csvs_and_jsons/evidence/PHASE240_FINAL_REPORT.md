# RMSR Phase 2.40 最终研究与审计报告

**核心结论（严格遵守 Stage F 预冻结验收标准）**：  
1. **核心科学假设获得因果实证支持**：真实雷达观测缺失前的非空错误观测确实严重污染因果运动状态。受控离线 Oracle 仅将缺失前 `500 ms` 雷达输入替换为真实 GT（`D1`），即可使 MM-Fi 连续流缺失误差由 `15.3382` 骤降至 **`4.4317 cm`（`-71.1%`）**、mRI 由 `9.9545` 降至 **`5.8779 cm`（`-41.0%`）**（`D2` 历史状态替换分别达 `4.7443` / `5.7319 cm`），证明冻结 `M2-RR` 自身具备强动态/静态保持能力，真实流瓶颈主导项来自**缺口前前端观测误差污染**。  
2. **冻结状态维护均未通过全部 Stage F 门槛（`PASS_ALL = false`）**：在严格冻结 `M2-RR` 与无 GT 规则约束下，`Q1_CausalEMA` 虽在双数据集同时改善连续流（MM-Fi `NatMiss: 15.3382 -> 14.7975 cm`, `P99: 46.03 -> 41.36 cm`; mRI `9.9545 -> 9.8032 cm`, `DynLong` 无伤且零拒绝死锁），但 MM-Fi 帧级缺失仍落后 `B0 Hold (14.2992 cm)` `+0.50 cm`（序列级 `n=51: 14.7260 vs 14.7270 cm, p_mc=0.9345`）；`Q2` 损伤 mRI；`Q3`（`U3` 分布外全帧推广）因特征偏移明显恶化 mRI（`11.2225 cm`）；`Q4/Q5` 因输入/输出解耦不匹配引起双倍步间跳变且略逊于 `Q0_V2A`；三类因果 Kalman 基线在动态长缺失上大幅劣于 `M2-RR`。  
3. **最终建议**：停止对冻结规则的无止境启发式调参，**正式以 `V2-A (M2-RR + U3 + R5)` 作为当前稳健性与可恢复更新的定型基线**；若继续追求 MM-Fi 低质量连续流实质超越 `B0 Hold`，问题重心应转向**轻量前端观测置信度/质量估计或真实多场景高质量前端数据采集**，而非在污染后的 `M2-RR` 隐空间上叠加规则补丁。

---

## 一、Stage A：历史结果与统计口径核查

详见 [PHASE240_PROTOCOL_AUDIT.md](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/evidence/PHASE240_PROTOCOL_AUDIT.md) 与 [PHASE240_METRIC_PARITY.csv](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/evidence/PHASE240_METRIC_PARITY.csv)：
- **Micro vs Macro 口径差异证实**：MM-Fi `V2-A - V1` 帧级差为 `-0.0319 cm`（对 Stage C `15.3697` 为 `-0.0315 cm`），`V2-A - B0` 帧级差为 `+1.0390 cm`（`15.3382` vs `14.2992`）；而按 `n=51` 含缺口序列等权宏平均分别为 `-0.0090 cm`（`15.0007` vs `15.0097`）与 `+0.2737 cm`（`15.0007` vs `14.7270`），差异完全源于少数长缺口序列中 `M2-RR` 漂移更大、micro-average 按缺口长度倍增其权重所致。
- **全口径同步表（MM-Fi dev）**：
  - `Frame-weighted (n=750)`：`B0=14.2992`, `V1=15.3701`, `V2-A=15.3382`
  - `Event-weighted (n=260)`：`B0=14.1710`, `V1=14.5376`, `V2-A=14.5147`
  - `Sequence-weighted (n=51 empty)`：`B0=14.7270`, `V1=15.0097`, `V2-A=15.0007`
  - `Sequence-weighted (n=216 mixed)`：`B0=12.3005`, `V1=12.3672`, `V2-A=12.3651`
  - `Subject-weighted (n=8 miss-only)`：`B0=16.4446`, `V1=16.9373`, `V2-A=16.9053`
- **Bootstrap 口径与分辨率**：统一采用双侧检验，零反向样本（`k_min=0` at `B=2000`）按 Monte Carlo 分辨率报告为 `<0.0005 (MC 2*(0+1)/(B+1)=0.0010)`，杜绝精确 `p=0`。
- **mRI `9.075 s` vs `9.199 s` 差异**：Stage B 仅在被拒绝帧内更新 `t_cur - rej_start_t` 止于末尾拒绝帧（`9.075 s`），Stage C 在首个恢复接受帧追加末间隔 `0.124 s` 得到 `9.199 s`；Stage E `3.2207 s` 为 `subject20` 三种子最大值均值。
- **参数量与 `R5 0.35 s` 触发条件**：`V1` 与 `V2-A` 均为 **`203,889`** 参数（相对增量 **`0 / +0.00%`**）；`R5` 并非无条件强制接受上限，而是**非空且满足 `n_pts >= 15` 质量门控或速度/骨长因果一致时**的 `0.35 s` 重锚触发门限（因此 `subject18` 低点数连续 4 帧 `0.781 s` 仍被合法拦截）。

---

## 二、Stage B & C：真实低质量观测、因果污染诊断与连续退化事件

完整数值见 [PHASE240_PRE_GAP_QUALITY.csv](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/evidence/PHASE240_PRE_GAP_QUALITY.csv)、[PHASE240_STATE_CONTAMINATION_DIAGNOSTICS.csv](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/evidence/PHASE240_STATE_CONTAMINATION_DIAGNOSTICS.csv)、[PHASE240_CONTAMINATION_REPORT.md](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/evidence/PHASE240_CONTAMINATION_REPORT.md)、[PHASE240_REAL_DEGRADATION_EVENTS.csv](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/evidence/PHASE240_REAL_DEGRADATION_EVENTS.csv)、[fig1_contamination_attribution.png](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/figures/fig1_contamination_attribution.png) 与 [fig2_real_degradation_events.png](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/figures/fig2_real_degradation_events.png)：

1. **B1 点数分层（dev/val）**：
   - MM-Fi dev 中 `1..5 pts` 前端误差确明显升高（`15.10 cm`, `disagr=5.01 cm`）对比 `6..15`（`12.64 cm`）、`16..30`（`11.75 cm`）、`>30`（`11.64 cm`）；`257 / 258` 个 MM-Fi 自然缺失前最后一帧点数 `<= 15`。
   - mRI val2 中 `1..5 pts`（`9.97 cm`）、`6..15 pts`（`10.43 cm`）、`>15 pts`（`10.04 cm`）差异极小，证明点数本身在 mRI 上并非姿态精度可靠标签。
2. **B2 缺失前 100–1000 ms 受控偏相关**（控制缺失长度、GT 真实速度、动静标签、初始误差、受试者及序列内去均值）：
   - **MM-Fi (`n=258`)**：`last_obs_err_cm -> post_v2a_miss_cm` 达 `Pearson=0.9927`, `partial_r_controlled=0.9917`, `partial_r_within_seq=0.9918`；`pre_500ms_err` 达 `partial_r=0.8406`；无 GT 线索 `pre_500ms_disagr` 达 `0.4260`，`GRU Δh` 达 `0.4684`，而 `pre_500ms_npts` 仅 `-0.2578`。
   - **mRI (`n=1051`)**：`last_obs_err_cm` 达 `Pearson=0.9284`, `partial_r_controlled=0.9141`；`pre_500ms_err` 达 `0.8635`；无 GT 线索 `pre_500ms_disagr=0.3911`、`pre_500ms_bone_cm=0.4058`，而 `n_pts` 为 `-0.0129`。
3. **B3 受控因果替换（D0–D4）**：
   - `MM-Fi`: `D0=15.3382` -> `D1 (Oracle PreGap 500ms GT)=4.4317±0.2580` (`AfterHighErr: 19.2049 -> 2.8706`) -> `D2 (Oracle History State GT)=4.7443±0.2612`；`D3=15.3399`；`D4 (盲目屏蔽非空低质量)=65.7761`（灾难性开环发散）。
   - `mRI`: `D0=9.9545` -> `D1=5.8779±0.0317` (`AfterHighErr: 13.4587 -> 3.6562`) -> `D2=5.7319±0.0143`；`D3=10.1878`；`D4=51.1541`。
4. **Stage C 真实退化事件**：无 GT 训练集阈值下（MM-Fi `snr<=15.00, jump>=79.33 cm/s, disagr>=6.31 cm`；mRI `snr<=11.79, jump>=95.27 cm/s, disagr>=8.17 cm`），`Frontend_Jump_p95`（MM-Fi `2,801` 次 / mRI `804` 次）与 `Long_Disagreement_ge2`（`1,605` / `387` 次）后接自然缺失误差分别飙升至 **`18.80–18.85 cm`（MM-Fi）** 与 **`13.19–13.80 cm`（mRI）**，显著高于一般稀疏事件。

---

## 三、Stage D / E / F：U3 分布外审计与冻结状态维护全景对照

完整数值见 [PHASE240_U3_OOD_AUDIT.csv](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/evidence/PHASE240_U3_OOD_AUDIT.csv)、[PHASE240_STATE_MAINTENANCE_RESULTS.csv](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/evidence/PHASE240_STATE_MAINTENANCE_RESULTS.csv)、[PHASE240_NATURAL_STREAM_RESULTS.csv](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/evidence/PHASE240_NATURAL_STREAM_RESULTS.csv)、[PHASE240_STAGE_GATES.json](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/evidence/PHASE240_STAGE_GATES.json)、[PHASE240_BOOTSTRAP.json](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/evidence/PHASE240_BOOTSTRAP.json)、[PHASE240_RUNTIME.json](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/evidence/PHASE240_RUNTIME.json)、[fig3_state_maintenance_comparison.png](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/figures/fig3_state_maintenance_comparison.png) 与 [fig4_primary_endpoints.png](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/figures/fig4_primary_endpoints.png)：

1. **D1 U3 分布外审计**：普通新鲜观测相比训练重现域存在明显输入分布偏移（MM-Fi `mean_feat_z_shift=0.889`, mRI `0.385`）、不确定性系统性低估（`sigma_r / true_r_err`: MM-Fi `0.981 -> 0.739`, mRI `0.769 -> 0.657`）、相关性大幅衰减（MM-Fi `0.5547 -> 0.2844`, mRI `0.4788 -> 0.3374`），并在 MM-Fi 上以 `1.90 cm` 运动拉扯造成零精度收益（`12.0073 -> 12.0083`）；mRI 上虽略平滑单帧观测（`10.0606 -> 9.9181`），但在缺口中造成连续缺失误差反升（`Q3: 9.9545 -> 11.2225 cm`）。故**不得假设 `U3` 可直接无改泛化至普通观察帧**。
2. **D2 状态维护核心对照表（3 种子 ValidGT 连续流）**：

| 方法 | MM-Fi NatMiss | MM-Fi AfterLowQ | MM-Fi Full | MM-Fi DynLong | mRI Sub18 | mRI Sub20 | mRI Pooled | mRI DynLong | Stage F 门控 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B0_Hold` | **14.2992** | **14.3577** | 12.0534 | 17.4607 | 10.6587 | 9.1833 | 10.0963 | 27.5010 | 基线 |
| `V1_Phase238` | 15.3697 | 15.4690 | 12.0531 | **15.6690** | 10.5862 | 9.8694 | 10.3130 | **20.2921** | 历史冻结 |
| `Q0_V2A` | 15.3382 | 15.4370 | 12.0559 | **15.6690** | 10.5746 | 8.9477 | 9.9545 | **20.2921** | 稳定性基线 |
| `Q1_CausalEMA` | 14.7975 | 14.8902 | **11.9076** | **15.6690** | **10.4107** | **8.8167** | **9.8032** | **20.2921** | **FAIL** (MMFi<Hold未达) |
| `Q2_InnovRobustUpdate` | 14.9745 | 15.0687 | 12.1338 | **15.6690** | 11.0102 | 9.9249 | 10.5966 | **20.2921** | FAIL |
| `Q3_FrozenU3_AllFresh` | 15.2528 | 15.3514 | 11.9678 | **15.6690** | 12.4305 | 9.2610 | 11.2225 | **20.2921** | FAIL |
| `Q4_DecoupledOutputState` | 15.4580 | 15.5587 | 12.0583 | **15.6690** | 11.1183 | 9.5208 | 10.5094 | **20.2921** | FAIL |
| `Q5_Q4_plus_R5` | 15.4607 | 15.5614 | 12.0569 | **15.6690** | 11.1078 | 9.5209 | 10.5030 | **20.2921** | FAIL |
| `K0_CausalKalman` | 17.7433 | 17.7846 | 12.5548 | 27.4246 | 11.6007 | 9.9741 | 10.9807 | 35.7388 | FAIL |
| `K1_InnovGatedKalman` | 17.2113 | 17.2461 | 14.2127 | 27.4246 | 12.6985 | 11.4531 | 12.2239 | 35.7388 | FAIL |
| `K2_RobustKalman_Huber` | 17.3173 | 17.3535 | 13.0030 | 27.4246 | 11.6269 | 10.0822 | 11.0381 | 35.7388 | FAIL |

---

## 四、Stage G 核心研究决策（12 项问题逐一实证回答）

1. **Q1. 低质量非空观测是否是自然缺失恢复失败的重要原因？**  
   **是（高确信度）**。这里的“低质量”核心指**缺失前真实的姿态估计高误差/异常跳变观测**（而不单纯等价于 `n_pts <= 15`）：受控偏相关高达 `0.914–0.992`，Oracle 仅替换缺口前 `500 ms` 观测即可消减 **71.1%（MM-Fi）与 41.0%（mRI）** 的自然缺失误差。
2. **Q2. 初始状态污染能解释多少误差？**  
   受控归因中，Oracle 消除缺口前 `500 ms` 污染（`D0 -> D1`）解释了 MM-Fi **`10.9065 / 15.3382`（71.1%）** 与 mRI **`4.0766 / 9.9545`（41.0%）** 的自然流缺失误差；在此基础上进一步重置整个历史隐状态（`D1 -> D2`）差异微小（MM-Fi `4.43 -> 4.74`，mRI `5.88 -> 5.73`），说明**关键污染主要发生在缺口前 `<= 500 ms` 最近窗口**。
3. **Q3. 是否存在明确的真实低质量观测退化证据？**  
   **存在**。MM-Fi dev 中 `1<=n_pts<=5`（`3,132f`）前端误差达 `15.10 cm`（对比 `>30 pts` 的 `11.64 cm`），且两数据集上 `Frontend_Jump_p95` 与 `Long_Disagreement_ge2` 均对应后继自然缺失误差大涨（MM-Fi `18.80–18.85 cm`，mRI `13.19–13.80 cm`）。但同时证明 `n_pts` 单独无法覆盖高点数下的大误差帧（尤以 mRI `partial_r=-0.0129` 为甚）。
4. **Q4. `U3` 能否泛化至普通观测帧？**  
   **不能直接泛化**。存在显式特征偏移（MM-Fi `0.889` std），不确定性标定偏低、相关性从 `0.48–0.55` 跌至 `0.28–0.34`，全帧直接应用（`Q3`）使 mRI 自然流缺失从 `9.9545` 恶化到 `11.2225 cm`。
5. **Q5. 输出与状态输入分离是否具有独立贡献？**  
   在当前冻结无参质量门控下 **未展现正收益**：`Q4/Q5` 反因输出保持原始噪声而隐状态接收混合平滑，引起 MM-Fi `VelCont` 从 `0.99` 倍增至 `2.21 cm`、mRI `sub18` 升至 `3.84 cm`，并略弱于原 `Q0_V2A`（MM-Fi `15.46` vs `15.34`，mRI `10.50` vs `9.95`）。
6. **Q6. 是否优于简单 EMA 和鲁棒 Kalman？**  
   简单 `Q1_CausalEMA` 明显优于 `Q2–Q5` 以及全部三类 Kalman（`K0–K2` 在 MM-Fi `17.21–17.74 cm`、`DynLong=27.42 cm`，mRI `10.98–12.22 cm`、`DynLong=35.74 cm`）；`M2-RR` 架构（`Q0/Q1`）相对所有 Kalman 基线保持压倒性优势。
7. **Q7. MM-Fi 自然缺失是否超过 Hold？**  
   **未超过**（按帧加权口径：`B0 Hold = 14.2992 cm`，最佳冻结维护 `Q1_CausalEMA = 14.7975 cm` 仍差 `+0.50 cm`；`n=51` 序列级仅持平 `14.7260 vs 14.7270 cm, p_mc=0.9345`）。严格按 Stage F 规定不通过更换统计口径宣称超越。
8. **Q8. mRI 自然连续流是否进一步改善？**  
   `Q1_CausalEMA` 在 mRI 上相对 `V2-A` 进一步从 `9.9545` 降至 **`9.8032 cm`**（`sub18: 10.5746 -> 10.4107`, `sub20: 8.9477 -> 8.8167`, `TG2: 13.00 -> 12.89`, zero rejections），但 `Q2–Q5` 均未改善。
9. **Q9. 是否保持原有人工动态缺失优势？**  
   **全部 `Q0–Q5` 均 100% 保持**（MM-Fi `DynLong = 15.6690 cm` vs `Hold 17.4607`, mRI `DynLong = 20.2921 cm` vs `Hold 27.5010`），显著优于所有 Kalman 基线。
10. **Q10. 是否值得开展轻量质量估计头训练？**  
    **有明确的理论上限空间，但需警惕风险与性价比**：`D1 Oracle` 显示若能准确识别缺口前高误差观测，MM-Fi 仍有 `~10 cm` 净改善空间；然而纯粹无 GT 几何/运动特征与真实前端误差的相关性仅 `r ≈ 0.39–0.48`（受单帧点云稀疏固有歧义限制），一个极小质量头最多可能部分缩小差距，难以凭后级滤波器弥补前级骨架估计退化。
11. **Q11. 是否应该正式定版 `V2-A`？**  
    **建议正式定版 `V2-A (M2-RR + U3 + R5)` 作为第二篇论文的最终稳定性完整系统（替代存在死锁的 Phase 2.38 V1）**：`V2-A` 彻底消除了 mRI `subject20` `9.20 s / 69` 帧重现死锁（`-> 0.188 s`）、零参数增量（`203,889`）、`1.06×` 实时推理延迟（RTX 5090 单步 `0.73–1.14 ms` / CPU `0.27–0.46 ms`），并全面保持了动态长缺失与 Two-Gap 优势；同时若需要无额外参数降噪，可单独附带 `Q1_CausalEMA` 作消融参考，但不再强造复杂状态维护模块。
12. **Q12. 是否应该停止模型升级并转向独立真实场景采集？**  
    **强烈建议停止在现有缓存上继续叠加后级状态维护模块，转而聚焦真实连续雷达多场景实采验证（或针对前端点云退化本身建立质量感知基准）**：本阶段通过 `D1/D2` 已彻底厘清边界——当前瓶颈本质上是真实前端在 MM-Fi 稀缺点云下的单帧姿态漂移，而非后端恢复网络缺乏更复杂的平滑规则。

---

## 五、冻结约束、SHA-256 校验与单元测试

- `git HEAD`：`680f59e657d2847c7ebf5d84c48d9e9deaf79586`（tracked diff `0`），零 `git push`，零测试集访问。
- `PHASE234_FINAL_SHA256.json`（50/50）与 `PHASE239_SHA256.json`（41/41）校验全数无篡改，Phase 2.40 全量清单见 [PHASE240_SHA256.json](file:///F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase240/evidence/PHASE240_SHA256.json)。
- 单元测试（`python -m unittest discover -s tests -q`）全部通过。

当前已停止一切进一步模型修改或训练，等待作者审阅后作最终定版或下步实验指示。
