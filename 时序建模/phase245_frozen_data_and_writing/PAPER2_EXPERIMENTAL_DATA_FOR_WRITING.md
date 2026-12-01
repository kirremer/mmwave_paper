# RMSR Paper 2 实验数据与代码契约全集（写论文会话专用数据包）

> 本数据包汇集了经过源码核查、日志实测与 SHA-256 校验的全部冻结数据。撰写英文终稿或扩展实验分析时，所有数据直接引用下表，**切勿更改位数趋势或混淆数据划分**。

---

## 模块 A：架构精确契约与三项核心贡献边界（不可改写）

- **标题建议**：*Causal 3D Human Pose Recovery under Intermittent and Unreliable mmWave Observations*
- **核心架构 (`M2-RR`) 真实实现 (`rmsr/phase2/m2_rr.py`, `motion_encoder.py`, `set_loss.py`)**：
  - **坐标系与单位**：`+Y` up, `+Z` depth, `+X` horizontal, 单位 **m**（指标报告为 **cm**）；骨架为 HIBER-14（MPII-14），全球根节点为索引 **`ROOT_JOINT_INDEX = 8`（`right_hip`）**。
  - **帧率与时间窗口**：**HIBER** `20 Hz` ($\Delta\tau = 0.05\text{ s}$)，序列长 `590` 帧 (`29.5 s`)，训练/评测片段 `22` 帧 (`5` init + `17` rollout = `1.10 s`，`k=1..12` = `50–600 ms`)；**MM-Fi** `10 Hz` ($\Delta\tau = 0.10\text{ s}$)，序列长 `297` 帧 (`29.7 s`)，片段 `22` 帧 (`2.20 s`，`k=1..12` = `100–1200 ms`)；**mRI** 对齐相机时间轴 `~8.4–9.1 Hz` (`median dt=110–119 ms`)。
  - **三大固定核心贡献（严格不加 U3/R5/EMA/GhostMix，不加第 4 创新点）**：
    1. **Observation-Aware Causal Motion State Encoding**：`ObservationAwareMotionEncoder` (`91->128` linear+tanh + `GRU(128,128)`, `110,848` params) + 匿名 Query 因果最小代价槽位匹配 (`align_poses_causally`, `no_grad`, 仅作步间运动学一致化而非持久 ID 追踪) + `obs_mask(1), raw gap delta_t(1), source_onehot(3)`。
    2. **Root-Relative Motion-Decoupled Causal Recovery (`M2-RR`)**：输入端解耦成 `rel_pose(42) + root(3) + rel_vel(42) + root_vel(3) + meta(5) = 95` 维特征（缺失步 `ob=0` 时传入 `pose == prev_pose == cur`，形成显式零速度哨兵），送入**单个共享 `GRUCell(95, 128)`** (`86,400` params) 与**唯一单头残差输出 `0.5 * tanh(Linear(128, 42))`** (`5,418` params，零初始化，直接叠加在世界 `u_t` 上：`pred = u + delta`)。总参数 **`202,666`**。**严禁画成或写成双分支解码头**！
    3. **Long-Horizon Free-Rollout Motion Learning**：$K_{\text{train}}=\{0,1,2,4,6,8\}$ 课程 + 全程闭合 `Free Autoregressive Rollout` + 逐帧匈牙利二分匹配集合损失 (`pose + 0.25*extra + 0.10*card`)；外加连续长流推理机制 **`CausalRefresh`**（在 $a_t=1$ 观测步用最近 5 帧因果滑窗重刷冻结 `self.e` 隐状态；作为第 3 贡献下的连续流推理机制）。

---

## 模块 B：核心数字汇总（全部直接溯源至冻结 CSV/JSON）

### B1. 主实验基准（Table 2 & Table 3，`3-seed = {12345, 2026, 3407}` 对比单/三种子基线）
1. **HIBER `MULTI val` (`10` 密封会话, `P=2`, `Pose_Dropout` / `Raw_Dropout R1`)**：
   - Clean (`k=0`): `22.92 cm`；相邻可观测帧自然 Query 槽位翻转率: **`15.19%`** (`1,879/12,369`)。
   - **Raw_Dropout (`R1`)**:
     - `M2-RR (F0_R1, 3-seed)`: Clean `22.92` | `k1=17.03` | `k4=18.27` | `k8=21.69` | `k12=26.31 ± 0.22` | `All-Miss = 21.49 ± 0.07 cm` | `All-Rollout = 22.59` | `Root = 18.36` | `Rel = 12.04` | `Bone = 2.83` | `Reapp_1 = 25.28`
     - 基线 `All-Miss`: `B0_Hold+R0 = 40.70` (`Reapp_1 = 28.21`), `CausalKalman = 36.54`, `VanillaGRU_T2 (71.9k) = 24.48`, `CausalTCN_T2 (160k) = 22.74`, `M2_Align_T2 = 22.43`, `M2RR_NoAlign_T2 = 22.32`, `siMLPe_Align_T2 (20ep) = 22.77`, `siMLPe_Align_Cos40ep (40ep延伸基线) = 21.06` ($p=0.662$ 非显著，且 `Rel=14.11 > 12.04`, `Bone=3.83 > 2.83`)。
     - `10k` 会话配对 Bootstrap (`M2-RR vs`): `B0+R0` `-19.21 cm` ($p<10^{-4}$), `Kalman` `-15.05 cm` ($p<10^{-4}$), `VanillaGRU_T2` `-3.00 cm` ($p<10^{-4}$), `CausalTCN_T2` `-1.25 cm` ($p<10^{-4}$), `M2_Align` `-0.94 cm` ($p<10^{-4}$), `M2RR_NoAlign` `-0.83 cm` ($p=0.0106$)。
   - **Pose_Dropout**: `M2-RR 3-seed All-Miss = 21.54` (`k1=17.10, k4=18.36, k8=21.73, k12=26.32, Root=18.41, Rel=11.96`) vs `CausalTCN 22.65` / `VanillaGRU 24.48` / `Kalman 36.37` / `B0 40.70`。
2. **HIBER `WALK val` (`11` 密封会话, `P=1`, 零调参迁移, `Raw_Dropout R1`)**：
   - Clean `24.86 cm`; `M2-RR (3s)`: `All-Miss = 23.47 ± 0.53`, `k1=16.96`, `k12=30.33`, `Root=20.97`, **`Rel = 11.97`** (全场最优), **`Bone = 2.50`** (最优) vs `CausalTCN_T2` `All-Miss = 22.72` (`Root 20.83`, `Rel 13.20`, `Bone 2.67`) / `VanillaGRU 25.90` / `siMLPe_Cos40ep 24.06` / `Kalman 41.48` / `B0+R1 45.59`。
3. **MM-Fi 官方测试集 (`TEST 216 seqs`, `10 Hz`, `RawPointCloudDropout`, `IndependentPT` 前端, `3-seed`)**：
   - Clean `12.90 cm`; **`M2-RR`**: `k1=13.16`, `k4=13.93`, `k8=15.19`, `k12=16.24`, **`Main(100-600ms)=14.07 ± 0.04`**, **`All-Miss = 15.13`**, **`Root = 11.97`**, **`Rel = 9.97`**（全部时长全第一，`192` 去 Pilot 敏感子集上 `Main=14.03 ± 0.04`）；对比 `CausalTCN (15.59)`, `VanillaGRU (15.88)`, `B0 (15.89)`, `siMLPe (16.05)`, `Kalman (16.74)`（序列级 Bootstrap 全 $p<10^{-4}$）。
4. **`mmPred` 同窗公平对照 (`MM-Fi dev 864 common windows`, `MetaFi_PT` 洁净历史 `t=5->10步` 未来预测)**：
   - **`mmPred` (`80ep`, `33.78M` params = `8.01M S1 + 25.77M GST`)**: `K=1 H14 Rel ADE10/FDE10 = 9.3735 / 10.5847 cm` (`H36M-16: 8.75/9.80`; `Mean10: 8.14 cm`; `Oracle Best10 (用GT择优!): 7.84 / 7.63 cm`)；**不预测 Global Pelvis**、**不处理随机缺失/重现流**；单样本耗时 **`355.86 ms` E2E**（`345.03 ms` 仅 Stage-2 10步、`K=10` `390.55 ms`）。
   - **`M2-RR` (`3s`, `202,666` 恢复参数)**：`ADE10/FDE10 = 11.04 / 11.94 cm` + **同步预测 `Global Root = 10.92 cm`**；10 步恢复仅 **`3.084 ms`**（含 PointTransformer 端到端 **`11.193 ms`**，加速 **`31.8×` E2E / `115.4×` 模块**）。

### B2. 统一可控消融 `A0–A11` (`HIBER fit_holdout`, `21 sess × 569 eps/k`, `seed=12345`, `Free Rollout`)
- **`C0/D2 (Full M2-RR, 202,666)`**: `k1=15.59, k4=16.45, k8=19.69, k12=24.35 | All-Miss=17.8272 | Root=15.0355, Rel=10.7175, Bone=2.4610 | bs1=0.414 ms/fr`
- **`A0_NoSource (201,130)`**: `All-Miss=17.8514 (+0.0241, p=0.291)` | `k12=24.5720 (+0.2216, CI=[+0.129,+0.318], p<1e-4)`
- **`A1_NoDeltaT (202,666)`**: `All-Miss=17.7648 (-0.0624, p=0.042)` | `k12=24.1529 (-0.1974, p<1e-4)` *(如实报告微优！)*
- **`D0_M2 (184,234)`**: `All-Miss=19.5822 (+1.7550, p<1e-4)` | `k12=26.9750 (+2.6246)` | `Root=17.03, Rel=11.83`
- **`D1_M2R (185,386)`**: `All-Miss=17.9147 (+0.0875, p=0.001)` | `k12=24.5128 (+0.1624, p=0.0003)` | `Root=15.17, Rel=10.80`
- **`D3_M2RR_NoAlign (202,666)`**: `All-Miss=18.4253 (+0.5981, p<1e-4)` | `k12=25.4195 (+1.0691, p<1e-4)`
- **`VanillaGRU_128 (71,850)`**: `All-Miss=20.5650 (+2.7378)` | `k12=29.2264 (+4.8760)`
- **`Cap_VanillaGRU_200k (h=212, 172,398)`**: `All-Miss=19.7443 (+1.9171, p<1e-4)` | `k12=27.5928 (+3.2424, p<1e-4)` | `vs GRU_128: -0.8206 All-Miss`
- **`T0_LossBudget_10ep (K<=4, 10ep, 1280 upd, 144,156 miss)`**: `k1=15.67, k4=16.98, k8=24.54, k12=44.22` | `All-Miss=21.3704` (`Step12=110.73 cm`; 等缺失帧参考 `T2 Ep5 27.23 cm`)
- **`T0_Short_20ep (K<=4, 20ep, 2560 upd, 287,389 miss)`**: `k1=15.12, k4=16.23, k8=24.86, k12=48.28 (+23.9282)` | `All-Miss=21.4237 (+3.5964, p<1e-4)` | `Step12=126.94 cm` (`vs C0_D2 38.59 cm`)
- **`C1_TeacherForcing (tf=1.0, 20ep)`**: `k1=22.67, k12=34.79 (+10.4384)` | `All-Miss=26.3652 (+8.5380, p<1e-4)` | `Step12=51.31`
- **`C2_SchedSampling (1->0, 20ep)`**: `k1=15.86, k12=25.22 (+0.8722, p<1e-4)` | `All-Miss=18.5101 (+0.6829, p<1e-4)` | `Step12=39.05`

### B3. 缺失率 (`0%–80%`)、Query 置换、速度分层、自然空帧与流式开销
- **`0%–80%` Burst 关键点 (`Missing / All-Frame cm`, `0% -> N/A`)**：
  - `HIBER fit_holdout (Pose / Raw R1)`: `M2RR_CausalRefresh`: `20%` `21.48 / 21.51` | `50%` `24.80 / 25.12` | `80%` `34.41 / 36.20` (vs `M2RR_UnresetStream` `48.25 / 48.30`, `46.31 / 46.88`, `43.30 / 46.23`；`VanillaGRU 128/172k` 炸飞至 `188–223 cm`；`CausalTCN` `24.9 -> 47.9`；`siMLPe` `22.7 -> 33.3`；`Kalman` `35.6 -> 36.1`；`B0` `42.3 -> 43.7`)。
  - `MM-Fi dev (RawPointCloudDropout Burst, MetaFi_PT clean 25.46 cm)`: **`M2RR_CausalRefresh`** `20%` **`16.02`**, `50%` **`16.87`**, `80%` **`19.41`** (全区间第一！vs `Unreset 22.89->22.51` / `VanillaGRU 20.79->22.17` / `CausalTCN 19.57->59.49` / `siMLPe 17.81->27.62` / `B0 27.45->27.62` / `Kalman 29.07->28.57`)。
- **`CausalRefresh` 时延开销 (`T=590, bs=1`, RTX 5090)**：`Unreset = 0.3694 ms/fr` vs `CausalRefresh = 0.6248 ms/fr`（`+0.2553 ms/fr`, `1.69×`）。*仅在 `fit_holdout/dev` 验证，尚未跑密封 `val/TEST`。*
- **Query 置换 (`p_swap = 0%..50%`, `fit_holdout`)**：`D2 (+Align)` `20.29 -> 20.29 cm` (`Jump=11.71 cm, Flip=0.443%`) vs `D3 (NoAlign)` `21.07 -> 21.53 cm` (`Jump 33.72 -> 85.34 cm`, `Flip 11.26% -> 34.01%`)。
- **GT 速度高分位 (`fit_holdout High Tertile`)**：Root High (`mean 9.03 cm/fr`): `D0 19.95 -> D1 17.79 -> D2 17.70 cm` (`k8-12: 24.80 -> 21.63 cm`); Local High (`mean 5.20 cm/fr`): `Rel D0 12.21 -> D1 11.28 -> D2 11.19 cm` (`k8-12: 25.60 -> 22.91 cm`)。
- **自然空帧 (`B0_Hold` 领先情形)**：`MM-Fi dev` (`260` 段): `Hold 14.30` vs `M2-RR 14.53 cm` (Root `10.76 vs 11.33`); `MM-Fi TEST` (`233` 段): `Hold 15.55` vs `M2-RR 16.17 ± 0.18 cm`; `mRI val` (`757` 段 `8.08%`): `Hold 10.10` vs `Stage1_M2RR 10.31 cm`。

---

## 模块 C：9 张成图全真路径索引 (`F:/desktop/mmwave3d/mutimmpose/raptp/output/rmsr_phase245/figures/`)
1. `fig1_overview` (`.png/.svg`)：4 类退化问题与精确单头 `M2-RR` 架构图。
2. `fig2_query_alignment`：`p_swap=0%..50%` 不变性曲线 + 真实 HIBER 帧间跳变追踪迹。
3. `fig3_motion_stratification`：离线 GT Root / Local Speed 三分位柱状对比 (`D0/D1/D2`)。
4. `fig4_long_horizon_drift`：`k=12` 逐帧 (`Step 1..17`) 漂移与重现对比 (`C1/C2/T0-LB/T0-Short/C0`)。
5. `fig5_missing_rate_curves`：`0%–80%` `Burst` 退化曲线 (`HIBER Pose/Raw R1` + `MM-Fi RawPC`，含 `CausalRefresh` vs `Unreset`)。
6. `fig6_ablation_and_efficiency`：带 10k 置信区间的统一消融 $\Delta$ 森林图 + 跨范式延迟-精度 Pareto（含 `mmPred`）。
7. `fig7_3d_pose_and_trajectory`：真实 3D 骨架（成功 `06_19` / `E03_S24_A19` + 极限失败 `02_70` `167.0 cm`）+ 200 帧连续行走 X-Z 轨迹（逐模型独立匹配无串槽）。
8. `fig8_hidden_state_tsne`：`n=3,838` 条真实 `128-d` GRU 隐状态 Van der Maaten t-SNE（`PCA50, KL=1.162`）。
9. `fig9_raw_sensor_diagnosis`：洁净 Pose 缓存 vs 真实前端重现退化（`R1` 与 `RawPC` 的 `reapp_1` 尖峰对照）。
