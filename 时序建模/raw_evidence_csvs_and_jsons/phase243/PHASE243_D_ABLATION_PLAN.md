# RMSR Phase 2.43 D 消融实验方案：运动表示与因果对齐 (`PHASE243_D_ABLATION_PLAN.md`)

**目的**：在统一的 **`T2` 长程训练协议（`TRAIN_K={0,1,2,4,6,8}`, `20 ep`, `seed=12345`）** 下，正交验证核心创新点 2（**Root-Relative Motion-Decoupled Causal Recovery**）的三个构成要素——(1) Root-Relative 坐标拆分、(2) 显式 Root/Rel 速度、(3) 因果多人槽位对齐——是否在长缺失训练下仍不可互相替代。

---

## 一、四组消融模型矩阵（单一受控变量）

| 组别 ID | 模型类 / 来源 | 步进输入维度 | 因果槽位对齐 | Root + Rel 解耦 | 显式 `root_vel + rel_vel` | 实测参数量 | 复用 / 新增 |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | :--- |
| **`D0`** | `Phase243M2` (`rmsr/phase2/phase243_ablations.py`) | `47-d` (`world_pose(42)+meta(5)`) | **否** | **否**（世界坐标） | **否** | **184,234** | 隔离目录新增 (`seed=12345`) |
| **`D1`** | `M2R` (`rmsr/phase2/m2_rr.py`) | `50-d` (`rel_pose(42)+root(3)+meta(5)`) | **是** | **是** | **否** | **185,386** | 隔离目录新增 (`seed=12345`) |
| **`D2`** | `M2RR` (`rmsr/phase2/m2_rr.py`) | `95-d` (`rel(42)+root(3)+rvel(42)+gvel(3)+meta(5)`) | **是** | **是** | **是** | **202,666** | **直接复用冻结 `T2_seed12345`** |
| **`D3`** | `Phase243M2RRNoAlign` (`rmsr/phase2/phase243_ablations.py`) | `95-d`（同 `D2`） | **否** | **是** | **是** | **202,666** | 隔离目录新增 (`seed=12345`) |

> **严格对照说明**：
> - `D0 → D1`：检验“因果槽位对齐 + Root-Relative 位姿拆分”相对原始世界坐标 GRU (`M2`) 在 `T2` 长程训练下的增益；
> - `D1 → D2`：检验显式速度特征（`root_vel + rel_vel`）在 `T2` 长程训练下对抑制 `k=12` 漂移的作用；
> - `D3 → D2`：在**完全相同 `202,666` 参数与 `95-d` 输入表示**下，单独剥离 `align_sequence_causally / align_poses_causally` 修正 `15.19%` 多人索引翻转对全局与速度递推的净贡献。

---

## 二、统一锁定协议与对比规则

- **训练配置完全锁定为 `T2_seed12345`**：`TRAIN_K={0,1,2,4,6,8}`、`20` epoch、`8,192` episodes/epoch、`batch_size=64`（`2,560` 更新、`573,787` 监督缺失帧）、`AdamW(lr=1e-3, wd=1e-4, clip=1.0)`、`free_rollout=True`、`best_seen` 选点。
- **不变量**：除模型结构与是否调用因果对齐外，采样计划 `plan`、初始化框架（`ObservationAwareMotionEncoder(hidden_dim=128)` + `head` 零初始化）、`0.5 * tanh` 残差限幅、损失函数 `frame_set_permutation_loss` 完全一致。

---

## 三、完整记录指标清单（`fit_holdout` 21 会话）

对 `D0–D3` 统一评测并记录：
1. **参数量 (`total_params`)**；
2. **Global MPJPE**（`all_rollout` 与 `clean k=0`）；
3. **Missing-only MPJPE**（`k = 1, 2, 3, 4, 5, 6, 8, 12` 及 `seen {1,2,4,6,8}` / `unseen {3,5,12}` 均值）；
4. **Root MPJPE**（`ROOT_JOINT_INDEX = 8` 全局根位移误差）；
5. **Root-relative MPJPE**（去中心后局部姿态误差）；
6. **Bone Length Error**（14 条 MPII 骨骼 `MAE (cm)` 与相对真值长度比）；
7. **`k=12` 逐步误差（Step `t = 1..12` + `Step 13 reapp_1`）**；
8. **Velocity Error & Acceleration Error**（相对于匈牙利匹配 GT 轨迹的 1 阶速度误差 `cm/frame`、方向余弦及 2 阶加速度误差 `cm/frame²`）。
